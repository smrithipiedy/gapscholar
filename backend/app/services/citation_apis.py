"""External academic paper search APIs with disk caching and exponential backoff.

Order of sources:
1. Semantic Scholar Graph API (related & citing papers)
2. OpenAlex API (automatic fallback if Semantic Scholar fails or rate-limits)
3. arXiv API (additional recent preprints)

Every paper returned gets a stable canonical `paper_id` so downstream agents can
ONLY cite papers that actually came from these APIs.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote_plus

import httpx

from app.config import get_settings
from app.services.logger import get_active_logger
from app.schemas import ExternalPaper

USER_AGENT = "GapScholar/1.0 (https://github.com/gapscholar)"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}


# ---------------------------------------------------------------------------
# Global thread-safe rate limiter (default: 1 req/sec across ALL agents)
# ---------------------------------------------------------------------------

class _GlobalRateLimiter:
    """Enforces a minimum spacing between outgoing HTTP requests across all threads/agents."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_request_at = 0.0

    def wait(self, max_rps: Optional[float] = None) -> int:
        rps = max_rps if max_rps is not None else get_settings().academic_api_rps
        if rps <= 0:
            return 0
        min_interval = 1.0 / rps
        waited_ms = 0
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_at
            if self._last_request_at > 0 and elapsed < min_interval:
                sleep_s = min_interval - elapsed
                time.sleep(sleep_s)
                waited_ms = int(sleep_s * 1000)
            self._last_request_at = time.monotonic()
        return waited_ms


_GLOBAL_RATE_LIMITER = _GlobalRateLimiter()

_PROVIDER_API_LIMITERS: dict[str, _GlobalRateLimiter] = {
    "semantic_scholar": _GlobalRateLimiter(),
    "openalex": _GlobalRateLimiter(),
    "arxiv": _GlobalRateLimiter(),
}


def _provider_rps(provider: str) -> float:
    s = get_settings()
    if provider == "semantic_scholar":
        return s.academic_api_rps
    if provider == "openalex":
        return s.openalex_rps
    if provider == "arxiv":
        return s.arxiv_rps
    return s.academic_api_rps


def _wait_for_api_provider(provider: str) -> int:
    limiter = _PROVIDER_API_LIMITERS.get(provider, _GLOBAL_RATE_LIMITER)
    return limiter.wait(max_rps=_provider_rps(provider))

# Short circuit-breaker for Semantic Scholar when it returns 429 so we fall
# back to OpenAlex immediately instead of stalling 10-30s per query.
_S2_COOLDOWN_UNTIL = 0.0
_S2_LOCK = threading.Lock()
_S2_COOLDOWN_SECONDS = 60.0


def _s2_in_cooldown() -> bool:
    with _S2_LOCK:
        return time.monotonic() < _S2_COOLDOWN_UNTIL


def _trip_s2_cooldown() -> None:
    global _S2_COOLDOWN_UNTIL
    with _S2_LOCK:
        _S2_COOLDOWN_UNTIL = time.monotonic() + _S2_COOLDOWN_SECONDS


def _clean_optional_key(value: str) -> str:
    """Return stripped API key, or empty string if unset or a placeholder."""
    key = (value or "").strip()
    if not key or key.lower().startswith("your_"):
        return ""
    return key


def _cache_path(key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return get_settings().cache_dir / f"{digest}.json"


def _read_cache(key: str) -> Optional[Any]:
    path = _cache_path(key)
    if not path.exists():
        return None
    ttl_seconds = get_settings().cache_ttl_hours * 3600
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - payload.get("ts", 0) > ttl_seconds:
            return None
        return payload.get("data")
    except Exception:
        return None


def _write_cache(key: str, data: Any) -> None:
    path = _cache_path(key)
    try:
        payload = {"ts": time.time(), "key": key, "data": data}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _api_provider_from_url(url: str) -> str:
    if "semanticscholar" in url:
        return "semantic_scholar"
    if "openalex" in url:
        return "openalex"
    if "arxiv" in url:
        return "arxiv"
    return "http"


def _request_with_backoff(
    url: str,
    *,
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    max_retries: int = 3,
    timeout: float = 15.0,
) -> httpx.Response:
    """HTTP GET with exponential backoff + jitter on 429 / 5xx / transient errors."""
    last_exc: Optional[Exception] = None
    req_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    lg = get_active_logger()
    start_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.perf_counter()
    start_off = int((t0 - lg.t0) * 1000) if lg else 0
    total_wait_ms = 0
    retries_done = 0
    provider = _api_provider_from_url(url)

    def _record(err: Optional[str] = None) -> None:
        if lg is None:
            return
        t_end = time.perf_counter()
        lg.log_call(
            kind="api",
            label=url.split("?")[0].split("/")[-1] or "get",
            provider=provider,
            start_offset_ms=start_off,
            end_offset_ms=int((t_end - lg.t0) * 1000),
            started_at=start_iso,
            ended_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            elapsed_ms=int((t_end - t0) * 1000),
            retries=retries_done,
            rate_limit_wait_ms=total_wait_ms,
            cache_hit=False,
            error=err,
        )

    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for attempt in range(max_retries + 1):
            # One shared rate limiter per API provider (S2 stays <= 0.9 req/s without blocking OpenAlex/arXiv)
            waited = _wait_for_api_provider(provider)
            total_wait_ms += waited or 0
            try:
                resp = client.get(url, params=params, headers=req_headers)
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt == max_retries:
                        resp.raise_for_status()
                    retry_after = resp.headers.get("retry-after")
                    if retry_after and retry_after.isdigit():
                        delay = min(float(retry_after), 8.0)
                    else:
                        delay = (0.8 * (2 ** attempt)) + random.uniform(0.05, 0.4)
                    time.sleep(delay)
                    total_wait_ms += int(delay * 1000)
                    retries_done += 1
                    continue
                resp.raise_for_status()
                _record()
                return resp
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500 and exc.response.status_code != 429:
                    _record(str(exc)[:180])
                    raise
                if attempt == max_retries:
                    _record(str(exc)[:180])
                    raise
                delay = (0.8 * (2 ** attempt)) + random.uniform(0.05, 0.4)
                time.sleep(delay)
                total_wait_ms += int(delay * 1000)
                retries_done += 1

    _record(str(last_exc)[:180] if last_exc else "failed")
    raise RuntimeError(f"Request failed after retries: {last_exc}")


# ---------------------------------------------------------------------------
# Semantic Scholar
# ---------------------------------------------------------------------------

def search_semantic_scholar(
    query: str,
    *,
    limit: int = 6,
    relation: str = "related",
) -> list[ExternalPaper]:
    cache_key = f"s2:search:{limit}:{query.strip().lower()}"
    cached = _read_cache(cache_key)
    if cached is not None:
        return [ExternalPaper(**p, relation=relation) if "relation" not in p else ExternalPaper(**{**p, "relation": relation}) for p in cached]

    # Fast-fail when Semantic Scholar is already rate-limited so OpenAlex takes over immediately.
    if _s2_in_cooldown():
        raise RuntimeError("Semantic Scholar in 429 cooldown; using OpenAlex fallback.")

    settings = get_settings()
    headers = {}
    s2_key = _clean_optional_key(settings.semantic_scholar_api_key)
    if s2_key:
        headers["x-api-key"] = s2_key

    params = {
        "query": query,
        "limit": limit,
        "fields": "paperId,title,authors,year,publicationDate,venue,abstract,url,externalIds,citationCount",
    }
    try:
        resp = _request_with_backoff(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params=params,
            headers=headers,
            max_retries=1,
            timeout=10.0,
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            _trip_s2_cooldown()
        raise
    items = resp.json().get("data") or []
    papers: list[ExternalPaper] = []
    for item in items:
        title = (item.get("title") or "").strip()
        s2_id = item.get("paperId") or ""
        if not title or not s2_id:
            continue
        ext = item.get("externalIds") or {}
        authors = [a.get("name", "").strip() for a in (item.get("authors") or []) if a.get("name")]
        papers.append(
            ExternalPaper(
                paper_id=f"s2:{s2_id}",
                title=title,
                authors=authors[:6],
                year=item.get("year"),
                publication_date=str(item.get("publicationDate") or item.get("year") or ""),
                venue=(item.get("venue") or "").strip(),
                abstract=((item.get("abstract") or "").strip())[:700],
                url=(item.get("url") or f"https://www.semanticscholar.org/paper/{s2_id}"),
                doi=str(ext.get("DOI") or ""),
                arxiv_id=str(ext.get("ArXiv") or ""),
                citation_count=item.get("citationCount"),
                relation=relation,  # type: ignore[arg-type]
                source_api="semantic_scholar",
            )
        )
    _write_cache(cache_key, [p.model_dump() for p in papers])
    return papers


def fetch_s2_references(s2_paper_id: str, limit: int = 8) -> list[ExternalPaper]:
    """Fetch reference papers cited BY the input paper from Semantic Scholar."""
    raw_id = s2_paper_id.removeprefix("s2:")
    if not raw_id or _s2_in_cooldown():
        return []
    cache_key = f"s2:refs:{limit}:{raw_id}"
    cached = _read_cache(cache_key)
    if cached is not None:
        return [ExternalPaper(**{**p, "relation": "reference"}) for p in cached]

    settings = get_settings()
    headers = {}
    s2_key = _clean_optional_key(settings.semantic_scholar_api_key)
    if s2_key:
        headers["x-api-key"] = s2_key

    params = {
        "limit": limit,
        "fields": (
            "citedPaper.paperId,citedPaper.title,citedPaper.authors,citedPaper.year,"
            "citedPaper.publicationDate,citedPaper.venue,citedPaper.abstract,citedPaper.url,"
            "citedPaper.externalIds,citedPaper.citationCount"
        ),
    }
    try:
        resp = _request_with_backoff(
            f"https://api.semanticscholar.org/graph/v1/paper/{quote_plus(raw_id)}/references",
            params=params,
            headers=headers,
            max_retries=1,
            timeout=10.0,
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            _trip_s2_cooldown()
        raise

    rows = resp.json().get("data") or []
    papers: list[ExternalPaper] = []
    for row in rows:
        item = row.get("citedPaper") or {}
        title = (item.get("title") or "").strip()
        cid = item.get("paperId") or ""
        if not title or not cid:
            continue
        ext = item.get("externalIds") or {}
        authors = [a.get("name", "").strip() for a in (item.get("authors") or []) if a.get("name")]
        papers.append(
            ExternalPaper(
                paper_id=f"s2:{cid}",
                title=title,
                authors=authors[:6],
                year=item.get("year"),
                publication_date=str(item.get("publicationDate") or item.get("year") or ""),
                venue=(item.get("venue") or "").strip(),
                abstract=((item.get("abstract") or "").strip())[:700],
                url=(item.get("url") or f"https://www.semanticscholar.org/paper/{cid}"),
                doi=str(ext.get("DOI") or ""),
                arxiv_id=str(ext.get("ArXiv") or ""),
                citation_count=item.get("citationCount"),
                relation="reference",
                source_api="semantic_scholar",
            )
        )
    _write_cache(cache_key, [p.model_dump() for p in papers])
    return papers



def fetch_s2_citing_papers(s2_paper_id: str, limit: int = 6) -> list[ExternalPaper]:
    raw_id = s2_paper_id.removeprefix("s2:")
    if not raw_id:
        return []
    cache_key = f"s2:citing:{limit}:{raw_id}"
    cached = _read_cache(cache_key)
    if cached is not None:
        return [ExternalPaper(**{**p, "relation": "citing"}) for p in cached]

    settings = get_settings()
    headers = {}
    s2_key = _clean_optional_key(settings.semantic_scholar_api_key)
    if s2_key:
        headers["x-api-key"] = s2_key

    params = {
        "limit": limit,
        "fields": "citingPaper.paperId,citingPaper.title,citingPaper.authors,citingPaper.year,citingPaper.venue,citingPaper.abstract,citingPaper.url,citingPaper.externalIds,citingPaper.citationCount",
    }
    resp = _request_with_backoff(
        f"https://api.semanticscholar.org/graph/v1/paper/{quote_plus(raw_id)}/citations",
        params=params,
        headers=headers,
    )
    rows = resp.json().get("data") or []
    papers: list[ExternalPaper] = []
    for row in rows:
        item = row.get("citingPaper") or {}
        title = (item.get("title") or "").strip()
        cid = item.get("paperId") or ""
        if not title or not cid:
            continue
        ext = item.get("externalIds") or {}
        authors = [a.get("name", "").strip() for a in (item.get("authors") or []) if a.get("name")]
        papers.append(
            ExternalPaper(
                paper_id=f"s2:{cid}",
                title=title,
                authors=authors[:6],
                year=item.get("year"),
                publication_date=str(item.get("publicationDate") or item.get("year") or ""),
                venue=(item.get("venue") or "").strip(),
                abstract=((item.get("abstract") or "").strip())[:700],
                url=(item.get("url") or f"https://www.semanticscholar.org/paper/{cid}"),
                doi=str(ext.get("DOI") or ""),
                arxiv_id=str(ext.get("ArXiv") or ""),
                citation_count=item.get("citationCount"),
                relation="citing",
                source_api="semantic_scholar",
            )
        )
    _write_cache(cache_key, [p.model_dump() for p in papers])
    return papers




# ---------------------------------------------------------------------------
# OpenAlex (fallback)
# ---------------------------------------------------------------------------

def _reconstruct_openalex_abstract(inv_index: Optional[dict[str, list[int]]]) -> str:
    if not inv_index or not isinstance(inv_index, dict):
        return ""
    words: dict[int, str] = {}
    for word, positions in inv_index.items():
        if isinstance(positions, list):
            for pos in positions:
                words[int(pos)] = word
    if not words:
        return ""
    return " ".join(words[k] for k in sorted(words.keys()))[:700]


def search_openalex(
    query: str,
    *,
    limit: int = 6,
    relation: str = "related",
) -> list[ExternalPaper]:
    cache_key = f"openalex:search:{limit}:{query.strip().lower()}"
    cached = _read_cache(cache_key)
    if cached is not None:
        return [ExternalPaper(**{**p, "relation": relation}) for p in cached]

    settings = get_settings()
    params: dict[str, Any] = {
        "search": query,
        "per-page": limit,
        "sort": "relevance_score:desc",
    }
    oa_key = _clean_optional_key(settings.openalex_api_key)
    if oa_key:
        params["api_key"] = oa_key
    elif settings.openalex_email.strip():
        # Legacy parameter; OpenAlex no longer increases rate limits for mailto alone
        params["mailto"] = settings.openalex_email.strip()

    resp = _request_with_backoff("https://api.openalex.org/works", params=params)
    items = resp.json().get("results") or []
    papers: list[ExternalPaper] = []
    for item in items:
        oa_url = item.get("id") or ""
        oa_id = oa_url.rstrip("/").split("/")[-1]
        title = (item.get("display_name") or item.get("title") or "").strip()
        if not title or not oa_id:
            continue
        authors = [
            (a.get("author") or {}).get("display_name", "").strip()
            for a in (item.get("authorships") or [])
            if (a.get("author") or {}).get("display_name")
        ]
        primary_loc = item.get("primary_location") or {}
        source_info = primary_loc.get("source") or {}
        landing_url = primary_loc.get("landing_page_url") or oa_url
        doi = (item.get("doi") or "").replace("https://doi.org/", "")
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        papers.append(
            ExternalPaper(
                paper_id=f"oa:{oa_id}",
                title=title,
                authors=authors[:6],
                year=item.get("publication_year"),
                publication_date=str(item.get("publication_date") or item.get("publication_year") or ""),
                venue=(source_info.get("display_name") or "").strip(),
                abstract=abstract,
                url=landing_url,
                doi=doi,
                citation_count=item.get("cited_by_count"),
                relation=relation,  # type: ignore[arg-type]
                source_api="openalex",
            )
        )
    _write_cache(cache_key, [p.model_dump() for p in papers])
    return papers




# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------

def search_arxiv(
    query: str,
    *,
    limit: int = 5,
    relation: str = "related",
) -> list[ExternalPaper]:
    clean_q = re.sub(r"[^\w\s\-]", " ", query).strip()
    if not clean_q:
        return []
    cache_key = f"arxiv:search:{limit}:{clean_q.lower()}"
    cached = _read_cache(cache_key)
    if cached is not None:
        return [ExternalPaper(**{**p, "relation": relation}) for p in cached]

    params = {
        "search_query": f"all:{clean_q}",
        "start": 0,
        "max_results": limit,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    resp = _request_with_backoff(
        "https://export.arxiv.org/api/query",
        params=params,
        max_retries=1,
        timeout=8.0,
    )
    root = ET.fromstring(resp.text)
    papers: list[ExternalPaper] = []
    for entry in root.findall("atom:entry", ARXIV_NS):
        entry_id = (entry.findtext("atom:id", default="", namespaces=ARXIV_NS)).strip()
        title = re.sub(r"\s+", " ", entry.findtext("atom:title", default="", namespaces=ARXIV_NS)).strip()
        if not title or not entry_id:
            continue
        arxiv_id = entry_id.rstrip("/").split("/")[-1]
        summary = re.sub(r"\s+", " ", entry.findtext("atom:summary", default="", namespaces=ARXIV_NS)).strip()
        published = entry.findtext("atom:published", default="", namespaces=ARXIV_NS)
        year = int(published[:4]) if published[:4].isdigit() else None
        authors = [
            (a.findtext("atom:name", default="", namespaces=ARXIV_NS)).strip()
            for a in entry.findall("atom:author", ARXIV_NS)
        ]
        authors = [a for a in authors if a]
        papers.append(
            ExternalPaper(
                paper_id=f"arxiv:{arxiv_id}",
                title=title,
                authors=authors[:6],
                year=year,
                publication_date=published[:10] if published else "",
                venue="arXiv",
                abstract=summary[:700],
                url=f"https://arxiv.org/abs/{arxiv_id}",
                arxiv_id=arxiv_id,
                relation=relation,  # type: ignore[arg-type]
                source_api="arxiv",
            )
        )
    _write_cache(cache_key, [p.model_dump() for p in papers])
    return papers




# ---------------------------------------------------------------------------
# Unified search helper with fallback + deduplication
# ---------------------------------------------------------------------------

def deduplicate_papers(papers: list[ExternalPaper]) -> list[ExternalPaper]:
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    result: list[ExternalPaper] = []
    for p in papers:
        norm_title = re.sub(r"[^a-z0-9]", "", p.title.lower())
        if p.paper_id in seen_ids or (norm_title and norm_title in seen_titles):
            continue
        seen_ids.add(p.paper_id)
        if norm_title:
            seen_titles.add(norm_title)
        result.append(p)
    return result


def _paper_date_comparable(p: ExternalPaper) -> Optional[str]:
    """Normalize a paper's date to YYYY-MM-DD for cutoff filtering, or None if undated."""
    raw = (p.publication_date or "").strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", raw):
        return raw
    if re.match(r"^\d{4}-\d{2}$", raw):
        return f"{raw}-01"
    if re.match(r"^\d{4}$", raw):
        return f"{raw}-01-01"
    if p.year and 1900 <= int(p.year) <= 2100:
        return f"{int(p.year):04d}-01-01"
    return None


def filter_papers_by_cutoff(papers: list[ExternalPaper], cutoff_date: Optional[str]) -> list[ExternalPaper]:
    """Ignore papers published after `cutoff_date` (YYYY-MM-DD).

    Per master prompt: when a cutoff date is set, exclude UNDATED papers too.
    """
    cutoff = (cutoff_date or "").strip()[:10]
    if not cutoff or not re.match(r"^\d{4}-\d{2}-\d{2}$", cutoff):
        return papers
    kept: list[ExternalPaper] = []
    for p in papers:
        pdate = _paper_date_comparable(p)
        if pdate is None:
            continue  # Exclude undated papers when a cutoff is set
        if pdate <= cutoff:
            kept.append(p)
    return kept


def search_academic_papers(
    query: str,
    *,
    limit_per_source: int = 5,
    relation: str = "related",
    include_arxiv: bool = True,
    cutoff_date: Optional[str] = None,
) -> tuple[list[ExternalPaper], list[str], list[str]]:
    """Search Semantic Scholar, fall back to OpenAlex on error/empty, optionally add arXiv.

    Returns (papers, sources_used, warnings).
    """
    papers: list[ExternalPaper] = []
    sources_used: list[str] = []
    warnings: list[str] = []

    s2_ok = False
    try:
        s2_papers = search_semantic_scholar(query, limit=limit_per_source, relation=relation)
        if s2_papers:
            papers.extend(s2_papers)
            sources_used.append("semantic_scholar")
            s2_ok = True
        else:
            warnings.append(f"Semantic Scholar returned 0 results for '{query}'.")
    except Exception as exc:
        warnings.append(f"Semantic Scholar failed ({exc}); falling back to OpenAlex.")

    # Always use OpenAlex as fallback when Semantic Scholar failed or returned nothing
    if not s2_ok:
        try:
            oa_papers = search_openalex(query, limit=limit_per_source, relation=relation)
            if oa_papers:
                papers.extend(oa_papers)
                sources_used.append("openalex")
        except Exception as exc:
            warnings.append(f"OpenAlex fallback failed ({exc}).")

    if include_arxiv:
        try:
            ax_papers = search_arxiv(query, limit=max(3, limit_per_source - 1), relation=relation)
            if ax_papers:
                papers.extend(ax_papers)
                sources_used.append("arxiv")
        except Exception as exc:
            warnings.append(f"arXiv search failed ({exc}).")

    return (
        filter_papers_by_cutoff(deduplicate_papers(papers), cutoff_date),
        list(dict.fromkeys(sources_used)),
        warnings,
    )

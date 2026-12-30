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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote_plus

import ssl
import httpx

from app.config import get_settings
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

    def wait(self, max_rps: Optional[float] = None) -> None:
        rps = max_rps if max_rps is not None else get_settings().academic_api_rps
        if rps <= 0:
            return
        min_interval = 1.0 / rps
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_at
            if self._last_request_at > 0 and elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            self._last_request_at = time.monotonic()


_GLOBAL_RATE_LIMITER = _GlobalRateLimiter()

# Short circuit-breaker for Semantic Scholar when it returns 429 so we fall
# back to OpenAlex immediately instead of stalling 10-30s per query.
_S2_COOLDOWN_UNTIL = 0.0
_S2_LOCK = threading.Lock()
_S2_COOLDOWN_SECONDS = 60.0


def _s2_in_cooldown() -> bool:
    with _S2_LOCK:
        return time.monotonic() < _S2_COOLDOWN_UNTIL


def _trip_s2_cooldown(retry_after: str = "") -> None:
    global _S2_COOLDOWN_UNTIL
    with _S2_LOCK:
        seconds = float(retry_after) if retry_after.isdigit() else _S2_COOLDOWN_SECONDS
        _S2_COOLDOWN_UNTIL = max(_S2_COOLDOWN_UNTIL, time.monotonic() + max(1, seconds))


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

    with httpx.Client(verify=ssl.create_default_context(), timeout=timeout, follow_redirects=not bool(headers and "x-api-key" in headers)) as client:
        for attempt in range(max_retries + 1):
            # Enforce global 1 req/sec across all agents, threads, and retries
            scholar = url.startswith("https://api.semanticscholar.org/")
            if scholar and _s2_in_cooldown():
                raise RuntimeError("Semantic Scholar in 429 cooldown")
            _GLOBAL_RATE_LIMITER.wait()
            try:
                resp = client.get(url, params=params, headers=req_headers)
                if scholar and resp.status_code == 429:
                    retry = resp.headers.get("retry-after", "")
                    if attempt == max_retries or not retry.isdigit() or int(retry) > 8:
                        _trip_s2_cooldown(retry)
                        raise RuntimeError("Semantic Scholar rate limited (429)")
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt == max_retries:
                        resp.raise_for_status()
                    retry_after = resp.headers.get("retry-after")
                    if retry_after and retry_after.isdigit():
                        delay = min(float(retry_after), 8.0)
                    else:
                        delay = (0.8 * (2 ** attempt)) + random.uniform(0.05, 0.4)
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                return resp
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500 and exc.response.status_code != 429:
                    raise
                if attempt == max_retries:
                    raise
                time.sleep((0.8 * (2 ** attempt)) + random.uniform(0.05, 0.4))

    raise RuntimeError(f"Request failed after retries: {last_exc}")


# ---------------------------------------------------------------------------
# Semantic Scholar
# ---------------------------------------------------------------------------

def _scholar_headers():
    key = get_settings().semantic_scholar_api_key.get_secret_value().strip()
    return {"x-api-key": key} if key and not key.lower().startswith("your_") else {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_s2_paper(item: dict[str, Any], relation: str, *, retrieved_at: str = "") -> Optional[ExternalPaper]:
    title = (item.get("title") or "").strip()
    s2_id = item.get("paperId") or ""
    if not title or not s2_id:
        return None
    ext = item.get("externalIds") or {}
    authors = [a.get("name", "").strip() for a in (item.get("authors") or []) if a.get("name")]
    return ExternalPaper(
        paper_id=f"s2:{s2_id}",
        title=title,
        authors=authors[:6],
        year=item.get("year"),
        published_date=str(item.get("publicationDate") or item.get("year") or ""),
        venue=(item.get("venue") or "").strip(),
        abstract=((item.get("abstract") or "").strip())[:700],
        url=(item.get("url") or f"https://www.semanticscholar.org/paper/{s2_id}"),
        doi=str(ext.get("DOI") or ""),
        arxiv_id=str(ext.get("ArXiv") or ""),
        citation_count=item.get("citationCount"),
        relation=relation,  # type: ignore[arg-type]
        source_api="semantic_scholar",
        from_cache=False,
        retrieved_at=retrieved_at or _now_iso(),
    )


def search_semantic_scholar(
    query: str,
    *,
    limit: int = 6,
    relation: str = "related",
    bypass_cache: bool = False,
) -> list[ExternalPaper]:
    cache_key = f"s2:search:{limit}:{query.strip().lower()}"
    if not bypass_cache:
        cached = _read_cache(cache_key)
        if cached is not None:
            return [ExternalPaper(**{**p, "relation": relation, "from_cache": True}) for p in cached]

    # Fast-fail when Semantic Scholar is already rate-limited so OpenAlex takes over immediately.
    if _s2_in_cooldown():
        raise RuntimeError("Semantic Scholar in 429 cooldown; using OpenAlex fallback.")

    headers = _scholar_headers()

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
    papers = [p for item in items if (p := _parse_s2_paper(item, relation)) is not None]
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

    headers = _scholar_headers()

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
    papers = [p for row in rows if (p := _parse_s2_paper(row.get("citingPaper") or {}, "citing")) is not None]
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
    sort_by_recent: bool = False,
    bypass_cache: bool = False,
) -> list[ExternalPaper]:
    sort_key = "publication_date:desc" if sort_by_recent else "relevance_score:desc"
    cache_key = f"openalex:search:{limit}:{sort_key}:{query.strip().lower()}"
    if not bypass_cache:
        cached = _read_cache(cache_key)
        if cached is not None:
            return [ExternalPaper(**{**p, "relation": relation, "from_cache": True}) for p in cached]

    params: dict[str, Any] = {
        "search": query,
        "per-page": limit,
        "sort": sort_key,
    }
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
                published_date=str(item.get("publication_date") or item.get("publication_year") or ""),
                venue=(source_info.get("display_name") or "").strip(),
                abstract=abstract,
                url=landing_url,
                doi=doi,
                citation_count=item.get("cited_by_count"),
                relation=relation,  # type: ignore[arg-type]
                source_api="openalex",
                from_cache=False,
                retrieved_at=_now_iso(),
            )
        )
    _write_cache(cache_key, [p.model_dump() for p in papers])
    return papers


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------

def _format_arxiv_term(term: str) -> str:
    """Expand hyphenated terms so arXiv matches both 'foo-bar' and 'foo bar'."""
    if "-" in term:
        spaced = term.replace("-", " ").strip()
        if spaced and spaced != term:
            return f'(all:"{spaced}" OR all:"{term}")'
    return f'all:"{term}"'


def search_arxiv(
    query: str,
    *,
    limit: int = 5,
    relation: str = "related",
    sort_by_recent: bool = False,
    bypass_cache: bool = False,
) -> list[ExternalPaper]:
    clean_q = re.sub(r"[^\w\s\-]", " ", query).strip()
    if not clean_q:
        return []
    sort_by = "submittedDate" if sort_by_recent else "relevance"
    cache_key = f"arxiv:and:v3:{limit}:{sort_by}:{clean_q.lower()}"
    if not bypass_cache:
        cached = _read_cache(cache_key)
        if cached is not None:
            return [ExternalPaper(**{**p, "relation": relation, "from_cache": True}) for p in cached]

    params = {
        "search_query": " AND ".join(_format_arxiv_term(term) for term in clean_q.split()[:5]),
        "start": 0,
        "max_results": limit,
        "sortBy": sort_by,
        "sortOrder": "descending",
    }
    resp = _request_with_backoff("https://export.arxiv.org/api/query", params=params)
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
                published_date=published[:10] if published else (str(year) if year else ""),
                venue="arXiv",
                abstract=summary[:700],
                url=f"https://arxiv.org/abs/{arxiv_id}",
                arxiv_id=arxiv_id,
                relation=relation,  # type: ignore[arg-type]
                source_api="arxiv",
                from_cache=False,
                retrieved_at=_now_iso(),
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


def search_academic_papers(
    query: str,
    *,
    limit_per_source: int = 5,
    relation: str = "related",
    include_arxiv: bool = True,
    sort_by_recent: bool = False,
    bypass_cache: bool = False,
) -> tuple[list[ExternalPaper], list[str], list[str]]:
    """Search Semantic Scholar, fall back to OpenAlex on error/empty, optionally add arXiv.

    Returns (papers, sources_used, warnings).
    """
    papers: list[ExternalPaper] = []
    sources_used: list[str] = []
    warnings: list[str] = []

    s2_ok = False
    if not sort_by_recent:
        try:
            s2_papers = search_semantic_scholar(query, limit=limit_per_source, relation=relation, bypass_cache=bypass_cache)
            if s2_papers:
                papers.extend(s2_papers)
                sources_used.append("semantic_scholar")
                s2_ok = True
            else:
                warnings.append(f"Semantic Scholar returned 0 results for '{query}'.")
        except Exception as exc:
            reason = "rate limited (429)" if "429" in str(exc) else "unavailable"
            warnings.append(f"Semantic Scholar {reason}; falling back to OpenAlex.")

    # Always use OpenAlex as fallback (or explicitly for recent-paper searches)
    if not s2_ok or sort_by_recent:
        try:
            oa_papers = search_openalex(
                query,
                limit=limit_per_source,
                relation=relation,
                sort_by_recent=sort_by_recent,
                bypass_cache=bypass_cache,
            )
            if oa_papers:
                papers.extend(oa_papers)
                sources_used.append("openalex")
        except Exception as exc:
            warnings.append(f"OpenAlex fallback failed ({exc}).")

    if include_arxiv:
        try:
            ax_papers = search_arxiv(
                query,
                limit=max(3, limit_per_source - 1),
                relation=relation,
                sort_by_recent=sort_by_recent,
                bypass_cache=bypass_cache,
            )
            if ax_papers:
                papers.extend(ax_papers)
                sources_used.append("arxiv")
        except Exception as exc:
            warnings.append(f"arXiv search failed ({exc}).")

    return deduplicate_papers(papers), list(dict.fromkeys(sources_used)), warnings

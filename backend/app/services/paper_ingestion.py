"""Universal research paper URL ingestion pipeline.

Resolution flow for any public http(s) research paper URL:
1. Identify the publisher or research library from the URL.
2. Extract the paper's DOI, identifiers (arXiv ID, PMCID, PMID), and metadata.
3. Check whether full-text XML (JATS) or full-text HTML is openly available.
4. If not, look for an authorized open-access version (OpenAlex, Europe PMC,
   Semantic Scholar openAccessPdf, optional Unpaywall when email is set).
5. If only an accessible PDF exists, download and parse that PDF with PyMuPDF.
6. If the paper is restricted/paywalled/gated and no authorized copy is found,
   raise RestrictedPaperError asking the user to upload a copy they are authorized to use.

Security guarantees:
- Only public http:// and https:// URLs are allowed (SSRF protection on every request
  and every redirect target via `assert_public_url`).
- Never bypasses paywalls, authentication, CAPTCHAs, or anti-bot challenges.
- Uses only authorized open-access repositories and publisher-provided links.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Optional
from urllib.parse import quote, urljoin, urlparse

import httpx

from app.config import get_settings
from app.schemas import PaperIngestionInfo, PaperPage, PaperSection, ParsedPaper
from app.services.citation_apis import (
    _clean_optional_key,
    _wait_for_api_provider,
)
from app.services.pdf_loader import (
    MAX_REDIRECTS,
    USER_AGENT,
    PDFValidationError,
    assert_public_url,
    detect_sections,
    normalize_pdf_url,
    parse_pdf_bytes,
    verify_pdf_bytes,
)

# ---------------------------------------------------------------------------
# Public exception
# ---------------------------------------------------------------------------


class RestrictedPaperError(PDFValidationError):
    """Raised when a paper is paywalled/restricted and no authorized OA version exists."""

    def __init__(
        self,
        message: str,
        *,
        publisher: str = "Unknown",
        doi: Optional[str] = None,
        url: str = "",
    ) -> None:
        super().__init__(message)
        self.publisher = publisher
        self.doi = doi
        self.url = url


# ---------------------------------------------------------------------------
# Publisher & identifier patterns
# ---------------------------------------------------------------------------

_PUBLISHER_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(^|\.)arxiv\.org$", re.I), "arXiv"),
    (re.compile(r"(^|\.)pmc\.ncbi\.nlm\.nih\.gov$|^www\.ncbi\.nlm\.nih\.gov$", re.I), "PubMed Central"),
    (re.compile(r"(^|\.)pubmed\.ncbi\.nlm\.nih\.gov$", re.I), "PubMed"),
    (re.compile(r"(^|\.)europepmc\.org$", re.I), "Europe PMC"),
    (re.compile(r"(^|\.)biorxiv\.org$", re.I), "bioRxiv"),
    (re.compile(r"(^|\.)medrxiv\.org$", re.I), "medRxiv"),
    (re.compile(r"(^|\.)aclanthology\.org$", re.I), "ACL Anthology"),
    (re.compile(r"(^|\.)openreview\.net$", re.I), "OpenReview"),
    (re.compile(r"(^|\.)proceedings\.mlr\.press$", re.I), "PMLR"),
    (re.compile(r"(^|\.)nature\.com$", re.I), "Nature"),
    (re.compile(r"(^|\.)link\.springer\.com$|(^|\.)springer\.com$|(^|\.)springeropen\.com$", re.I), "Springer"),
    (re.compile(r"(^|\.)sciencedirect\.com$|(^|\.)elsevier\.com$", re.I), "Elsevier / ScienceDirect"),
    (re.compile(r"(^|\.)ieeexplore\.ieee\.org$", re.I), "IEEE Xplore"),
    (re.compile(r"(^|\.)dl\.acm\.org$", re.I), "ACM Digital Library"),
    (re.compile(r"(^|\.)onlinelibrary\.wiley\.com$", re.I), "Wiley"),
    (re.compile(r"(^|\.)tandfonline\.com$", re.I), "Taylor & Francis"),
    (re.compile(r"(^|\.)academic\.oup\.com$", re.I), "Oxford Academic"),
    (re.compile(r"(^|\.)cambridge\.org$", re.I), "Cambridge Core"),
    (re.compile(r"(^|\.)journals\.sagepub\.com$", re.I), "SAGE Journals"),
    (re.compile(r"(^|\.)journals\.plos\.org$|(^|\.)plos\.org$", re.I), "PLOS"),
    (re.compile(r"(^|\.)frontiersin\.org$", re.I), "Frontiers"),
    (re.compile(r"(^|\.)mdpi\.com$", re.I), "MDPI"),
    (re.compile(r"(^|\.)cell\.com$", re.I), "Cell Press"),
    (re.compile(r"(^|\.)science\.org$", re.I), "Science (AAAS)"),
    (re.compile(r"(^|\.)pnas\.org$", re.I), "PNAS"),
    (re.compile(r"(^|\.)jstor\.org$", re.I), "JSTOR"),
    (re.compile(r"(^|\.)ssrn\.com$|(^|\.)papers\.ssrn\.com$", re.I), "SSRN"),
    (re.compile(r"(^|\.)zenodo\.org$", re.I), "Zenodo"),
    (re.compile(r"(^|\.)hal\.science$|(^|\.)hal\.archives-ouvertes\.fr$", re.I), "HAL"),
    (re.compile(r"(^|\.)semanticscholar\.org$", re.I), "Semantic Scholar"),
    (re.compile(r"(^|\.)openalex\.org$", re.I), "OpenAlex"),
    (re.compile(r"^(dx\.)?doi\.org$", re.I), "DOI Resolver"),
]

_DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s\"'<>\]\)&,;]+)", re.I)
_ARXIV_ID_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf|html)/([a-zA-Z0-9.\-/]+?)(?:\.pdf)?(?:\?.*|#.*)?$",
    re.I,
)
_PMCID_RE = re.compile(r"\b(PMC\d{4,10})\b", re.I)
_PMID_URL_RE = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d{4,10})", re.I)

_PAYWALL_MARKERS = (
    "purchase this article",
    "buy this article",
    "get access",
    "institutional access",
    "sign in to access",
    "log in to access",
    "subscribe to read",
    "access through your institution",
    "rent this article",
    "full access requires",
    "you do not have access",
    "paywall",
)

_BOT_CHALLENGE_MARKERS = (
    "verify you are human",
    "checking your browser",
    "just a moment...",
    "cf-turnstile",
    "g-recaptcha",
    "hcaptcha",
    "enable javascript and cookies to continue",
)

_ACADEMIC_SECTION_CUES = (
    "abstract",
    "introduction",
    "method",
    "methodology",
    "experiment",
    "evaluation",
    "results",
    "discussion",
    "conclusion",
    "limitations",
    "references",
)

MAX_HTML_BYTES = 8 * 1024 * 1024  # 8 MB cap for HTML/XML downloads
LOGICAL_PAGE_CHARS = 3200  # Paginate full-text HTML/XML into ~1-page chunks for [Page N] verification


@dataclass
class ExtractedMetadata:
    publisher: str = "Unknown"
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    pmcid: Optional[str] = None
    pmid: Optional[str] = None
    title: str = ""
    authors: list[str] = field(default_factory=list)
    year: Optional[int] = None
    venue: str = ""
    pdf_url: Optional[str] = None
    fulltext_html_url: Optional[str] = None
    fulltext_xml_url: Optional[str] = None


# ---------------------------------------------------------------------------
# Step 1: Identify publisher or research library
# ---------------------------------------------------------------------------


def identify_publisher(url: str) -> str:
    """Identify the publisher, preprint server, or research library for a URL."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()

    if host == "www.ncbi.nlm.nih.gov" and "/pmc/" not in path:
        if "/pubmed" in path:
            return "PubMed"
        return "NCBI"

    for pattern, label in _PUBLISHER_RULES:
        if pattern.search(host):
            return label

    if path.endswith(".pdf"):
        return "Direct PDF"
    return host or "Unknown"


# ---------------------------------------------------------------------------
# Step 2: Extract DOI and metadata from URL & HTML
# ---------------------------------------------------------------------------


def normalize_doi(raw: Optional[str]) -> Optional[str]:
    """Normalize a DOI string to bare lowercase form (e.g. '10.1038/s41586-024-00001-1')."""
    if not raw:
        return None
    s = raw.strip()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.I)
    s = re.sub(r"^doi:\s*", "", s, flags=re.I)
    m = _DOI_RE.search(s)
    if not m:
        return None
    doi = m.group(1).rstrip(".,;:/")
    # Strip trailing path fragments commonly appended on publisher sites
    doi = re.sub(r"/(?:full|pdf|abstract|html|epdf|meta)$", "", doi, flags=re.I)
    return doi.lower() if doi else None


def extract_ids_from_url(url: str) -> ExtractedMetadata:
    """Extract publisher, DOI, arXiv ID, PMCID, and PMID directly from a URL."""
    meta = ExtractedMetadata(publisher=identify_publisher(url))
    if not url:
        return meta

    m_arxiv = _ARXIV_ID_RE.search(url)
    if m_arxiv:
        meta.arxiv_id = m_arxiv.group(1).strip("/")

    m_pmc = _PMCID_RE.search(url)
    if m_pmc:
        meta.pmcid = m_pmc.group(1).upper()

    m_pmid = _PMID_URL_RE.search(url)
    if m_pmid:
        meta.pmid = m_pmid.group(1)

    parsed = urlparse(url)
    if "doi.org" in (parsed.hostname or "").lower():
        meta.doi = normalize_doi(parsed.path.lstrip("/"))
    else:
        meta.doi = normalize_doi(url)

    return meta


class _MetaTagParser(HTMLParser):
    """Lightweight stdlib parser extracting academic <meta> tags and JSON-LD blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.meta_pairs: list[tuple[str, str]] = []
        self.json_ld_blocks: list[str] = []
        self._in_json_ld = False
        self._json_buf: list[str] = []
        self._in_title = False
        self.page_title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
        if t == "meta":
            key = (attr_map.get("name") or attr_map.get("property") or "").lower()
            val = attr_map.get("content") or ""
            if key and val:
                self.meta_pairs.append((key, val))
        elif t == "script" and "ld+json" in (attr_map.get("type") or "").lower():
            self._in_json_ld = True
            self._json_buf = []
        elif t == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_json_ld:
            raw = "".join(self._json_buf).strip()
            if raw:
                self.json_ld_blocks.append(raw)
            self._in_json_ld = False
            self._json_buf = []
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_json_ld:
            self._json_buf.append(data)
        elif self._in_title:
            self.page_title_parts.append(data)


def _extract_year(raw: str) -> Optional[int]:
    m = re.search(r"\b(19|20)\d{2}\b", raw or "")
    return int(m.group(0)) if m else None


def extract_metadata_from_html(html_text: str, base_url: str, base_meta: Optional[ExtractedMetadata] = None) -> ExtractedMetadata:
    """Enrich ExtractedMetadata using Highwire/Dublin Core <meta> tags and JSON-LD."""
    meta = base_meta or extract_ids_from_url(base_url)
    parser = _MetaTagParser()
    try:
        parser.feed(html_text)
    except Exception:
        return meta

    for key, val in parser.meta_pairs:
        if key in ("citation_doi", "prism.doi", "dc.identifier", "dc.identifier.doi", "bepress_citation_doi"):
            if not meta.doi:
                candidate = normalize_doi(val)
                if candidate:
                    meta.doi = candidate
        elif key in ("citation_title", "dc.title", "og:title") and not meta.title:
            meta.title = val
        elif key in ("citation_author", "dc.creator", "author"):
            if val and val not in meta.authors:
                meta.authors.append(val)
        elif key in ("citation_publication_date", "citation_date", "dc.date", "prism.publicationdate"):
            if not meta.year:
                meta.year = _extract_year(val)
        elif key in ("citation_journal_title", "citation_conference_title", "prism.publicationname") and not meta.venue:
            meta.venue = val
        elif key in ("citation_pdf_url", "bepress_citation_pdf_url") and not meta.pdf_url:
            meta.pdf_url = urljoin(base_url, val)
        elif key == "citation_fulltext_html_url" and not meta.fulltext_html_url:
            meta.fulltext_html_url = urljoin(base_url, val)
        elif key == "citation_xml_url" and not meta.fulltext_xml_url:
            meta.fulltext_xml_url = urljoin(base_url, val)

    # Parse JSON-LD for missing DOI/title/authors
    for block in parser.json_ld_blocks:
        try:
            data = json.loads(block)
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        for obj in items:
            if not isinstance(obj, dict):
                continue
            if not meta.doi:
                for field_name in ("identifier", "sameAs", "@id", "url"):
                    v = obj.get(field_name)
                    if isinstance(v, str):
                        cand = normalize_doi(v)
                        if cand:
                            meta.doi = cand
                            break
                    elif isinstance(v, dict) and isinstance(v.get("value"), str):
                        cand = normalize_doi(v["value"])
                        if cand:
                            meta.doi = cand
                            break
            if not meta.title and isinstance(obj.get("headline"), str):
                meta.title = obj["headline"].strip()
            if not meta.authors and isinstance(obj.get("author"), list):
                for a in obj["author"]:
                    if isinstance(a, dict) and a.get("name"):
                        meta.authors.append(str(a["name"]).strip())
                    elif isinstance(a, str) and a.strip():
                        meta.authors.append(a.strip())

    if not meta.title:
        title_str = "".join(parser.page_title_parts).strip()
        if title_str:
            meta.title = title_str[:200]

    # Also scan for PMC ID in HTML if not yet known
    if not meta.pmcid:
        m_pmc = _PMCID_RE.search(html_text[:50000])
        if m_pmc:
            meta.pmcid = m_pmc.group(1).upper()

    return meta


# ---------------------------------------------------------------------------
# Step 3: Full-text XML (JATS) & HTML parsing + paywall/bot detection
# ---------------------------------------------------------------------------


def _detect_restriction_reason(status_code: int, html_text: str) -> Optional[str]:
    """Return a short human-readable reason if a response is gated or paywalled."""
    if status_code in (401, 403, 451):
        return f"HTTP {status_code} access denied"
    low = (html_text or "")[:80000].lower()
    if any(marker in low for marker in _BOT_CHALLENGE_MARKERS):
        return "automated access / CAPTCHA verification gate"
    if any(marker in low for marker in _PAYWALL_MARKERS):
        # Only flag as paywalled if page lacks substantial open academic body text
        section_hits = sum(1 for cue in _ACADEMIC_SECTION_CUES if cue in low)
        if len(low) < 25000 or section_hits < 3:
            return "paywall or institutional sign-in required"
    return None


def _paginate_sections(sections: list[PaperSection], page_chars: int = LOGICAL_PAGE_CHARS) -> tuple[list[PaperPage], list[PaperSection]]:
    """Convert structured sections into 1-indexed logical PaperPages with accurate page spans."""
    pages: list[PaperPage] = []
    updated_sections: list[PaperSection] = []
    current_lines: list[str] = []
    current_len = 0
    page_num = 1

    def _flush_page() -> None:
        nonlocal current_lines, current_len, page_num
        text = "\n".join(current_lines).strip()
        if text:
            pages.append(PaperPage(page=page_num, text=text))
            page_num += 1
        current_lines = []
        current_len = 0

    for sec in sections:
        sec_text = sec.text.strip()
        if not sec_text:
            continue
        heading_line = sec.title.strip()
        start_page = page_num
        sec_buf: list[str] = []

        if heading_line:
            if current_len + len(heading_line) > page_chars and current_lines:
                _flush_page()
                start_page = page_num
            current_lines.append(heading_line)
            current_len += len(heading_line) + 1
            sec_buf.append(heading_line)

        for para in sec_text.split("\n\n"):
            p = para.strip()
            if not p:
                continue
            if current_len + len(p) > page_chars and current_lines:
                _flush_page()
            current_lines.append(p)
            current_len += len(p) + 2
            sec_buf.append(p)

        end_page = page_num if current_lines else max(start_page, page_num - 1)
        updated_sections.append(
            PaperSection(
                title=heading_line or "Section",
                start_page=start_page,
                end_page=end_page,
                text="\n\n".join(sec_buf),
            )
        )

    _flush_page()
    return pages, updated_sections


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _elem_text(elem: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(elem.itertext())).strip()


def parse_jats_xml(
    xml_bytes: bytes,
    source: str,
    meta: ExtractedMetadata,
    *,
    ingestion_info: Optional[PaperIngestionInfo] = None,
) -> Optional[ParsedPaper]:
    """Parse JATS / PMC full-text XML into a ParsedPaper. Returns None if insufficient body text."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None

    title = meta.title
    authors = list(meta.authors)
    sections: list[PaperSection] = []

    for el in root.iter():
        tag = _local_tag(el.tag)
        if tag == "article-title" and not title:
            title = _elem_text(el)
        elif tag == "contrib" and el.attrib.get("contrib-type") == "author":
            given = ""
            surname = ""
            for sub in el.iter():
                st = _local_tag(sub.tag)
                if st == "given-names" and sub.text:
                    given = sub.text.strip()
                elif st == "surname" and sub.text:
                    surname = sub.text.strip()
            full = " ".join(p for p in (given, surname) if p)
            if full and full not in authors:
                authors.append(full)

    # Extract abstract
    for el in root.iter():
        if _local_tag(el.tag) == "abstract":
            abs_text = _elem_text(el)
            if abs_text:
                sections.append(PaperSection(title="Abstract", start_page=1, end_page=1, text=abs_text))
                break

    # Extract top-level body sections
    body = next((el for el in root.iter() if _local_tag(el.tag) == "body"), None)
    if body is None:
        return None

    def _walk_sec(node: ET.Element, depth: int = 0) -> None:
        heading = ""
        paragraphs: list[str] = []
        child_secs: list[ET.Element] = []
        for child in list(node):
            ct = _local_tag(child.tag)
            if ct == "title" and not heading:
                heading = _elem_text(child)
            elif ct == "p":
                txt = _elem_text(child)
                if txt:
                    paragraphs.append(txt)
            elif ct == "table-wrap":
                txt = _elem_text(child)
                if txt:
                    paragraphs.append(f"[Table] {txt}")
            elif ct == "sec":
                child_secs.append(child)
        if paragraphs or (heading and not child_secs):
            sections.append(
                PaperSection(
                    title=heading or "Body",
                    start_page=1,
                    end_page=1,
                    text="\n\n".join(paragraphs),
                )
            )
        for cs in child_secs:
            _walk_sec(cs, depth + 1)

    top_secs = [c for c in list(body) if _local_tag(c.tag) == "sec"]
    if top_secs:
        for s in top_secs:
            _walk_sec(s)
    else:
        paras = [_elem_text(c) for c in body.iter() if _local_tag(c.tag) == "p"]
        paras = [p for p in paras if p]
        if paras:
            sections.append(PaperSection(title="Body", start_page=1, end_page=1, text="\n\n".join(paras)))

    total_chars = sum(len(s.text) for s in sections)
    if total_chars < 1500:
        return None

    pages, paged_sections = _paginate_sections(sections)
    preview = "\n\n".join(f"[Page {p.page}]\n{p.text}" for p in pages[:2])[:2000]
    return ParsedPaper(
        title=title or "Untitled Paper",
        authors=authors,
        num_pages=len(pages),
        source=source,
        pages=pages,
        sections=paged_sections,
        full_text_preview=preview,
        ingestion=ingestion_info,
    )


class _ArticleHTMLParser(HTMLParser):
    """Extract clean headings, paragraphs, and table text from scholarly HTML."""

    _SKIP_TAGS = {"script", "style", "nav", "footer", "header", "aside", "noscript", "svg", "form", "button"}
    _HEADING_TAGS = {"h1", "h2", "h3", "h4"}
    _BLOCK_TAGS = {"p", "li", "figcaption", "caption"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_article = False
        self._article_depth = 0
        self._found_article = False
        self._current_tag: Optional[str] = None
        self._buf: list[str] = []
        self.blocks_all: list[tuple[str, str]] = []  # (kind: 'heading'|'text', content)
        self.blocks_article: list[tuple[str, str]] = []

    def _emit(self, kind: str) -> None:
        txt = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf = []
        if not txt:
            return
        self.blocks_all.append((kind, txt))
        if self._in_article:
            self.blocks_article.append((kind, txt))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in ("article", "main"):
            self._found_article = True
            self._in_article = True
            self._article_depth += 1
        elif t in self._HEADING_TAGS:
            self._current_tag = "heading"
            self._buf = []
        elif t in self._BLOCK_TAGS:
            self._current_tag = "text"
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t in self._HEADING_TAGS and self._current_tag == "heading":
            self._emit("heading")
            self._current_tag = None
        elif t in self._BLOCK_TAGS and self._current_tag == "text":
            self._emit("text")
            self._current_tag = None
        elif t in ("article", "main") and self._in_article:
            self._article_depth -= 1
            if self._article_depth <= 0:
                self._in_article = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and self._current_tag:
            self._buf.append(data)


def parse_fulltext_html(
    html_text: str,
    source: str,
    meta: ExtractedMetadata,
    *,
    ingestion_info: Optional[PaperIngestionInfo] = None,
) -> Optional[ParsedPaper]:
    """Parse full-text scholarly HTML if it contains genuine multi-section body text."""
    if _detect_restriction_reason(200, html_text):
        return None

    parser = _ArticleHTMLParser()
    try:
        parser.feed(html_text)
    except Exception:
        return None

    blocks = parser.blocks_article if sum(len(t) for _, t in parser.blocks_article) >= 2500 else parser.blocks_all
    total_chars = sum(len(t) for _, t in blocks)
    if total_chars < 2500:
        return None

    low_joined = " ".join(t.lower() for _, t in blocks)
    section_hits = sum(1 for cue in _ACADEMIC_SECTION_CUES if cue in low_joined)
    if section_hits < 2:
        return None

    sections: list[PaperSection] = []
    cur_title = "Header / Abstract"
    cur_paras: list[str] = []

    def _flush() -> None:
        if cur_paras:
            sections.append(
                PaperSection(title=cur_title, start_page=1, end_page=1, text="\n\n".join(cur_paras))
            )

    for kind, content in blocks:
        if kind == "heading" and len(content) <= 120:
            _flush()
            cur_title = content
            cur_paras = []
        else:
            cur_paras.append(content)
    _flush()

    if not sections:
        return None

    pages, paged_sections = _paginate_sections(sections)
    if not pages:
        return None
    # Re-run heading-based section detection if HTML had almost no heading tags
    if len(paged_sections) <= 1:
        paged_sections = detect_sections(pages)

    preview = "\n\n".join(f"[Page {p.page}]\n{p.text}" for p in pages[:2])[:2000]
    return ParsedPaper(
        title=meta.title or "Untitled Paper",
        authors=list(meta.authors),
        num_pages=len(pages),
        source=source,
        pages=pages,
        sections=paged_sections,
        full_text_preview=preview,
        ingestion=ingestion_info,
    )


# ---------------------------------------------------------------------------
# SSRF-safe HTTP fetch helper
# ---------------------------------------------------------------------------


@dataclass
class _FetchResult:
    status_code: int
    final_url: str
    content_type: str
    body: bytes
    error: Optional[str] = None


def _safe_fetch(
    url: str,
    *,
    accept: str = "text/html,application/xhtml+xml,application/xml,application/pdf;q=0.9,*/*;q=0.8",
    max_bytes: int = MAX_HTML_BYTES,
    timeout_seconds: float = 20.0,
) -> _FetchResult:
    """Fetch a public URL with manual redirect validation and strict byte cap."""
    current_url = url.strip()
    headers = {"User-Agent": USER_AGENT, "Accept": accept}

    with httpx.Client(follow_redirects=False, timeout=timeout_seconds) as client:
        for _ in range(MAX_REDIRECTS + 1):
            assert_public_url(current_url)
            try:
                with client.stream("GET", current_url, headers=headers) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            return _FetchResult(resp.status_code, current_url, "", b"", "Redirect missing Location header")
                        current_url = urljoin(current_url, location)
                        continue

                    ctype = (resp.headers.get("content-type") or "").lower()
                    if resp.status_code >= 400:
                        return _FetchResult(resp.status_code, current_url, ctype, b"")

                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise PDFValidationError(
                                f"Downloaded resource exceeds the {max_bytes // (1024 * 1024)} MB size limit."
                            )
                        chunks.append(chunk)
                    return _FetchResult(resp.status_code, current_url, ctype, b"".join(chunks))
            except httpx.HTTPError as exc:
                return _FetchResult(0, current_url, "", b"", str(exc))

    raise PDFValidationError("Too many redirects while fetching the paper URL.")


# ---------------------------------------------------------------------------
# Step 4: Authorized open-access lookup (OpenAlex, Europe PMC, S2, Unpaywall)
# ---------------------------------------------------------------------------


@dataclass
class _OACandidate:
    url: str
    source: str
    kind: str  # "xml" | "pdf" | "html"


def find_open_access_candidates(meta: ExtractedMetadata, timeout_seconds: float = 12.0) -> list[_OACandidate]:
    """Search authorized open-access repositories for full-text XML, PDF, or HTML."""
    candidates: list[_OACandidate] = []
    seen_urls: set[str] = set()

    def _add(url: Optional[str], source: str, kind: str) -> None:
        if not url or not url.startswith(("http://", "https://")):
            return
        if url in seen_urls:
            return
        seen_urls.add(url)
        candidates.append(_OACandidate(url=url, source=source, kind=kind))

    # 1. Known PMCID -> Europe PMC JATS full-text XML (highest fidelity!)
    if meta.pmcid:
        _add(
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{meta.pmcid}/fullTextXML",
            "europepmc",
            "xml",
        )

    # 2. Known arXiv ID -> direct arXiv PDF
    if meta.arxiv_id:
        _add(f"https://arxiv.org/pdf/{meta.arxiv_id}", "arxiv", "pdf")

    s = get_settings()

    # 3. Europe PMC lookup by DOI or PMID
    if meta.doi or meta.pmid:
        query = f'DOI:"{meta.doi}"' if meta.doi else f"EXT_ID:{meta.pmid}"
        epmc_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={quote(query)}&format=json&pageSize=1"
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                r = client.get(epmc_url, headers={"User-Agent": USER_AGENT})
            if r.status_code == 200:
                results = (r.json().get("resultList") or {}).get("result") or []
                if results:
                    hit = results[0]
                    pmcid = (hit.get("pmcid") or "").strip().upper()
                    is_oa = str(hit.get("isOpenAccess") or "").upper() == "Y"
                    if pmcid and not meta.pmcid:
                        meta.pmcid = pmcid
                    if pmcid and (is_oa or hit.get("inEPMC") == "Y"):
                        _add(
                            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                            "europepmc",
                            "xml",
                        )
                    for u in ((hit.get("fullTextUrlList") or {}).get("fullTextUrl") or []):
                        if str(u.get("availabilityCode") or "").upper() == "OA":
                            style = str(u.get("documentStyle") or "").lower()
                            if style == "pdf":
                                _add(u.get("url"), "europepmc", "pdf")
                            elif style == "html":
                                _add(u.get("url"), "europepmc", "html")
        except Exception:
            pass

    # 4. OpenAlex lookup by DOI
    if meta.doi:
        _wait_for_api_provider("openalex")
        oa_key = _clean_optional_key(s.openalex_api_key)
        params: dict[str, str] = {}
        if oa_key:
            params["api_key"] = oa_key
        oa_url = f"https://api.openalex.org/works/https://doi.org/{quote(meta.doi, safe='/')}"
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                r = client.get(oa_url, params=params, headers={"User-Agent": USER_AGENT})
            if r.status_code == 200:
                work = r.json()
                if not meta.title and work.get("title"):
                    meta.title = str(work["title"]).strip()
                if not meta.year and work.get("publication_year"):
                    meta.year = int(work["publication_year"])
                best = work.get("best_oa_location") or {}
                if best.get("pdf_url"):
                    _add(best["pdf_url"], "openalex", "pdf")
                if best.get("landing_page_url") and best.get("is_oa"):
                    _add(best["landing_page_url"], "openalex", "html")
                oa_block = work.get("open_access") or {}
                if oa_block.get("is_oa") and oa_block.get("oa_url"):
                    u = str(oa_block["oa_url"])
                    _add(u, "openalex", "pdf" if u.lower().endswith(".pdf") else "html")
                for loc in work.get("locations") or []:
                    if loc.get("is_oa") and loc.get("pdf_url"):
                        _add(loc["pdf_url"], "openalex", "pdf")
        except Exception:
            pass

    # 5. Semantic Scholar openAccessPdf lookup by DOI or arXiv ID
    s2_id = f"DOI:{meta.doi}" if meta.doi else (f"ARXIV:{meta.arxiv_id}" if meta.arxiv_id else None)
    if s2_id:
        _wait_for_api_provider("semantic_scholar")
        headers = {"User-Agent": USER_AGENT}
        s2_key = _clean_optional_key(s.semantic_scholar_api_key)
        if s2_key:
            headers["x-api-key"] = s2_key
        s2_url = f"https://api.semanticscholar.org/graph/v1/paper/{quote(s2_id, safe=':/')}?fields=title,year,openAccessPdf,authors,venue"
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                r = client.get(s2_url, headers=headers)
            if r.status_code == 200:
                data = r.json()
                if not meta.title and data.get("title"):
                    meta.title = str(data["title"]).strip()
                if not meta.year and data.get("year"):
                    meta.year = int(data["year"])
                oa_pdf = (data.get("openAccessPdf") or {}).get("url")
                if oa_pdf:
                    _add(oa_pdf, "semantic_scholar", "pdf")
        except Exception:
            pass

    # 6. Unpaywall (only if email is configured in .env)
    email = (s.openalex_email or "").strip()
    if meta.doi and email and "@" in email:
        upw_url = f"https://api.unpaywall.org/v2/{quote(meta.doi, safe='/')}?email={quote(email)}"
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                r = client.get(upw_url, headers={"User-Agent": USER_AGENT})
            if r.status_code == 200:
                data = r.json()
                best = data.get("best_oa_location") or {}
                if best.get("url_for_pdf"):
                    _add(best["url_for_pdf"], "unpaywall", "pdf")
                elif best.get("url"):
                    _add(best["url"], "unpaywall", "html")
        except Exception:
            pass

    return candidates


def _restricted_message(meta: ExtractedMetadata, reason: str) -> str:
    label = meta.publisher or "the publisher"
    doi_part = f" (DOI: {meta.doi})" if meta.doi else ""
    reason_part = f" ({reason})" if reason else ""
    return (
        f"This paper from {label}{doi_part} appears to be restricted{reason_part}, "
        "and no authorized open-access full-text HTML, XML, or PDF version was found. "
        "Please upload a PDF copy you are authorized to use."
    )


def _try_parse_oa_candidate(
    cand: _OACandidate,
    meta: ExtractedMetadata,
    original_url: str,
    steps: list[str],
    max_pdf_bytes: int,
) -> Optional[ParsedPaper]:
    try:
        assert_public_url(cand.url)
    except PDFValidationError:
        return None

    res = _safe_fetch(
        cand.url,
        max_bytes=max_pdf_bytes if cand.kind == "pdf" else MAX_HTML_BYTES,
    )
    if res.error or res.status_code >= 400 or not res.body:
        return None

    info = PaperIngestionInfo(
        original_url=original_url,
        final_url=res.final_url,
        publisher=meta.publisher,
        source_type="fulltext_xml" if cand.kind == "xml" else ("open_access_pdf" if cand.kind == "pdf" else "fulltext_html"),
        doi=meta.doi,
        arxiv_id=meta.arxiv_id,
        pmcid=meta.pmcid,
        pmid=meta.pmid,
        venue=meta.venue,
        year=meta.year,
        oa_source=cand.source,
        steps_taken=list(steps),
    )

    if cand.kind == "xml" or "xml" in res.content_type:
        parsed = parse_jats_xml(res.body, source=res.final_url, meta=meta, ingestion_info=info)
        if parsed:
            info.steps_taken.append(f"Loaded full-text JATS XML from {cand.source}")
            parsed.ingestion = info
            return parsed

    if cand.kind == "pdf" or "application/pdf" in res.content_type or b"%PDF-" in res.body[:1024]:
        try:
            verify_pdf_bytes(res.body, max_pdf_bytes)
            parsed = parse_pdf_bytes(res.body, source=res.final_url)
            info.source_type = "open_access_pdf"
            info.steps_taken.append(f"Loaded authorized open-access PDF from {cand.source}")
            parsed.ingestion = info
            return parsed
        except PDFValidationError:
            return None

    html_text = res.body.decode("utf-8", errors="replace")
    parsed = parse_fulltext_html(html_text, source=res.final_url, meta=meta, ingestion_info=info)
    if parsed:
        info.source_type = "fulltext_html"
        info.steps_taken.append(f"Loaded full-text HTML from {cand.source}")
        parsed.ingestion = info
        return parsed
    return None


# ---------------------------------------------------------------------------
# Main universal entrypoint
# ---------------------------------------------------------------------------


def ingest_paper_from_url(
    raw_url: str,
    max_bytes: Optional[int] = None,
    timeout_seconds: float = 30.0,
) -> ParsedPaper:
    """Universal research paper URL ingestion pipeline (Steps 1-6)."""
    settings = get_settings()
    limit = max_bytes if max_bytes is not None else settings.max_pdf_bytes

    original_url = raw_url.strip()
    if not original_url:
        raise PDFValidationError("Please provide a research paper URL.")

    normalized_url = normalize_pdf_url(original_url)
    assert_public_url(normalized_url)

    steps: list[str] = []
    # Step 1 & 2 (initial pass from URL)
    meta = extract_ids_from_url(original_url)
    steps.append(f"Identified source: {meta.publisher}")
    if meta.doi:
        steps.append(f"Extracted DOI from URL: {meta.doi}")
    if meta.arxiv_id:
        steps.append(f"Extracted arXiv ID: {meta.arxiv_id}")
    if meta.pmcid:
        steps.append(f"Extracted PMCID: {meta.pmcid}")

    # Fast path: arXiv /abs/ or /pdf/ normalizes straight to direct PDF (keep exact existing behavior)
    if meta.publisher == "arXiv" and "/html/" not in original_url.lower():
        res = _safe_fetch(normalized_url, accept="application/pdf,*/*;q=0.8", max_bytes=limit, timeout_seconds=timeout_seconds)
        if not res.error and res.status_code == 200 and b"%PDF-" in res.body[:1024]:
            parsed = parse_pdf_bytes(res.body, source=res.final_url)
            steps.append("Loaded accessible PDF from arXiv")
            parsed.ingestion = PaperIngestionInfo(
                original_url=original_url,
                final_url=res.final_url,
                publisher="arXiv",
                source_type="direct_pdf",
                doi=meta.doi,
                arxiv_id=meta.arxiv_id,
                steps_taken=steps,
            )
            return parsed

    # Fetch the target URL (supports PDF, XML, or HTML landing page)
    res = _safe_fetch(normalized_url, max_bytes=limit, timeout_seconds=timeout_seconds)
    restriction_reason: Optional[str] = None

    # Update publisher/IDs if redirects resolved to a publisher page (e.g. doi.org -> nature.com)
    if res.final_url and res.final_url != original_url:
        redirect_meta = extract_ids_from_url(res.final_url)
        if meta.publisher in ("DOI Resolver", "Unknown") and redirect_meta.publisher not in ("DOI Resolver", "Unknown"):
            meta.publisher = redirect_meta.publisher
            steps.append(f"Redirected to publisher: {meta.publisher}")
        meta.doi = meta.doi or redirect_meta.doi
        meta.arxiv_id = meta.arxiv_id or redirect_meta.arxiv_id
        meta.pmcid = meta.pmcid or redirect_meta.pmcid
        meta.pmid = meta.pmid or redirect_meta.pmid

    # Direct PDF response
    if not res.error and res.status_code == 200 and (
        "application/pdf" in res.content_type or b"%PDF-" in res.body[:1024]
    ):
        parsed = parse_pdf_bytes(res.body, source=res.final_url)
        steps.append("Processed accessible PDF directly")
        parsed.ingestion = PaperIngestionInfo(
            original_url=original_url,
            final_url=res.final_url,
            publisher=meta.publisher,
            source_type="direct_pdf",
            doi=meta.doi,
            arxiv_id=meta.arxiv_id,
            pmcid=meta.pmcid,
            pmid=meta.pmid,
            venue=meta.venue,
            year=meta.year,
            steps_taken=steps,
        )
        return parsed

    # Direct XML response
    if not res.error and res.status_code == 200 and ("xml" in res.content_type or res.body.lstrip().startswith(b"<?xml")):
        info = PaperIngestionInfo(
            original_url=original_url,
            final_url=res.final_url,
            publisher=meta.publisher,
            source_type="fulltext_xml",
            doi=meta.doi,
            arxiv_id=meta.arxiv_id,
            pmcid=meta.pmcid,
            pmid=meta.pmid,
            steps_taken=list(steps) + ["Parsed full-text XML directly"],
        )
        parsed = parse_jats_xml(res.body, source=res.final_url, meta=meta, ingestion_info=info)
        if parsed:
            return parsed

    # Landing-page HTML response
    html_text = ""
    if res.status_code == 200 and res.body:
        html_text = res.body.decode("utf-8", errors="replace")
        meta = extract_metadata_from_html(html_text, res.final_url, meta)
        if meta.doi and not any(meta.doi in s for s in steps):
            steps.append(f"Extracted DOI from page metadata: {meta.doi}")
        if meta.title:
            steps.append(f"Extracted title metadata: {meta.title[:80]}")

        restriction_reason = _detect_restriction_reason(res.status_code, html_text)

        # Step 3a: Publisher-declared XML full text
        if meta.fulltext_xml_url and not restriction_reason:
            xml_cand = _OACandidate(url=meta.fulltext_xml_url, source="landing_page_xml", kind="xml")
            parsed = _try_parse_oa_candidate(xml_cand, meta, original_url, steps, limit)
            if parsed:
                return parsed

        # Step 3b: Full-text HTML directly on the landing page
        if not restriction_reason:
            info = PaperIngestionInfo(
                original_url=original_url,
                final_url=res.final_url,
                publisher=meta.publisher,
                source_type="fulltext_html",
                doi=meta.doi,
                arxiv_id=meta.arxiv_id,
                pmcid=meta.pmcid,
                pmid=meta.pmid,
                venue=meta.venue,
                year=meta.year,
                steps_taken=list(steps) + ["Extracted full-text HTML from landing page"],
            )
            parsed = parse_fulltext_html(html_text, source=res.final_url, meta=meta, ingestion_info=info)
            if parsed:
                return parsed

        # Step 3c: Publisher-declared full-text HTML URL (if different from current page)
        if meta.fulltext_html_url and meta.fulltext_html_url != res.final_url and not restriction_reason:
            html_cand = _OACandidate(url=meta.fulltext_html_url, source="landing_page_html", kind="html")
            parsed = _try_parse_oa_candidate(html_cand, meta, original_url, steps, limit)
            if parsed:
                return parsed
    elif res.status_code in (401, 403, 451):
        restriction_reason = f"HTTP {res.status_code} access denied"
    elif res.status_code >= 400:
        restriction_reason = f"HTTP {res.status_code}"
    elif res.error:
        steps.append(f"Initial fetch error: {res.error}")

    # Step 4: Look for an authorized open-access version (XML preferred -> PDF -> HTML)
    steps.append("Checking authorized open-access repositories")
    oa_candidates = find_open_access_candidates(meta)
    for cand in oa_candidates:
        parsed = _try_parse_oa_candidate(cand, meta, original_url, steps, limit)
        if parsed:
            return parsed

    # Step 5: Accessible PDF advertised by the landing page metadata
    if meta.pdf_url and not restriction_reason:
        pdf_cand = _OACandidate(url=meta.pdf_url, source="landing_page_pdf", kind="pdf")
        parsed = _try_parse_oa_candidate(pdf_cand, meta, original_url, steps, limit)
        if parsed:
            return parsed

    # Step 6: Paper is restricted or inaccessible — ask user to upload an authorized copy
    if restriction_reason or html_text or res.status_code in (401, 403, 451):
        raise RestrictedPaperError(
            _restricted_message(meta, restriction_reason or "no full-text HTML, XML, or PDF accessible"),
            publisher=meta.publisher,
            doi=meta.doi,
            url=res.final_url or original_url,
        )

    raise PDFValidationError(
        f"Could not retrieve paper from {original_url}"
        + (f" ({res.error or f'HTTP {res.status_code}'})" if (res.error or res.status_code) else "")
        + ". Please upload a PDF copy you are authorized to use."
    )

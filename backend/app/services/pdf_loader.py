"""Safe PDF download and PyMuPDF page-by-page text extraction.

Security guarantees:
- Only http:// and https:// schemes allowed.
- Blocks loopback, private, link-local, multicast, reserved, and unspecified IPs (SSRF protection).
- Re-validates every redirect target before following it.
- Converts arXiv /abs/<id> URLs to https://arxiv.org/pdf/<id>.pdf.
- Enforces max file size (default 20 MB) both on Content-Length and while streaming.
- Checks %PDF- magic bytes AND validates parsing with PyMuPDF.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import pymupdf as fitz  # PyMuPDF
import ssl
import httpx

from app.config import get_settings
from app.schemas import PaperPage, PaperSection, ParsedPaper


class PDFValidationError(ValueError):
    """Raised when a URL or uploaded file fails validation."""


_ARXIV_ABS_RE = re.compile(
    r"^https?://(?:www\.)?arxiv\.org/abs/([a-zA-Z0-9.\-/]+?)(?:\?.*|#.*)?$",
    re.IGNORECASE,
)
_ARXIV_PDF_NO_EXT_RE = re.compile(
    r"^https?://(?:www\.)?arxiv\.org/pdf/([a-zA-Z0-9.\-/]+?)(?:\.pdf)?(?:\?.*|#.*)?$",
    re.IGNORECASE,
)

MAX_REDIRECTS = 5
USER_AGENT = "GapScholar/1.0 (research-gap-analysis; +https://github.com/gapscholar)"


def normalize_pdf_url(raw_url: str) -> str:
    """Trim URL, validate scheme, and convert arXiv /abs/ links to /pdf/.pdf."""
    url = raw_url.strip()
    if not url:
        raise PDFValidationError("Please provide a PDF URL.")

    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise PDFValidationError("Only public http:// and https:// URLs are allowed.")
    if not parsed.hostname:
        raise PDFValidationError("URL is missing a hostname.")

    # Convert arXiv abstract URLs to direct PDF URLs (canonical arXiv URL has no .pdf suffix)
    m_abs = _ARXIV_ABS_RE.match(url)
    if m_abs:
        arxiv_id = m_abs.group(1).strip("/")
        return f"https://arxiv.org/pdf/{arxiv_id}"

    m_pdf = _ARXIV_PDF_NO_EXT_RE.match(url)
    if m_pdf:
        arxiv_id = m_pdf.group(1).strip("/")
        return f"https://arxiv.org/pdf/{arxiv_id}"

    return url


def _is_public_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def assert_public_url(url: str) -> None:
    """Resolve hostname and ensure every resolved IP is publicly routable."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise PDFValidationError("Only public http:// and https:// URLs are allowed.")

    hostname = parsed.hostname
    if not hostname:
        raise PDFValidationError("URL is missing a hostname.")

    lower_host = hostname.lower()
    if lower_host in ("localhost", "localhost.localdomain") or lower_host.endswith(".local"):
        raise PDFValidationError("Local/private URLs are not allowed.")

    # Literal IP check
    try:
        ipaddress.ip_address(hostname)
        if not _is_public_ip(hostname):
            raise PDFValidationError("Private or loopback IP addresses are not allowed.")
        return
    except ValueError:
        pass  # Not a literal IP; resolve via DNS below

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise PDFValidationError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    if not addr_info:
        raise PDFValidationError(f"Hostname '{hostname}' did not resolve to any IP address.")

    for entry in addr_info:
        ip_str = entry[4][0]
        if not _is_public_ip(ip_str):
            raise PDFValidationError(
                f"Blocked non-public IP address resolved for '{hostname}'."
            )


def fetch_pdf_bytes_from_url(
    raw_url: str,
    max_bytes: Optional[int] = None,
    timeout_seconds: float = 30.0,
) -> tuple[bytes, str]:
    """Download a PDF from a public http(s) URL with SSRF and size checks.

    Returns (pdf_bytes, normalized_final_url).
    """
    settings = get_settings()
    limit = max_bytes if max_bytes is not None else settings.max_pdf_bytes

    current_url = normalize_pdf_url(raw_url)
    headers = {"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*;q=0.8"}

    with httpx.Client(verify=ssl.create_default_context(), follow_redirects=False, timeout=timeout_seconds) as client:
        for _ in range(MAX_REDIRECTS + 1):
            assert_public_url(current_url)

            with client.stream("GET", current_url, headers=headers) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        raise PDFValidationError("Redirect response missing Location header.")
                    current_url = urljoin(current_url, location)
                    continue

                if resp.status_code >= 400:
                    raise PDFValidationError(
                        f"Failed to download PDF (HTTP {resp.status_code}) from {current_url}."
                    )

                content_length = resp.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > limit:
                            raise PDFValidationError(
                                f"PDF exceeds the {limit // (1024 * 1024)} MB size limit."
                            )
                    except ValueError:
                        pass

                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > limit:
                        raise PDFValidationError(
                            f"PDF exceeds the {limit // (1024 * 1024)} MB size limit."
                        )
                    chunks.append(chunk)

                pdf_bytes = b"".join(chunks)
                verify_pdf_bytes(pdf_bytes, limit)
                return pdf_bytes, current_url

    raise PDFValidationError("Too many redirects while fetching the PDF.")


def verify_pdf_bytes(pdf_bytes: bytes, max_bytes: Optional[int] = None) -> None:
    """Validate non-empty size limit and %PDF- magic header."""
    settings = get_settings()
    limit = max_bytes if max_bytes is not None else settings.max_pdf_bytes

    if not pdf_bytes:
        raise PDFValidationError("The provided file is empty.")
    if len(pdf_bytes) > limit:
        raise PDFValidationError(
            f"PDF exceeds the {limit // (1024 * 1024)} MB size limit."
        )
    # Per PDF spec, header appears within the first 1024 bytes (usually byte 0).
    if b"%PDF-" not in pdf_bytes[:1024]:
        raise PDFValidationError("The file does not appear to be a valid PDF (missing %PDF- header).")


_SECTION_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVX]+)\s*\.?\s+)?"
    r"(Abstract|Introduction|Background|Related Work|Preliminaries|Methodology|Method|Methods|"
    r"System|Approach|Architecture|Framework|Experiments|Experimental Setup|Evaluation|"
    r"Results|Ablation(?:\s+Study|\s+Studies)?|Analysis|Discussion|Limitations|"
    r"Future Work|Conclusion|Conclusions|Conclusion and Future Work|Broader Impact|"
    r"Ethics Statement|Reproducibility Statement|References|Appendix)\s*$",
    re.IGNORECASE,
)


def detect_sections(pages: list[PaperPage]) -> list[PaperSection]:
    """Detect common academic section headings across extracted pages."""
    sections: list[PaperSection] = []
    current_title = "Header / Preamble"
    current_start = pages[0].page if pages else 1
    current_end = current_start
    buf: list[str] = []

    def _flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            sections.append(
                PaperSection(
                    title=current_title,
                    start_page=current_start,
                    end_page=current_end,
                    text=text,
                )
            )

    for p in pages:
        for line in p.text.split("\n"):
            stripped = line.strip()
            if len(stripped) <= 60 and _SECTION_HEADING_RE.match(stripped):
                _flush()
                current_title = stripped
                current_start = p.page
                current_end = p.page
                buf = [f"[Page {p.page}] {stripped}"]
            else:
                if not buf:
                    current_start = p.page
                current_end = p.page
                buf.append(line)
    _flush()
    return sections


_BOILERPLATE_TITLE_RE = re.compile(
    r"(?:provided proper attribution|grants permission|copyright|all rights reserved|"
    r"preprint|proceedings of|camera[- ]ready|published as a conference|arxiv:\d|"
    r"permission to reproduce|creative commons|license|doi:|http://|https://)",
    re.IGNORECASE,
)


def _extract_title_from_first_page(doc, pages: list[PaperPage], meta_title: str, source: str) -> str:
    """Extract the real paper title using page-1 font size (fallback to clean metadata/lines)."""
    cleaned_meta = (meta_title or "").strip()
    if cleaned_meta and not _BOILERPLATE_TITLE_RE.search(cleaned_meta) and len(cleaned_meta) >= 6:
        return cleaned_meta[:200]

    # Prefer the largest-font text block on page 1 (handles permission headers cleanly)
    try:
        page_dict = doc.load_page(0).get_text("dict")
        candidates: list[tuple[float, float, str]] = []
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            spans = [
                sp
                for ln in block.get("lines", [])
                for sp in ln.get("spans", [])
                if (sp.get("text") or "").strip()
            ]
            if not spans:
                continue
            max_size = max(float(sp.get("size", 0.0)) for sp in spans)
            text = re.sub(r"\s+", " ", " ".join(sp.get("text", "").strip() for sp in spans)).strip()
            if len(text) < 6 or len(text) > 220:
                continue
            if _BOILERPLATE_TITLE_RE.search(text):
                continue
            y0 = float((block.get("bbox") or [0, 0, 0, 0])[1])
            candidates.append((max_size, -y0, text))
        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][2][:200]
    except Exception:
        pass

    if pages:
        for line in pages[0].text.split("\n"):
            candidate = line.strip()
            if len(candidate) >= 6 and not _BOILERPLATE_TITLE_RE.search(candidate):
                return candidate[:200]
    return Path(source).stem or "Untitled Paper"


def parse_pdf_bytes(pdf_bytes: bytes, source: str = "uploaded.pdf") -> ParsedPaper:
    """Verify and parse PDF bytes into page-indexed text using PyMuPDF."""
    settings = get_settings()
    verify_pdf_bytes(pdf_bytes, settings.max_pdf_bytes)

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFValidationError(f"Could not parse PDF with PyMuPDF: {exc}") from exc

    try:
        if doc.page_count == 0:
            raise PDFValidationError("PDF contains zero pages.")
        if doc.is_encrypted:
            raise PDFValidationError("Encrypted/password-protected PDFs are not supported.")

        max_pages = min(doc.page_count, settings.max_paper_pages)
        pages: list[PaperPage] = []
        for idx in range(max_pages):
            raw_text = doc.load_page(idx).get_text("text") or ""
            # Light cleanup: normalize CRLF and trim trailing spaces per line
            cleaned = "\n".join(line.rstrip() for line in raw_text.replace("\r\n", "\n").split("\n")).strip()
            pages.append(PaperPage(page=idx + 1, text=cleaned))

        meta = doc.metadata or {}
        title = _extract_title_from_first_page(doc, pages, meta.get("title") or "", source)

        authors_raw = (meta.get("author") or "").strip()
        authors = [a.strip() for a in re.split(r"[,;]", authors_raw) if a.strip()] if authors_raw else []

        total_chars = sum(len(p.text) for p in pages)
        if total_chars < 50:
            raise PDFValidationError(
                "PDF appears to contain no extractable text (it may be a scanned image PDF)."
            )

        sections = detect_sections(pages)
        preview = "\n\n".join(f"[Page {p.page}]\n{p.text}" for p in pages[:2])[:2000]
        return ParsedPaper(
            title=title,
            authors=authors,
            num_pages=doc.page_count,
            source=source,
            pages=pages,
            sections=sections,
            full_text_preview=preview,
        )
    finally:
        doc.close()


_HIGH_SIGNAL_KEYWORDS = (
    "limitation",
    "future work",
    "conclusion",
    "discussion",
    "ablation",
    "table ",
    "error analysis",
    "case study",
    "human eval",
    "correlation",
    "spearman",
    "pearson",
    "significance",
    "confidence interval",
    "broader impact",
    "weakness",
    "ethical",
    "experiment",
    "dataset",
    "evaluation",
    "rebuttal",
    "runtime",
    "latency",
    "cost",
    "open-source",
    "closed-source",
    "precision",
    "recall",
    "specificity",
)


def _page_signal_score(text: str) -> int:
    low = text.lower()
    score = sum(2 for kw in _HIGH_SIGNAL_KEYWORDS if kw in low)
    # Extra weight for pages containing actual numeric tables/ablations/limitations
    if re.search(r"\btable\s+\d+", low):
        score += 4
    if "ablation" in low:
        score += 4
    if "limitation" in low:
        score += 3
    # Slightly down-weight pages that are mostly bibliography/references
    if re.search(r"\breferences\b", low[:400]):
        score -= 6
    return score


def format_paper_with_pages(paper: ParsedPaper, max_chars: int = 14000) -> str:
    """Format paper text with explicit [Page N] markers within `max_chars`.

    When a paper exceeds `max_chars`, select the most informative pages instead
    of blindly cutting off after page 4:
    1. Always include page 1 and page 2 (title, abstract, intro, method start).
    2. Prefer pages mentioning limitations, conclusions, future work, ablations, etc.
    3. Emit selected pages in ascending page order with exact `[Page N]` headers
       so deterministic quote verification remains accurate.
    """
    if not paper.pages:
        return ""

    blocks = [f"[Page {p.page}]\n{p.text}\n" for p in paper.pages]
    if sum(len(b) for b in blocks) <= max_chars:
        return "\n".join(blocks)

    n = len(paper.pages)
    # Rank candidate pages: first two pages first, then scored pages (excluding pure references)
    priority: list[int] = [0]
    if n > 1:
        priority.append(1)

    middle_and_late = list(range(2, n))
    middle_and_late.sort(
        key=lambda i: (_page_signal_score(paper.pages[i].text), i),
        reverse=True,
    )
    priority.extend(middle_and_late)

    selected: list[int] = []
    used = 0
    for idx in priority:
        block_len = len(blocks[idx])
        if used + block_len <= max_chars:
            selected.append(idx)
            used += block_len
        elif not selected:
            # Always include at least a truncated page 1
            return blocks[idx][:max_chars] + "\n...[truncated for token limit]..."
        elif max_chars - used > 800 and idx == 0:
            selected.append(idx)
            used = max_chars

    selected.sort()
    parts: list[str] = []
    prev = -1
    for idx in selected:
        if prev != -1 and idx > prev + 1:
            skipped_start = paper.pages[prev + 1].page
            skipped_end = paper.pages[idx - 1].page
            parts.append(f"...[Pages {skipped_start}-{skipped_end} omitted to fit token limit]...\n")
        parts.append(blocks[idx])
        prev = idx
    if prev < n - 1:
        parts.append(f"...[Pages {paper.pages[prev + 1].page}-{paper.pages[-1].page} omitted to fit token limit]...")

    return "\n".join(parts)

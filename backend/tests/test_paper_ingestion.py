"""Unit tests for universal research paper URL ingestion (all offline / mocked)."""

from __future__ import annotations

from unittest.mock import patch

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import paper_ingestion as pi
from app.services.pdf_loader import PDFValidationError


def _make_sample_pdf_bytes(text: str = "Sample PDF body text for testing ingestion pipeline.") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text + "\n" + ("Additional experimental methodology details. " * 10))
    data = doc.tobytes()
    doc.close()
    return data


def _make_fulltext_html(title: str = "Test Paper", body_repeat: int = 20) -> str:
    para = (
        "This methodology evaluates our proposed benchmark architecture across multiple "
        "domains and datasets using standard evaluation metrics and ablations. "
    ) * body_repeat
    return f"""
    <html>
      <head>
        <meta name="citation_title" content="{title}" />
        <meta name="citation_doi" content="10.1038/s41586-025-12345-6" />
        <meta name="citation_author" content="Jane Doe" />
        <meta name="citation_author" content="John Smith" />
        <meta name="citation_publication_date" content="2025/04/12" />
        <meta name="citation_journal_title" content="Nature" />
      </head>
      <body>
        <article>
          <h1>Abstract</h1>
          <p>{para}</p>
          <h2>Introduction</h2>
          <p>{para}</p>
          <h2>Method</h2>
          <p>{para}</p>
          <h2>Experiments and Results</h2>
          <p>{para}</p>
          <h2>Limitations and Conclusion</h2>
          <p>{para}</p>
        </article>
      </body>
    </html>
    """


def _make_jats_xml() -> bytes:
    para = (
        "We present a controlled empirical study measuring generalization across unseen "
        "datasets and baseline models with detailed ablation results and error analysis. "
    ) * 15
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <article>
      <front>
        <article-meta>
          <title-group><article-title>JATS Full-Text Test Study</article-title></title-group>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>Lovelace</surname><given-names>Ada</given-names></name>
            </contrib>
          </contrib-group>
          <abstract><p>{para}</p></abstract>
        </article-meta>
      </front>
      <body>
        <sec><title>Introduction</title><p>{para}</p></sec>
        <sec><title>Methods</title><p>{para}</p></sec>
        <sec><title>Results</title><p>{para}</p></sec>
      </body>
    </article>
    """
    return xml.encode("utf-8")


# ---------------------------------------------------------------------------
# Step 1: Publisher identification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://arxiv.org/abs/2602.11607", "arXiv"),
        ("https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567/", "PubMed Central"),
        ("https://pubmed.ncbi.nlm.nih.gov/38912345/", "PubMed"),
        ("https://europepmc.org/article/PMC1234567", "Europe PMC"),
        ("https://www.biorxiv.org/content/10.1101/2025.01.01.123456v1", "bioRxiv"),
        ("https://aclanthology.org/2025.acl-long.10/", "ACL Anthology"),
        ("https://openreview.net/forum?id=abc123", "OpenReview"),
        ("https://www.nature.com/articles/s41586-025-12345-6", "Nature"),
        ("https://ieeexplore.ieee.org/document/10123456", "IEEE Xplore"),
        ("https://dl.acm.org/doi/10.1145/1234567.1234568", "ACM Digital Library"),
        ("https://www.sciencedirect.com/science/article/pii/S0001", "Elsevier / ScienceDirect"),
        ("https://link.springer.com/article/10.1007/s00134-025-0001", "Springer"),
        ("https://onlinelibrary.wiley.com/doi/10.1002/abc.1234", "Wiley"),
        ("https://doi.org/10.1145/1234567.1234568", "DOI Resolver"),
        ("https://example.org/files/paper.pdf", "Direct PDF"),
    ],
)
def test_identify_publisher(url: str, expected: str) -> None:
    assert pi.identify_publisher(url) == expected


# ---------------------------------------------------------------------------
# Step 2: DOI & metadata extraction
# ---------------------------------------------------------------------------

def test_extract_ids_and_doi_from_url() -> None:
    meta = pi.extract_ids_from_url("https://dl.acm.org/doi/10.1145/3613904.3642000/pdf")
    assert meta.publisher == "ACM Digital Library"
    assert meta.doi == "10.1145/3613904.3642000"

    meta_pmc = pi.extract_ids_from_url("https://pmc.ncbi.nlm.nih.gov/articles/PMC9876543/")
    assert meta_pmc.pmcid == "PMC9876543"

    meta_doi = pi.extract_ids_from_url("https://doi.org/10.1038/s41586-025-12345-6")
    assert meta_doi.publisher == "DOI Resolver"
    assert meta_doi.doi == "10.1038/s41586-025-12345-6"


def test_extract_metadata_from_html_meta_and_jsonld() -> None:
    html = """
    <html><head>
      <meta name="citation_title" content="Graph Gap Discovery" />
      <meta name="citation_author" content="Alice" />
      <meta name="citation_author" content="Bob" />
      <meta name="citation_pdf_url" content="/articles/paper.pdf" />
      <meta name="citation_xml_url" content="/articles/paper.xml" />
      <script type="application/ld+json">
        {"@type": "ScholarlyArticle", "identifier": "https://doi.org/10.1000/xyz123"}
      </script>
    </head></html>
    """
    meta = pi.extract_metadata_from_html(html, "https://www.nature.com/articles/paper")
    assert meta.doi == "10.1000/xyz123"
    assert meta.title == "Graph Gap Discovery"
    assert meta.authors == ["Alice", "Bob"]
    assert meta.pdf_url == "https://www.nature.com/articles/paper.pdf"
    assert meta.fulltext_xml_url == "https://www.nature.com/articles/paper.xml"


# ---------------------------------------------------------------------------
# Step 3: Full-text XML & HTML parsing
# ---------------------------------------------------------------------------

def test_parse_jats_xml_returns_parsed_paper() -> None:
    meta = pi.ExtractedMetadata(publisher="Europe PMC", pmcid="PMC123456")
    parsed = pi.parse_jats_xml(_make_jats_xml(), source="https://europepmc.org/xml", meta=meta)
    assert parsed is not None
    assert parsed.title == "JATS Full-Text Test Study"
    assert "Ada Lovelace" in parsed.authors
    assert parsed.num_pages >= 1
    assert any("Methods" in s.title for s in parsed.sections)


def test_parse_fulltext_html_and_reject_paywall() -> None:
    meta = pi.ExtractedMetadata(publisher="Nature")
    parsed = pi.parse_fulltext_html(_make_fulltext_html("Open Nature Study"), source="https://nature.com/x", meta=meta)
    assert parsed is not None
    assert parsed.num_pages >= 1
    assert len(parsed.sections) >= 3

    paywall_html = "<html><body><h1>Article</h1><p>Purchase this article or sign in to access via institutional access.</p></body></html>"
    assert pi.parse_fulltext_html(paywall_html, source="https://example.com/paywall", meta=meta) is None


# ---------------------------------------------------------------------------
# Step 4, 5, 6: Orchestration flow
# ---------------------------------------------------------------------------

def test_ingest_prefers_fulltext_html_when_available() -> None:
    html = _make_fulltext_html("Open Access HTML Paper").encode("utf-8")
    fake_res = pi._FetchResult(200, "https://www.nature.com/articles/open1", "text/html; charset=utf-8", html)
    with patch.object(pi, "assert_public_url"), patch.object(pi, "_safe_fetch", return_value=fake_res):
        paper = pi.ingest_paper_from_url("https://www.nature.com/articles/open1")
    assert paper.ingestion is not None
    assert paper.ingestion.publisher == "Nature"
    assert paper.ingestion.doi == "10.1038/s41586-025-12345-6"
    assert paper.ingestion.source_type == "fulltext_html"


def test_ingest_falls_back_to_authorized_oa_pdf() -> None:
    paywall_html = (
        '<html><head><meta name="citation_doi" content="10.1109/TEST.2025.1" /></head>'
        '<body><p>Sign in to access. Purchase this article.</p></body></html>'
    ).encode("utf-8")
    pdf_bytes = _make_sample_pdf_bytes("Authorized Open Access Preprint")

    def fake_fetch(url: str, **kwargs):
        if "ieeexplore.ieee.org" in url:
            return pi._FetchResult(200, url, "text/html", paywall_html)
        return pi._FetchResult(200, url, "application/pdf", pdf_bytes)

    oa_cands = [pi._OACandidate(url="https://arxiv.org/pdf/2501.00001", source="openalex", kind="pdf")]
    with (
        patch.object(pi, "assert_public_url"),
        patch.object(pi, "_safe_fetch", side_effect=fake_fetch),
        patch.object(pi, "find_open_access_candidates", return_value=oa_cands),
    ):
        paper = pi.ingest_paper_from_url("https://ieeexplore.ieee.org/document/10123456")

    assert paper.ingestion is not None
    assert paper.ingestion.publisher == "IEEE Xplore"
    assert paper.ingestion.doi == "10.1109/test.2025.1"
    assert paper.ingestion.source_type == "open_access_pdf"
    assert paper.ingestion.oa_source == "openalex"


def test_ingest_uses_accessible_meta_pdf_when_no_fulltext_html() -> None:
    landing_html = (
        '<html><head>'
        '<meta name="citation_title" content="PDF Only Paper" />'
        '<meta name="citation_pdf_url" content="https://aclanthology.org/2025.acl-long.1.pdf" />'
        '</head><body><p>Short abstract only.</p></body></html>'
    ).encode("utf-8")
    pdf_bytes = _make_sample_pdf_bytes("ACL Anthology Full PDF Paper Content")

    def fake_fetch(url: str, **kwargs):
        if url.endswith(".pdf"):
            return pi._FetchResult(200, url, "application/pdf", pdf_bytes)
        return pi._FetchResult(200, url, "text/html", landing_html)

    with (
        patch.object(pi, "assert_public_url"),
        patch.object(pi, "_safe_fetch", side_effect=fake_fetch),
        patch.object(pi, "find_open_access_candidates", return_value=[]),
    ):
        paper = pi.ingest_paper_from_url("https://aclanthology.org/2025.acl-long.1/")

    assert paper.ingestion is not None
    assert paper.ingestion.source_type == "open_access_pdf"
    assert paper.ingestion.oa_source == "landing_page_pdf"


def test_ingest_raises_restricted_error_on_paywall_without_oa() -> None:
    paywall_html = (
        '<html><head><meta name="citation_doi" content="10.1016/j.artint.2025.104000" /></head>'
        '<body><p>Purchase this article or access through your institution.</p></body></html>'
    ).encode("utf-8")
    fake_res = pi._FetchResult(200, "https://www.sciencedirect.com/science/article/pii/S1", "text/html", paywall_html)

    with (
        patch.object(pi, "assert_public_url"),
        patch.object(pi, "_safe_fetch", return_value=fake_res),
        patch.object(pi, "find_open_access_candidates", return_value=[]),
        pytest.raises(pi.RestrictedPaperError) as exc_info,
    ):
        pi.ingest_paper_from_url("https://www.sciencedirect.com/science/article/pii/S1")

    msg = str(exc_info.value)
    assert "Elsevier / ScienceDirect" in msg
    assert "10.1016/j.artint.2025.104000" in msg
    assert "upload a PDF copy you are authorized to use" in msg


def test_ingest_raises_restricted_error_on_bot_gate_without_bypassing() -> None:
    gate_html = b"<html><body><p>Please verify you are human (cf-turnstile).</p></body></html>"
    fake_res = pi._FetchResult(403, "https://dl.acm.org/doi/10.1145/123.456", "text/html", gate_html)

    with (
        patch.object(pi, "assert_public_url"),
        patch.object(pi, "_safe_fetch", return_value=fake_res),
        patch.object(pi, "find_open_access_candidates", return_value=[]),
        pytest.raises(pi.RestrictedPaperError) as exc_info,
    ):
        pi.ingest_paper_from_url("https://dl.acm.org/doi/10.1145/123.456")

    assert "authorized to use" in str(exc_info.value)


def test_ingest_blocks_private_url_ssrf() -> None:
    with pytest.raises(PDFValidationError):
        pi.ingest_paper_from_url("http://127.0.0.1/secret.pdf")


def test_api_returns_403_for_restricted_paper() -> None:
    client = TestClient(app)
    with patch(
        "app.main.ingest_paper_from_url",
        side_effect=pi.RestrictedPaperError(
            "This paper from IEEE Xplore appears to be restricted. Please upload a PDF copy you are authorized to use.",
            publisher="IEEE Xplore",
        ),
    ):
        resp = client.post("/api/analyze", data={"url": "https://ieeexplore.ieee.org/document/999999"})
    assert resp.status_code == 403
    assert "authorized to use" in resp.json()["detail"]

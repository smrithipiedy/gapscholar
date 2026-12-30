"""Tests for global 1 req/s rate limiting, optional API keys, 429 backoff, caching, and OpenAlex fallback."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services import citation_apis
from app.services.citation_apis import (
    _GlobalRateLimiter,
    search_academic_papers,
    search_openalex,
)


def test_scholar_key_is_server_side_only():
    from app.config import Settings
    settings = Settings(_env_file=None, semantic_scholar_api_key="unused", openalex_api_key="unused")
    with patch.object(citation_apis, "get_settings", return_value=settings):
        assert citation_apis._scholar_headers() == {"x-api-key": "unused"}
    assert "unused" not in settings.model_dump_json()
    assert "openalex_api_key" not in settings.model_dump()


def test_global_rate_limiter_enforces_1_rps_across_threads():
    limiter = _GlobalRateLimiter()
    sleeps: list[float] = []
    clock = [100.0]

    def fake_monotonic():
        return clock[0]

    def fake_sleep(dt: float):
        sleeps.append(dt)
        clock[0] += dt

    def worker():
        limiter.wait(max_rps=1.0)
        clock[0] += 0.1  # simulate 100ms call completion

    with (
        patch.object(citation_apis.time, "monotonic", side_effect=fake_monotonic),
        patch.object(citation_apis.time, "sleep", side_effect=fake_sleep),
    ):
        threads = [threading.Thread(target=worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    # First call doesn't sleep; calls 2 and 3 must wait ~0.9s each to stay <= 1 req/s
    assert len(sleeps) == 2
    assert all(s >= 0.89 for s in sleeps)


def test_429_retries_with_backoff_and_respects_rate_limiter():
    resp_429 = MagicMock(spec=httpx.Response)
    resp_429.status_code = 429
    resp_429.headers = {"retry-after": "2"}

    resp_200 = MagicMock(spec=httpx.Response)
    resp_200.status_code = 200
    resp_200.headers = {}
    resp_200.raise_for_status.return_value = None

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.get.side_effect = [resp_429, resp_200]

    with (
        patch.object(citation_apis.httpx, "Client", return_value=mock_client),
        patch.object(citation_apis._GLOBAL_RATE_LIMITER, "wait") as mock_wait,
        patch.object(citation_apis.time, "sleep") as mock_sleep,
    ):
        out = citation_apis._request_with_backoff("https://api.semanticscholar.org/graph/v1/paper/search")

    assert out is resp_200
    assert mock_wait.call_count == 2  # both initial call and retry throttled
    mock_sleep.assert_called_once_with(2.0)  # honored Retry-After header


def test_openalex_ignores_legacy_credentials():
    fake_resp = MagicMock()
    fake_resp.json.return_value = {
        "results": [
            {
                "id": "https://openalex.org/W999",
                "display_name": "Fallback Paper",
                "authorships": [],
                "publication_year": 2026,
                "primary_location": {},
            }
        ]
    }

    fake_settings = MagicMock(openalex_api_key="oa-secret-123", openalex_email="")
    with (
        patch.object(citation_apis, "_read_cache", return_value=None),
        patch.object(citation_apis, "_write_cache"),
        patch.object(citation_apis, "get_settings", return_value=fake_settings),
        patch.object(citation_apis, "_request_with_backoff", return_value=fake_resp) as mock_req,
    ):
        papers = search_openalex("test query", limit=3)

    assert len(papers) == 1
    assert "api_key" not in mock_req.call_args.kwargs["params"]


def test_search_falls_back_to_openalex_when_s2_fails():
    oa_paper = citation_apis.ExternalPaper(
        paper_id="oa:W1",
        title="OpenAlex Result",
        source_api="openalex",
    )
    with (
        patch.object(citation_apis, "search_semantic_scholar", side_effect=RuntimeError("429 Too Many Requests")),
        patch.object(citation_apis, "search_openalex", return_value=[oa_paper]) as mock_oa,
    ):
        papers, sources, warns = search_academic_papers("sparse attention", include_arxiv=False)

    mock_oa.assert_called_once()
    assert sources == ["openalex"]
    assert len(papers) == 1
    assert any("falling back to OpenAlex" in w for w in warns)


def test_long_retry_after_pauses_scholar_without_blocking_fallback():
    client = MagicMock()
    client.__enter__.return_value = client
    client.get.return_value = httpx.Response(429, headers={"Retry-After": "180"})
    with (
        patch.object(citation_apis, "_S2_COOLDOWN_UNTIL", 0),
        patch.object(citation_apis.time, "monotonic", return_value=10),
        patch.object(citation_apis.httpx, "Client", return_value=client),
        patch.object(citation_apis._GLOBAL_RATE_LIMITER, "wait"),
        patch.object(citation_apis, "_read_cache", return_value=None),
        patch.object(citation_apis, "search_openalex", return_value=[]) as fallback,
    ):
        for query in ("first", "second"):
            _, _, warnings = search_academic_papers(query, include_arxiv=False)
            assert any("429" in w for w in warnings)
        assert citation_apis._S2_COOLDOWN_UNTIL == 190
        client.get.assert_called_once()
        assert fallback.call_count == 2


def test_arxiv_query_requires_each_search_term():
    response = MagicMock(text='<feed xmlns="http://www.w3.org/2005/Atom"/>')
    with (patch.object(citation_apis, "_read_cache", return_value=None),
          patch.object(citation_apis, "_write_cache"),
          patch.object(citation_apis, "_request_with_backoff", return_value=response) as request):
        citation_apis.search_arxiv("multi-agent orchestration validation")
    assert request.call_args.kwargs["params"]["search_query"] == '(all:"multi agent" OR all:"multi-agent") AND all:"orchestration" AND all:"validation"'

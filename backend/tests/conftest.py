"""Pytest configuration blocking accidental real external network calls during unit tests."""

from __future__ import annotations

import socket

import httpx
import pytest


@pytest.fixture(autouse=True)
def _block_network_calls(monkeypatch):
    """Block outbound HTTP/external network calls while permitting Windows asyncio loopback self-pipes."""
    orig_connect = socket.socket.connect

    def _safe_connect(self, address):
        host = address[0] if isinstance(address, tuple) and address else ""
        if host in ("127.0.0.1", "::1", "localhost"):
            return orig_connect(self, address)
        raise RuntimeError(
            f"External network call blocked in unit tests ({address})! Mock LLM/HTTP clients explicitly."
        )

    def _blocked_http(*args, **kwargs):
        raise RuntimeError(
            "Real HTTP call blocked in unit tests! Mock httpx / search_academic_papers explicitly."
        )

    monkeypatch.setattr(socket.socket, "connect", _safe_connect)
    monkeypatch.setattr(httpx.Client, "send", _blocked_http)
    monkeypatch.setattr(httpx.AsyncClient, "send", _blocked_http)

"""FLIGHTY_TRUST_ENV_PROXY: environment proxies are ignored unless explicitly opted in."""

from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import respx
from mcp.server.mcpserver.exceptions import ToolError

# Bound at import, before conftest's fixture replaces it with a function that refuses to connect.
from websockets.asyncio.client import connect as real_connect

from flighty_mcp.client import FlightyClient
from flighty_mcp.config import Settings
from flighty_mcp.errors import FlightyError
from flighty_mcp.server import create_server

from .conftest import TOKEN, mock_sync

API_CONNECT = "CONNECT api.flightyapp.com:443 HTTP/1.1"
WEBSOCKET_CONNECT = "CONNECT websockets.flightyapp.com:443 HTTP/1.1"
PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "WSS_PROXY", "SOCKS_PROXY", "NO_PROXY")

OFF = pytest.mark.parametrize("value", [None, "false", "0"])
ON = pytest.mark.parametrize("value", ["true", "1"])


def configure(monkeypatch: pytest.MonkeyPatch, value: str | None) -> Settings:
    if value is not None:
        monkeypatch.setenv("FLIGHTY_TRUST_ENV_PROXY", value)
    return Settings.from_env()


@pytest.fixture(autouse=True)
def no_inherited_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


@OFF
def test_env_proxy_is_off_by_default(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    assert configure(monkeypatch, value).trust_env_proxy is False
    assert Settings().trust_env_proxy is False


@ON
def test_env_proxy_can_be_enabled(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    assert configure(monkeypatch, value).trust_env_proxy is True


@pytest.mark.parametrize("value", ["maybe", "", "yes"])
def test_invalid_env_proxy_value_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    with pytest.raises(FlightyError, match="FLIGHTY_TRUST_ENV_PROXY"):
        configure(monkeypatch, value)


@pytest.mark.parametrize("value,expected", [(None, False), ("false", False), ("true", True)])
async def test_http_client_receives_trust_env(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool
) -> None:
    seen: list[Any] = []

    class RecordingClient(httpx.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            seen.append(kwargs["trust_env"])
            super().__init__(**kwargs)

    monkeypatch.setattr("flighty_mcp.client.httpx.AsyncClient", RecordingClient)
    mock_sync()
    await FlightyClient(configure(monkeypatch, value)).snapshot(TOKEN)
    assert seen == [expected]


@pytest.mark.parametrize("value,expected", [(None, None), ("false", None), ("true", True)])
async def test_websocket_receives_proxy(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool | None
) -> None:
    seen: list[Any] = []

    def refuse(*args: Any, **kwargs: Any) -> None:
        seen.append(kwargs["proxy"])
        raise OSError("synthetic refusal")

    monkeypatch.setattr("websockets.asyncio.client.connect", refuse)
    server = create_server(FlightyClient(configure(monkeypatch, value)))
    with pytest.raises(ToolError, match="websocket request failed"):
        await server.call_tool("wait_for_sync", {"timeout_seconds": 1})
    assert seen == [expected]


# Real sockets from here: a loopback proxy, with every other host refused at name resolution.


@pytest.fixture
def direct_lookups(
    isolated_environment: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    """Let real HTTP and websocket clients run, recording and refusing non-loopback lookups."""
    lookups: list[str] = []
    resolve = socket.getaddrinfo

    def loopback_only(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        if name == "127.0.0.1":
            return resolve(host, *args, **kwargs)
        lookups.append(name)
        raise socket.gaierror(socket.EAI_NONAME, "synthetic: no direct DNS")

    monkeypatch.setattr(socket, "getaddrinfo", loopback_only)
    monkeypatch.setattr("websockets.asyncio.client.connect", real_connect)
    isolated_environment.stop()
    try:
        yield lookups
    finally:
        isolated_environment.start()


@asynccontextmanager
async def loopback_proxy(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[list[str]]:
    """Run an HTTP proxy that records each request head and refuses to tunnel."""
    heads: list[str] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        heads.append((await reader.readuntil(b"\r\n\r\n")).decode())
        writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        await writer.drain()
        writer.close()

    async with await asyncio.start_server(handle, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("NO_PROXY", "")
        yield heads


@ON
async def test_opted_in_api_request_connects_through_proxy(
    monkeypatch: pytest.MonkeyPatch, direct_lookups: list[str], value: str
) -> None:
    async with loopback_proxy(monkeypatch) as heads:
        with pytest.raises(FlightyError, match="network/TLS request failed"):
            await FlightyClient(configure(monkeypatch, value)).snapshot(TOKEN)
    assert [head.splitlines()[0] for head in heads] == [API_CONNECT]
    assert TOKEN not in heads[0]
    assert direct_lookups == []


@OFF
async def test_default_api_request_never_contacts_proxy(
    monkeypatch: pytest.MonkeyPatch, direct_lookups: list[str], value: str | None
) -> None:
    async with loopback_proxy(monkeypatch) as heads:
        with pytest.raises(FlightyError, match="network/TLS request failed"):
            await FlightyClient(configure(monkeypatch, value)).snapshot(TOKEN)
    assert heads == []
    assert set(direct_lookups) == {"api.flightyapp.com"}


@ON
async def test_opted_in_websocket_connects_through_proxy(
    monkeypatch: pytest.MonkeyPatch, direct_lookups: list[str], value: str
) -> None:
    async with loopback_proxy(monkeypatch) as heads:
        server = create_server(FlightyClient(configure(monkeypatch, value)))
        with pytest.raises(ToolError, match="websocket request failed"):
            await server.call_tool("wait_for_sync", {"timeout_seconds": 5})
    assert [head.splitlines()[0] for head in heads] == [WEBSOCKET_CONNECT]
    assert TOKEN not in heads[0]
    assert direct_lookups == []


@OFF
async def test_default_websocket_never_contacts_proxy(
    monkeypatch: pytest.MonkeyPatch, direct_lookups: list[str], value: str | None
) -> None:
    async with loopback_proxy(monkeypatch) as heads:
        server = create_server(FlightyClient(configure(monkeypatch, value)))
        with pytest.raises(ToolError, match="websocket request failed"):
            await server.call_tool("wait_for_sync", {"timeout_seconds": 5})
    assert heads == []
    assert set(direct_lookups) == {"websockets.flightyapp.com"}

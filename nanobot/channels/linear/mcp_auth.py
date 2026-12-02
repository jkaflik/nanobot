from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TypedDict

import httpx
from pydantic import ValidationError

from nanobot.channels.linear.client import LinearApiError, LinearClient
from nanobot.channels.linear.config import LinearConfig
from nanobot.channels.linear.oauth import LINEAR_SCOPES
from nanobot.channels.linear.state import LinearStateStore
from nanobot.config.loader import load_config, resolve_env_refs
from nanobot.config.paths import get_config_path
from nanobot.config.schema import LINEAR_MCP_URL, Config


class LinearMCPWorkspace(TypedDict):
    organization_id: str
    organization_name: str


def _channel_installations(config: Config) -> tuple[LinearConfig, LinearStateStore] | None:
    raw: object = (config.channels.model_extra or {}).get("linear")
    if not isinstance(raw, dict):
        return None
    try:
        channel = LinearConfig.model_validate(raw)
    except ValidationError:
        return None
    channel.client_id = resolve_env_refs(channel.client_id)
    channel.client_secret = resolve_env_refs(channel.client_secret)
    if not channel.client_id.strip() or not channel.client_secret.strip():
        return None
    data_dir = config.runtime_data_dir or get_config_path().parent
    path = data_dir / "linear" / "state.sqlite3"
    if not path.is_file():
        return None
    return channel, LinearStateStore(path)


def linear_mcp_workspaces(config: Config) -> list[LinearMCPWorkspace]:
    """List workspace names and IDs only; credentials stay in the channel store."""
    source = _channel_installations(config)
    if source is None:
        return []
    channel, state = source
    return [
        {"organization_id": installation.organization_id, "organization_name": installation.organization_name}
        for installation in state.list_installations(channel.client_id)
        if set(LINEAR_SCOPES).issubset(installation.scope)
    ]


async def create_linear_mcp_auth(
    workspace_id: str, stack: AsyncExitStack, *, config_path: Path | None = None,
) -> httpx.Auth:
    source = _channel_installations(load_config(config_path))
    if source is None:
        raise LinearApiError("Connect the workspace in the Linear channel to use Linear MCP")
    channel, state = source
    client = LinearClient(channel, state)
    stack.push_async_callback(client.close)
    return _LinearMCPAuth(client, workspace_id)


class _LinearMCPAuth(httpx.Auth):
    def __init__(self, client: LinearClient, workspace_id: str) -> None:
        self._client = client
        self._workspace_id = workspace_id

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        if str(request.url) != LINEAR_MCP_URL:
            raise httpx.RequestError("Linear channel credentials require the official MCP endpoint", request=request)

        await request.aread()
        token = await self._access_token(request)
        request.headers["Authorization"] = f"Bearer {token}"
        response = yield request
        if response.status_code == 401:
            token = await self._access_token(request, rejected_token=token)
            request.headers["Authorization"] = f"Bearer {token}"
            yield request

    async def _access_token(self, request: httpx.Request, *, rejected_token: str | None = None) -> str:
        try:
            return await self._client.access_token(self._workspace_id, rejected_token=rejected_token)
        except LinearApiError:
            raise httpx.RequestError(
                "Linear channel authorization is unavailable; reconnect the workspace in Linear channel settings",
                request=request,
            ) from None

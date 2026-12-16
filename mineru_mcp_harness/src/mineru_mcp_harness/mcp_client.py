"""MCP client helpers: discover MinerU tools and expose them to a sync agent."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langchain_mcp_adapters.client import MultiServerMCPClient

SERVER_NAME = "mineru"


def mcp_config(server_url: str) -> dict[str, dict[str, str]]:
    return {
        SERVER_NAME: {
            "transport": "sse",
            "url": server_url,
        }
    }


async def _read_usage(client: MultiServerMCPClient) -> str | None:
    try:
        async with client.session(SERVER_NAME) as session:
            result = await session.read_resource("mineru://usage")
    except Exception:
        return None
    chunks: list[str] = []
    for content in getattr(result, "contents", []) or []:
        text = getattr(content, "text", None)
        if text:
            chunks.append(text)
    return "\n".join(chunks).strip() or None


async def load_mcp_bundle(server_url: str) -> tuple[list[BaseTool], str | None]:
    """Return LangChain tools plus the server's usage resource (if readable)."""
    client = MultiServerMCPClient(mcp_config(server_url))
    tools = await client.get_tools()
    usage = await _read_usage(client)
    return tools, usage


def _mcp_content_to_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts: list[str] = []
        for block in result:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(json.dumps(block, ensure_ascii=False, default=str))
        return "\n".join(parts)
    return str(result)


def _run_sync(call):
    """Run an async MCP tool even if the caller already has an event loop."""
    def invoke():
        return asyncio.run(call())

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return invoke()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(invoke).result()


def to_sync_tool(tool: BaseTool) -> BaseTool:
    """Convert the adapter's coroutine-only tool into a sync StructuredTool."""

    def call(**kwargs: Any) -> str:
        try:
            result = _run_sync(lambda: tool.ainvoke(kwargs))
        except Exception as error:  # keep the model in the loop with a clear error
            raise ToolException(
                f"MCP tool {tool.name!r} failed: {type(error).__name__}: {error}"
            ) from error
        return _mcp_content_to_text(result)

    return StructuredTool(
        name=tool.name,
        description=tool.description or tool.name,
        args_schema=tool.args,
        func=call,
        handle_tool_error=True,
    )


def make_sync_tools(tools: list[BaseTool]) -> list[BaseTool]:
    return [to_sync_tool(tool) for tool in tools]

import asyncio
import sys
from pathlib import Path

import pytest
from mcp.types import CallToolRequestParams, TextContent

from litellm.experimental_mcp_client.client import MCPClient
from litellm.types.mcp import MCPStdioConfig, MCPTransport


@pytest.mark.asyncio
async def test_mcp_agent():
    """Test LiteLLM's MCP client against the local math server over stdio."""
    server_path = Path(__file__).with_name("mcp_server.py")
    client = MCPClient(
        transport_type=MCPTransport.stdio,
        stdio_config=MCPStdioConfig(
            command=sys.executable,
            args=[str(server_path)],
        ),
        timeout=30,
    )

    async with asyncio.timeout(30):
        tools = await client.list_tools()
        result = await client.call_tool(
            CallToolRequestParams(name="add", arguments={"a": 3, "b": 5})
        )

    assert {tool.name for tool in tools} >= {"add", "multiply"}
    assert result.isError is False
    assert len(result.content) == 1
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "8"

import argparse
import asyncio
import json
from typing import Any

from src.tools.mcp_client import close_mcp_client_sessions, get_mcp_tools


def preview(value: Any, max_chars: int = 4000) -> str:
    """Return a readable preview without flooding the terminal."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, indent=2)
        except TypeError:
            text = str(value)

    if len(text) > max_chars:
        return text[:max_chars] + f"\n... <truncated, total {len(text)} chars>"
    return text


async def invoke_tool(tools_by_name: dict, tool_name: str, payload: dict) -> None:
    print(f"\n=== Calling tool: {tool_name} ===")
    print("Input:")
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    tool = tools_by_name.get(tool_name)
    if tool is None:
        available = ", ".join(sorted(tools_by_name))
        raise RuntimeError(f"Tool not found: {tool_name}. Available tools: {available}")

    result = await tool.ainvoke(payload)

    print("\nOutput preview:")
    print(preview(result))


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Directly call MCP tools without using the LLM/ReAct agent."
    )
    parser.add_argument("--code", default="sh.600519", help="Stock code, e.g. sh.600519")
    parser.add_argument("--start-date", default="2024-07-01", help="YYYY-MM-DD")
    parser.add_argument("--end-date", default="2024-07-10", help="YYYY-MM-DD")
    parser.add_argument("--frequency", default="d", help="Baostock frequency, e.g. d/w/m")
    parser.add_argument("--adjust-flag", default="3", help="1=qfq, 2=hfq, 3=none")
    args = parser.parse_args()

    try:
        print("Loading MCP tools...")
        tools = await get_mcp_tools()
        print(f"Loaded {len(tools)} tools.")
        print("Available tools:")
        for item in tools:
            print(f"- {item.name}")

        if not tools:
            raise RuntimeError(
                "No MCP tools were loaded. Check the MCP server startup logs above."
            )

        tools_by_name = {tool.name: tool for tool in tools}

        await invoke_tool(
            tools_by_name,
            "get_historical_k_data",
            {
                "code": args.code,
                "start_date": args.start_date,
                "end_date": args.end_date,
                "frequency": args.frequency,
                "adjust_flag": args.adjust_flag,
            },
        )

        await invoke_tool(
            tools_by_name,
            "get_stock_basic_info",
            {
                "code": args.code,
            },
        )

    finally:
        await close_mcp_client_sessions()


if __name__ == "__main__":
    asyncio.run(main())

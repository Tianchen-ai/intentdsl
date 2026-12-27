"""Connect to the locally installed manual and check a window and contraction."""
import asyncio
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def check():
    params = StdioServerParameters(command=sys.executable, args=["-m", "intentdsl.manual"])
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        tools = (await client.list_tools()).tools
        names = {t.name for t in tools}
        assert {"chapter", "api", "lookup", "unfold", "contraction", "search"} <= names
        assert all(t.annotations.readOnlyHint for t in tools)

        async def ask(name, /, **arguments):
            answer = await client.call_tool(name, arguments)
            if answer.isError:
                raise RuntimeError(f"{name} failed: {answer.content}")
            return answer

        for name, arguments, expected in [
            ("search", {"query": "padding"}, "windows"),
            ("chapter", {"id": "loops"}, "ordered"),
            ("api", {"name": "I.region_scan"}, "region_scan"),
            ("lookup", {"topics": ["broadcast 3,1,9 + 4,9"]}, "(3, 4, 9)"),
        ]:
            answer = await ask(name, **arguments)
            assert expected in answer.content[0].text, answer.content
        windows = await ask("unfold", shape=[2, 7, 13, 19], sizes=[3, 3], padding=1)
        shape = windows.structuredContent["result"]
        assert shape == [2, 7, 13, 19, 3, 3]
        product = await ask("contraction", equation="bchwij,fcij->bfhw",
                            left=shape, right=[17, 7, 3, 3])
        assert product.structuredContent["shape"] == [2, 17, 13, 19]
        print("Connected to", ", ".join(sorted(names)))
        print("Window", shape, "-> output", product.structuredContent["shape"])


if __name__ == "__main__":
    asyncio.run(check())

"""The reference uses the same shape rules as authoring, without compiling."""
import asyncio
import os
import sys

import pytest

import intentdsl as I
from intentdsl import manual


def test_reference_resolves_the_public_surface():
    chapters, symbols = manual._manual()
    assert all(hasattr(I, name) for name in symbols)
    for name in ("I.unfold", "intentdsl.einsum", "@I.kernel", "I.argmax", "I.arg_reduce.max"):
        assert "Unknown symbol" not in manual.api(name)
    assert "windows" in manual.search("padding")
    assert "Unknown symbol" in manual.api("I.nonexistent")
    assert "region_scan" in manual.chapter("collectives")
    assert "leading tuple" in manual.api("I.DType")
    assert "nonzero incoming state" in manual.api("I.region_scan")
    assert set(symbols.values()) <= chapters.keys()


def test_batch_geometry_matches_the_authoring_rules():
    result = manual.lookup(["view 35 -> 1,5,7,1", "broadcast 3,1,9 + 4,9",
                            "axes ij -> ji : i*", "view 6 -> 3,3",
                            "broadcast 3,2 + 4,2", "axes ij -> ii : i*"])
    assert "Equal element counts (35)" in result
    assert "Broadcast shape (3, 4, 9)" in result
    assert "[:, i]" in result
    assert result.count("Invalid geometry") == 3
    assert manual.unfold([2, 4, 128], [5], padding=2) == [2, 4, 128, 5]
    shape = manual.unfold([2, 4, 13, 9], [3, 2], stride=[2, 1], dilation=2)
    assert shape == [2, 4, 5, 7, 3, 2]
    result = manual.contraction("bchwkl,fckl->bfhw", shape, [32, 4, 3, 2])
    assert result["shape"] == (2, 32, 5, 7)
    assert result["left"] == (1, 4, 5)
    assert result["permutation"] == (0, 3, 1, 2)
    with pytest.raises(ValueError, match="conflicting extents"):
        manual.contraction("ik,jk->ij", [4, 8], [8, 9])
    with pytest.raises(ValueError, match="distinct"):
        manual.unfold([8, 8], [2, 3], axes=[0, -2])


def test_stdio_client_can_use_all_tools_without_a_device(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def check():
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "intentdsl.manual"],
            env=dict(PYTHONPATH=os.pathsep.join(sys.path), CUDA_VISIBLE_DEVICES="",
                     INTENTDSL_LIBRARY=str(tmp_path / "nonexistent.so")),
            cwd=tmp_path,
        )
        async with stdio_client(params) as (rx, tx), ClientSession(rx, tx) as client:
            await client.initialize()
            tools = (await client.list_tools()).tools
            assert all(t.annotations.readOnlyHint for t in tools)
            requests = {
                "chapter": ({"id": "loops"}, "ordered"),
                "search": ({"query": "padding"}, "windows"),
                "lookup": ({"topics": ["broadcast 2,1 + 4"]}, "(2, 4)"),
                "api": ({"name": "I.argmax"}, "position"),
                "unfold": ({"shape": [2, 4, 128], "sizes": [5], "padding": 2}, "128"),
                "contraction": ({"equation": "ik,jk->ij", "left": [3, 4], "right": [5, 4]}, "permutation"),
            }
            assert set(requests) == {t.name for t in tools}
            for key, (args, expected) in requests.items():
                reply = await client.call_tool(key, args)
                assert not reply.isError
                assert expected in " ".join(c.text for c in reply.content)
            bad = await client.call_tool("unfold", {"shape": [3], "sizes": [7]})
            assert bad.isError

            # Pass a logical window directly into a contraction, without
            # parsing text or invoking an actual target compiler.
            window = await client.call_tool(
                "unfold", {"shape": [2, 7, 13, 19], "sizes": [3, 3], "padding": 1})
            equation = "bchwij,fcij->bfhw"
            args = dict(equation=equation, left=window.structuredContent["result"],
                        right=[17, 7, 3, 3])
            result = await client.call_tool("contraction", args)
            assert result.structuredContent == {
                "left": [1, 4, 5], "right": [1, 2, 3], "left_batch": [], "right_batch": [],
                "permutation": [0, 3, 1, 2], "shape": [2, 17, 13, 19],
            }
            bad = await client.call_tool("contraction", dict(args, right=[17, 8, 3, 3]))
            assert bad.isError

    asyncio.run(check())


def test_reduction_shapes_and_carry_diagnostics():
    result = manual.lookup(["reduce 3,4,5 -> -1,1", "reduce 3,4,5 -> 2,-1",
                            "reduce 3,4,5 -> 3", "reduce 7 -> -1"])
    assert "Reduction shape (3,). With keepdims=True the shape is (3, 1, 1)" in result
    assert "Reduction shape (). With keepdims=True the shape is (1,)" in result
    assert result.count("Invalid geometry") == 2

    @I.kernel
    def invalid(x: I.In[I.f32, (8,)], out: I.Out[I.f32, (8,)]):
        total = I.f32(0.0)
        for k in I.ordered(4):
            total = total + x[:]
        out[:] = total

    with pytest.raises(ValueError, match="loop state 'total' starts as f32 but yields tensor<8xf32>"):
        I.canonical_ir(invalid)

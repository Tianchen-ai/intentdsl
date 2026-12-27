# IntentDSL for coding assistants

**English** · [简体中文](mcp.zh-CN.md) · [Handbook](README.md) · [Author API](../python/intentdsl/authoring.md)

The compiler distribution includes an optional read-only Model Context Protocol (MCP) server. It answers API questions and evaluates static shape expressions. The manual uses the same shape rules as the Python frontend. It never reads your repository, launches a model or runs submitted code.

## Connect the manual

In the environment used by the MCP client, run

```sh
python -m pip install 'intentdsl[manual]'
```

Register the executable as a **stdio** server. For clients that use an `mcpServers` object, merge this entry into the existing configuration. Keep the client's other servers intact.

```json
{
  "mcpServers": {
    "intentdsl": {
      "command": "intentdsl-manual",
      "args": []
    }
  }
}
```

If the client cannot see a virtual environment's executable, use its full path as the command. Equivalently, use the virtual environment's Python as the command with `["-m", "intentdsl.manual"]` as the arguments. The process waits for a client on standard input. For an end-to-end check, use `python agent/check_manual.py` from this checkout. No accelerator is needed.

## Ask precise questions

| Request | Tool | Example input |
| --- | --- | --- |
| Find related constructs | `search` | `{"query":"padding"}` |
| Inspect a signature or a rule | `api` | `{"name":"I.region_scan"}` |
| Read a section | `chapter` | `{"id":"loops"}`, or the empty ID to list sections |
| Check several shapes together | `lookup` | `{"topics":["view 35 -> 1,5,7,1","broadcast 3,1,9 + 4,9","axes ij -> ji : i*"]}` |
| Check a logical window | `unfold` | `{"shape":[2,7,13,19],"sizes":[3,3],"padding":1}` |
| Check the contracting axes | `contraction` | `{"equation":"bchwij,fcij->bfhw","left":[2,7,13,19,3,3],"right":[17,7,3,3]}` |

The window has shape (2, 7, 13, 19, 3, 3). Channels and both window axes disappear in the contraction, leaving (2, 17, 13, 19). A filter with eight input channels instead of seven produces a static conflict. Try the same steps on [the actual filter bank](../examples/linalg/projections.py).

## From a request to a checked answer

A useful request supplies the full call boundary and separates correctness from performance. For example,

> Implement a causal normalized weighted sum and return the probability assigned to [lo, hi) for every row. The interval restricts only the extra numerator. Preserve the value output and use FP32 row statistics. Check a uniform row of length 257 with [47, 138), an empty interval and an interval crossing a panel boundary. First show the algorithm and an independent oracle. State what was compiled and what actually ran.

The [workflow](../agent/skills/intentdsl-development.md) pairs this request with the [interval example](../examples/attention/interval_mass.py) and the [device trace](trace_attention.py). A shape check cannot establish correct values, safe scatter indices or a valid merge law. The client can keep those questions separate from the choice of target.

# IntentDSL for coding assistants

**English** · [简体中文](README.zh-CN.md) · [Handbook](../docs/README.md) · [Author API](../python/intentdsl/authoring.md)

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

[Tool signatures and a worked task](../docs/mcp.md) · [Author workflow](skills/intentdsl-development.md) · [Example configuration](client.json)

# 让编程助手使用 IntentDSL

[English](README.md) · **简体中文** · [手册](../docs/README.zh-CN.md) · [作者 API](../python/intentdsl/authoring.md)

编译器可选安装一个只读 MCP 服务。它提供 API 查询与静态形状检查，形状规则与 Python 前端一致。服务本身不读取代码仓库、不调用模型，也不执行提交的程序。

## 接入

在客户端使用的 Python 环境中安装。

```sh
python -m pip install 'intentdsl[manual]'
```

选择标准输入输出传输。支持 `mcpServers` 的客户端可以合入以下配置，保留原有服务。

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

如果桌面客户端找不到虚拟环境中的命令，将 `command` 改为该环境中可执行文件的完整路径。也可以把它设为 Python 解释器的路径，并将参数改为 `["-m", "intentdsl.manual"]`。服务通过标准输入等待客户端消息。在本仓库运行 `python agent/check_manual.py` 可实际建立连接并验证六个工具，无需设备。

[六个工具的参数和完整任务示例](../docs/mcp.zh-CN.md) · [编程步骤](skills/intentdsl-development.md) · [示例配置](client.json)

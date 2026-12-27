# 让编程助手使用 IntentDSL

[English](mcp.md) · **简体中文** · [手册](README.zh-CN.md) · [作者 API](../python/intentdsl/authoring.md)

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

## 六个工具

| 目标 | 工具 | 示例输入 |
| --- | --- | --- |
| 根据关键词寻找构造 | `search` | `{"query":"padding"}` |
| 查询符号和语义 | `api` | `{"name":"I.region_scan"}` |
| 阅读整章 | `chapter` | `{"id":"loops"}`，传空字符串可列出章节 |
| 批量验证维度和下标 | `lookup` | `{"topics":["view 35 -> 1,5,7,1","broadcast 3,1,9 + 4,9","axes ij -> ji : i*"]}` |
| 推导窗口 | `unfold` | `{"shape":[2,7,13,19],"sizes":[3,3],"padding":1}` |
| 检查收缩轴 | `contraction` | `{"equation":"bchwij,fcij->bfhw","left":[2,7,13,19,3,3],"right":[17,7,3,3]}` |

窗口形状为 (2, 7, 13, 19, 3, 3)，输入通道和两个窗口轴被消去，输出为 (2, 17, 13, 19)。把权重的输入通道改成 8，形状检查会报告冲突。可以对照[实际滤波程序](../examples/linalg/projections.py)理解这一过程。

## 一个完整的需求

> 编写因果归一化加权和，同时返回每一行在 [lo, hi) 内的概率。区间只筛选新增分子的贡献，原向量输出保持不变，行统计用 FP32。用长度 257 的均匀分布和 [47, 138) 做检查，再试空区间和跨分块的区间。先给出算法与独立参考，分别说明哪些代码完成了编译、哪些在真机上完成了验数。

继续阅读[编程步骤](../agent/skills/intentdsl-development.md)、[区间概率示例](../examples/attention/interval_mass.py)和[设备侧的完整检查](trace_attention.py)。形状检查只能说明维度相容，数值、索引唯一性和分段组合律各有独立的验证方法。

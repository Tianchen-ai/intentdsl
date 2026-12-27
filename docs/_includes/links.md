{% assign source = "](https://github.com/Tianchen-ai/intentdsl/blob/main/docs/" %}
{% assign full_url = source | append: "https://" %}
{% assign parent = source | append: "../" %}
{% assign english = source | append: "README.md)" %}
{% assign chinese = source | append: "README.zh-CN.md)" %}
{% assign images = source | append: "assets/" %}
{% assign starten = source | append: "start.md)" %}
{% assign startzh = source | append: "start.zh-CN.md)" %}
{% assign languageen = source | append: "language.md)" %}
{% assign languagezh = source | append: "language.zh-CN.md)" %}
{% assign compileren = source | append: "compiler.md)" %}
{% assign compilerzh = source | append: "compiler.zh-CN.md)" %}
{% assign mcpen = source | append: "mcp.md)" %}
{% assign mcpzh = source | append: "mcp.zh-CN.md)" %}
{% assign resultsen = source | append: "results.md)" %}
{% assign resultszh = source | append: "results.zh-CN.md)" %}
{% if page.lang == "zh" %}
*[目录](/intentdsl/zh/wiki/)* · [首次运行](/intentdsl/zh/wiki/start/) · [编程指南](/intentdsl/zh/) · [语言参考](/intentdsl/zh/wiki/language/) · [编译过程](/intentdsl/zh/wiki/compiler/) · [MCP 接入](/intentdsl/zh/wiki/mcp/) · [实测结果](/intentdsl/zh/wiki/results/)
{% else %}
*[Wiki](/intentdsl/wiki/)* · [First run](/intentdsl/wiki/start/) · [Handbook](/intentdsl/) · [Language](/intentdsl/wiki/language/) · [Compiler](/intentdsl/wiki/compiler/) · [MCP](/intentdsl/wiki/mcp/) · [Experiments](/intentdsl/wiki/results/)
{% endif %}

{{ manual
  | replace: "](", source
  | replace: full_url, "](https://"
  | replace: parent, "](https://github.com/Tianchen-ai/intentdsl/blob/main/"
  | replace: english, "](/intentdsl/)"
  | replace: chinese, "](/intentdsl/zh/)"
  | replace: images, "](/intentdsl/assets/"
  | replace: starten, "](/intentdsl/wiki/start/)"
  | replace: startzh, "](/intentdsl/zh/wiki/start/)"
  | replace: languageen, "](/intentdsl/wiki/language/)"
  | replace: languagezh, "](/intentdsl/zh/wiki/language/)"
  | replace: compileren, "](/intentdsl/wiki/compiler/)"
  | replace: compilerzh, "](/intentdsl/zh/wiki/compiler/)"
  | replace: mcpen, "](/intentdsl/wiki/mcp/)"
  | replace: mcpzh, "](/intentdsl/zh/wiki/mcp/)"
  | replace: resultsen, "](/intentdsl/wiki/results/)"
  | replace: resultszh, "](/intentdsl/zh/wiki/results/)"
}}

---

{% if page.lang == "zh" %}
[返回目录](/intentdsl/zh/wiki/) · [示例](https://github.com/Tianchen-ai/intentdsl/tree/main/examples) · [PyPI](https://pypi.org/project/intentdsl/)
{% else %}
[Wiki index](/intentdsl/wiki/) · [Examples](https://github.com/Tianchen-ai/intentdsl/tree/main/examples) · [PyPI](https://pypi.org/project/intentdsl/)
{% endif %}

{% assign source = "](https://github.com/Tianchen-ai/intentdsl/blob/main/docs/" %}
{% assign full_url = source | append: "https://" %}
{% assign parent = source | append: "../" %}
{% assign english = source | append: "README.md)" %}
{% assign chinese = source | append: "README.zh-CN.md)" %}
{% assign images = source | append: "assets/" %}
{{ manual
  | replace: "](", source
  | replace: full_url, "](https://"
  | replace: parent, "](https://github.com/Tianchen-ai/intentdsl/blob/main/"
  | replace: english, "](/intentdsl/)"
  | replace: chinese, "](/intentdsl/zh/)"
  | replace: images, "](/intentdsl/assets/"
}}

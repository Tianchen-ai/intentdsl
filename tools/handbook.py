"""Build the bilingual handbook from docs/README*.md with Python-Markdown."""
import os
from pathlib import Path
import re
import markdown

root=Path(__file__).resolve().parents[1]
name="IntentDSL" if (root/"python/intentdsl").is_dir() else "IntentBench"
repo=f"https://github.com/Tianchen-ai/{name.lower()}"
docs=root/"docs"
style="""
:root {--ink:#142f47;--muted:#47617a;--line:#d8e4e9;--sea:#00736e;color-scheme:light}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#fff;
font:17px/1.73 system-ui,-apple-system,"Segoe UI",sans-serif}
header{border-bottom:1px solid var(--line);background:#f5f9f9}
header div,main{max-width:1170px;margin:auto;padding:0 32px}header div{height:70px;display:flex;
align-items:center;justify-content:space-between}header strong{font-size:24px;letter-spacing:-1px}
nav{display:flex;gap:23px;font-size:15px}a{color:var(--sea);text-underline-offset:.21em}
nav a,aside a{text-decoration:none}a:hover{text-decoration:underline}
main{display:grid;grid-template-columns:230px minmax(0,1fr);gap:56px;margin-top:42px}
aside{align-self:start;position:sticky;top:30px;font-size:14px;padding-top:10px}
aside a{display:block;color:var(--muted);padding:7px 0}
aside a:hover{color:var(--sea)}article{min-width:0;padding-bottom:10vh}
h1,h2{line-height:1.23;letter-spacing:-.028em}h1{margin:0 0 28px;font-size:clamp(31px,4.2vw,49px)}
h2{margin:52px 0 18px;padding-top:24px;border-top:1px solid var(--line);font-size:28px;scroll-margin-top:18px}
h2:target{color:var(--sea)}code{font: .9em/1.56 "SFMono-Regular",Consolas,monospace;
background:#eaf1f4;padding:.11em .25em;border-radius:4px}pre{background:#112e45;color:#edf7f6;
padding:20px 24px;overflow:auto;border-radius:8px}pre code{padding:0;background:transparent}
table{display:block;overflow:auto;border-collapse:collapse;width:100%;font-size:15px}
th,td{padding:12px 16px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{background:#e7f2f0}td:first-child{white-space:nowrap}img{width:100%;height:auto}
footer{font-size:14px;margin:48px 0;color:var(--muted)}
@media(max-width:880px){main{display:block;margin-top:15px}header div,main{padding:0 20px}
aside{position:static;margin-bottom:25px;line-height:1.45}nav{gap:13px}nav a:first-child{display:none}
body{font-size:16px}h2{font-size:23px}}
@media print{aside,header{display:none}main{display:block}body{font-size:11pt}pre{white-space:pre-wrap;color:var(--ink)}
h2{break-after:avoid}pre,tr,img{break-inside:avoid}}
"""
for zh in (False,True):
    target=docs/"zh" if zh else docs
    target.mkdir(exist_ok=True)
    source=(docs/("README.zh-CN.md" if zh else "README.md")).read_text()
    source=source.split("\n\n",1)[0]+"\n\n"+source.split("\n\n",2)[2]
    body=markdown.markdown(source,extensions=["tables","fenced_code","toc"])
    def resolve(match):
        attr,url=match.groups()
        if url.startswith(("https://","#")):
            return match[0]
        p=(docs/url).resolve()
        if not p.exists():
            raise ValueError(p)
        if attr=="src":
            href=os.path.relpath(p,target)
        else:
            href=f"{repo}/{'tree' if p.is_dir() else 'blob'}/main/{p.relative_to(root)}"
        return f'{attr}="{href}"'
    body=re.sub(r'(src|href)="([^"]+)"',resolve,body)
    toc="".join(f'<a href="#{anchor}">{title}</a>' for anchor,title in re.findall(r'<h2 id="([^"]+)">([^<]+)</h2>',body))
    lang,title,link,alt,label,contents=(("zh-CN","使用手册","../","English","示例","目录") if zh else
        ("en","Handbook","zh/","简体中文","Examples","On this page"))
    extra=".zh-CN" if zh else ""
    dest=target/"index.html"
    dest.write_text(f"""<!doctype html>
<html lang="{lang}"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{name} · {title}</title><style>{style}</style>
<header><div><strong>{name}</strong><nav><a href="{repo}/blob/main/examples/README{extra}.md">{label}</a>
<a href="{repo}">GitHub</a><a href="{link}">{alt}</a></nav></div></header>
<main><aside><b>{contents}</b>{toc}</aside><article>{body}
<footer>{name} · Apache License 2.0 · <a href="{repo}/blob/main/docs/README{extra}.md">Markdown</a></footer>
</article></main></html>\n""")
(docs/".nojekyll").touch()

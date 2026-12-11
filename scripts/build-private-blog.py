#!/usr/bin/env python3
"""Render the owner's reading records outside the public website."""
from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import markdown

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT.parent / 'shalfun-blog-private'
ESC = html.escape
STYLE = '''
* { box-sizing: border-box; }
body { max-width: 1000px; margin: 32px auto; padding: 0 22px;
  color: #303940; background: white; font: 15px/1.75 Lato, Arial, sans-serif; }
a { color: #216ca6; text-decoration: none; }
a:hover { text-decoration: underline; }
nav { display: flex; flex-wrap: wrap; gap: 10px 24px; padding-bottom: 16px;
  border-bottom: 1px solid #dde4e3; font-size: 14px; }
h1 { font-size: 30px; line-height: 1.3; margin-top: 28px; }
h2 { font-size: 21px; line-height: 1.5; margin: 36px 0 12px; }
h3 { font-size: 17px; }
.language { margin-left: auto; }
.meta { color: #6a747b; font-size: 13px; }
section { border-top: 1px solid #e8edeb; padding: 6px 0 24px; }
dt { font-size: 13px; color: #6a747b; margin-top: 14px; }
dd { margin: 2px 0; }
details { margin: 16px 0; }
summary { cursor: pointer; color: #365f4c; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 12px; }
table { display: block; overflow-x: auto; border-collapse: collapse; font-size: 13px; }
th, td { border-bottom: 1px solid #dde4e3; padding: 8px; text-align: left; }
p, li, dd { overflow-wrap: anywhere; }
:target { scroll-margin-top: 20px; }
'''


def tr(lang, english, chinese):
    return english if lang == 'en' else chinese


def local(value, lang):
    return value.get(lang, '') if isinstance(value, dict) else value


def filename(page, lang):
    return page + ('.zh' if lang == 'zh' else '') + '.html'


def page(title, body, name, lang):
    other = 'zh' if lang == 'en' else 'en'
    return f'''<!doctype html><html lang="{tr(lang, 'en', 'zh-CN')}">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{ESC(title)} · Xiaofan Li</title><style>{STYLE}</style></head>
<body><nav><a href="index.html">{tr(lang, 'Local notes', '本地资料')}</a>
<a href="{filename('sources',lang)}">Reading desk</a>
<a href="{filename('research',lang)}">Research trail</a>
<a class="language" href="{filename(name,other)}">{tr(lang, '中文', 'EN')}</a></nav>
<main><h1>{ESC(title)}</h1>{body}</main></body></html>\n'''


def render_markdown(path):
    rendered = markdown.markdown(path.read_text(), extensions=['tables', 'fenced_code', 'attr_list'])

    def fix_link(match):
        original = html.unescape(match.group(1))
        url = urlsplit(original)
        if url.scheme or url.netloc or not url.path:
            return match.group(0)
        if (PRIVATE / url.path).exists():
            return match.group(0)
        public_path = ROOT / 'blog' / url.path
        if public_path.exists():
            target = os.path.relpath(public_path.resolve(), PRIVATE)
            return 'href="' + ESC(urlunsplit(('', '', target, url.query, url.fragment)), quote=True) + '"'
        return match.group(0)

    return re.sub(r'href="([^"]+)"', fix_link, rendered)


def field(label, value, lang):
    return f'<dt>{ESC(label)}</dt><dd>{ESC(str(local(value,lang)))}</dd>'


def main():
    if PRIVATE.resolve().is_relative_to(ROOT):
        raise ValueError('Private records must remain outside the website.')
    sources = json.loads((PRIVATE / 'content/sources.json').read_text())
    dossiers = json.loads((PRIVATE / 'content/dossiers.json').read_text())
    PRIVATE.chmod(0o700)
    for lang in ('en', 'zh'):
        source_items = []
        for key, source in sources.items():
            fields = ''.join(field(label, source.get(key_name, ''), lang) for key_name, label in [
                ('scope', tr(lang, 'Sections read', '阅读范围')),
                ('insight', tr(lang, 'Reading note', '阅读笔记')),
                ('note', tr(lang, 'Limits and follow-up', '局限与待确认事项')),
            ])
            source_items.append(f'''<section id="{ESC(key,quote=True)}">
<h2><a href="{ESC(source['url'],quote=True)}">{ESC(source['title'])}</a></h2>
<p class="meta">{ESC(str(source['year']))} · {ESC(str(source.get('family','')))}</p>
<dl>{fields}</dl><details><summary>{tr(lang,'Retrieval record','获取记录')}</summary>
<pre>{ESC(json.dumps(source.get('retrieval',{}),ensure_ascii=False,indent=2))}</pre></details></section>''')
        mapping = render_markdown(PRIVATE / f'content/reading-map.{lang}.md')
        source_body = f'''<p>{len(sources)} {tr(lang,'source records.','条文献记录。')}</p>
<details><summary>{tr(lang,'Model and topic map','模型与主题索引')}</summary>{mapping}</details>
{''.join(source_items)}'''
        (PRIVATE / filename('sources',lang)).write_text(page('Reading desk', source_body, 'sources', lang))

        posts = []
        for path in (ROOT / 'blog/content/posts').glob(f'*.{lang}.md'):
            metadata, body = path.read_text().split('\n---\n',1)
            posts.append((json.loads(metadata), body))
        topic_items = []
        for post, body in sorted(posts, key=lambda entry: entry[0]['number']):
            dossier = dossiers[post['slug']]
            fields = ''.join(field(label, dossier[key], lang) for key, label in [
                ('question', tr(lang, 'Question', '问题')),
                ('counter', tr(lang, 'Counterevidence and constraints', '反例与限制')),
                ('experiment', tr(lang, 'Experiment to try', '可以怎样验证')),
            ])
            refs = list(dict.fromkeys(re.findall(r'\[@([a-z0-9-]+)\]', body)))
            citations = ''.join(f'<li><a href="{filename("sources",lang)}#{key}">{ESC(sources[key]["title"])}</a></li>' for key in refs)
            article = f'../{ROOT.name}/blog/{filename(post["slug"],lang)}'
            topic_items.append(f'''<section id="{post['slug']}"><h2><a href="{article}">{ESC(post['title'])}</a></h2>
<dl>{fields}</dl><details><summary>{tr(lang,'Reading records','相关阅读记录')} ({len(refs)})</summary>
<ul>{citations}</ul></details></section>''')
        method = render_markdown(PRIVATE / f'content/research-method.{lang}.md')
        research_body = f'''<p>{len(posts)} {tr(lang,'topics, with questions, counterevidence, and proposed checks.','个主题的问题、反例和验证思路。')}</p>
<details><summary>{tr(lang,'Collection log saved on 2026-12-01','2026-12-01 保存的资料收集记录')}</summary>{method}</details>
{''.join(topic_items)}'''
        (PRIVATE / filename('research',lang)).write_text(page('Research trail', research_body, 'research', lang))

        home = f'''<p>{tr(lang,'These files are outside the website directory. Open them locally; they are not part of the public blog.','这些文件存放在网站目录之外，只供本地阅读，不随 Blog 发布。')}</p>
<ul><li><a href="{filename('sources',lang)}">Reading desk</a> · {tr(lang,'sources and reading notes','文献与阅读笔记')}</li>
<li><a href="{filename('research',lang)}">Research trail</a> · {tr(lang,'questions, counterevidence, and follow-up experiments','问题、反例与后续实验')}</li>
<li><a href="content/access-notes.json">{tr(lang,'Access and attribution notes','资料获取与归属记录')}</a></li>
<li><a href="research/readings.json">{tr(lang,'Original reading records','原始阅读记录')}</a></li>
<li><a href="VALIDATION.md">{tr(lang,'Earlier validation notes','此前的检查记录')}</a></li></ul>'''
        (PRIVATE / filename('index',lang)).write_text(page(tr(lang,'Local notes','本地资料'),home,'index',lang))
    print(f'Private reader: {PRIVATE / "index.zh.html"}')


if __name__ == '__main__':
    main()

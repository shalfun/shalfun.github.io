#!/usr/bin/env python3
"""Build paired, fully static English/Chinese research notes and their archive."""
from __future__ import annotations
import html
import json
import re
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET
import markdown

ROOT = Path(__file__).resolve().parents[1]
BLOG = ROOT / 'blog'
CONTENT = BLOG / 'content'
SITE = 'https://shalfun.github.io'
ESC = html.escape
LANGS = ('en', 'zh')
HTML_LANG = {'en': 'en', 'zh': 'zh-CN'}


def tr(lang, en, zh):
    return en if lang == 'en' else zh


def localized(value, lang):
    return value[lang] if isinstance(value, dict) else value


def filename(slug, lang):
    return slug + ('.zh' if lang == 'zh' else '') + '.html'


def cover(slug, lang):
    return f'assets/covers/{slug}{".zh" if lang == "zh" else ""}.svg'


def archive_hash(lang):
    return '#blog-zh' if lang == 'zh' else '#blog'


def index_url(lang):
    return '../' + archive_hash(lang)


def language_switch(slug, lang):
    links = []
    for code, label in [('en', 'EN'), ('zh', '中文')]:
        current = ' aria-current="page"' if code == lang else ''
        href = archive_hash(code) if slug == 'index' else filename(slug, code)
        links.append(f'<a href="{href}" lang="{HTML_LANG[code]}" hreflang="{HTML_LANG[code]}"{current}>{label}</a>')
    return f'<nav class="language-switch" aria-label="{tr(lang,"Article language","阅读语言")}">{"".join(links)}</nav>'


def header(lang):
    return f'''<a class="skip-link" href="#main">{tr(lang,'Skip to content','跳到正文')}</a>
<nav class="navbar" aria-label="{tr(lang,'Main navigation','主导航')}"><ul><li><a href="../#home">Main Page</a></li><li><a class="active" href="{index_url(lang)}" aria-current="page">Blog</a></li><li><a href="../#pubs">Publications</a></li><li class="nav-about"><a href="../#about">About</a></li></ul></nav>'''


def footer(lang):
    return f'''<footer class="blog-footer site-width"><span>Xiaofan Li</span><a href="feed{'.zh' if lang=='zh' else ''}.xml">RSS</a></footer>'''


def shell(title, description, slug, body, *, lang, image='blog/assets/covers/agentic-rl.svg', article=False, schema=None):
    canonical = 'blog/' + filename(slug, lang)
    alternates = ''.join(f'<link rel="alternate" hreflang="{HTML_LANG[code]}" href="{SITE}/blog/{filename(slug,code)}">' for code in LANGS)
    alternates += f'<link rel="alternate" hreflang="x-default" href="{SITE}/blog/{filename(slug,"en")}">'
    structured = json.dumps(schema, ensure_ascii=False).replace('</', '<\\/') if schema else ''
    math_assets = '<link rel="stylesheet" href="assets/katex/katex.min.css"><script defer src="assets/katex/katex.min.js"></script>' if article else ''
    compute_assets = '<script defer src="assets/compute-models.js"></script><script defer src="assets/compute-widgets.js"></script>' if slug in ('latent-reasoning','sparse-attention-cost','gpu-budget') else ''
    if slug == 'slime-verl':
        compute_assets = '<script defer src="assets/rl-systems-model.js"></script><script defer src="assets/rl-systems-widget.js"></script>'
    if slug == 'deepseek-v41-infra':
        compute_assets = '<script defer src="assets/infra-model.js"></script><script defer src="assets/infra-widget.js"></script>'
    return f'''<!DOCTYPE html>
<html lang="{HTML_LANG[lang]}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{ESC(title)} · Shalfun</title><meta name="description" content="{ESC(description,quote=True)}"><meta name="author" content="Xiaofan Li"><meta name="theme-color" content="#ffffff">
<link rel="canonical" href="{SITE}/{canonical}">{alternates}<meta property="og:locale" content="{tr(lang,'en_US','zh_CN')}"><meta property="og:title" content="{ESC(title,quote=True)}"><meta property="og:description" content="{ESC(description,quote=True)}"><meta property="og:type" content="{'article' if article else 'website'}"><meta property="og:url" content="{SITE}/{canonical}"><meta property="og:image" content="{SITE}/{image}"><meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="../assets/imgs/favicon.ico"><link rel="alternate" type="application/rss+xml" title="Shalfun · Research Notes" href="feed{'.zh' if lang=='zh' else ''}.xml"><link rel="stylesheet" href="../assets/site.css"><link rel="stylesheet" href="../stylesheet.css"><link rel="stylesheet" href="assets/blog.css"><link rel="stylesheet" href="assets/notebook.css"><link rel="stylesheet" href="../assets/navigation.css">{math_assets}
<script defer src="../assets/site.js"></script>{compute_assets}<script defer src="assets/blog.js"></script>
{f'<script type="application/ld+json">{structured}</script>' if schema else ''}
</head><body class="{'article-page' if article else 'blog-page'}">{header(lang)}{body}{footer(lang)}</body></html>\n'''


def read_post(path):
    meta_text, body = path.read_text(encoding='utf-8').split('\n---\n', 1)
    post = json.loads(meta_text)
    required = {'slug','lang','title','description','category','tags','date','number','thesis','kicker','visual_alt'}
    if not required <= post.keys():
        raise ValueError(f'{path.name}: missing {required-post.keys()}')
    if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', post['slug']) or post['lang'] not in LANGS:
        raise ValueError(f'{path.name}: invalid slug or language')
    if path.name != f'{post["slug"]}.{post["lang"]}.md':
        raise ValueError(f'{path.name}: filename must match slug and language')
    post.setdefault('updated', post['date'])
    for field in ('date', 'updated'):
        value = post[field]
        if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
            raise ValueError(f'{path.name}: {field} must be YYYY-MM-DD')
        datetime.fromisoformat(value)
    if post['updated'] < post['date']:
        raise ValueError(f'{path.name}: updated cannot precede date')
    if bool(post.get('date_event')) != bool(post.get('date_source')):
        raise ValueError(f'{path.name}: a topic date needs both an event and its source')
    post.update(body=body, path=path)
    return post


def compile_body(post, sources):
    lang = post['lang']
    refs = list(dict.fromkeys(re.findall(r'\[@([a-z0-9-]+)\]', post['body'])))
    missing = set(refs) - set(sources)
    if missing:
        raise ValueError(f'{post["slug"]}: unknown sources {missing}')
    counts = {}
    def citation(match):
        key = match.group(1)
        counts[key] = counts.get(key,0) + 1
        label = f'{tr(lang,"Reference","参考文献")} {refs.index(key)+1}: {sources[key]["title"]}'
        return f'<sup class="citation" id="cite-{key}-{counts[key]}"><a href="#ref-{key}" aria-label="{ESC(label,quote=True)}">[{refs.index(key)+1}]</a></sup>'
    text = re.sub(r'\[@([a-z0-9-]+)\]', citation, post['body'])
    def widget(match):
        return (BLOG/'templates'/f'{match.group(1)}.{lang}.html').read_text(encoding='utf-8')
    text = re.sub(r'\{\{widget:([a-z-]+)\}\}', widget, text)
    text = re.sub(r'\$\$\s*\n(.*?)\n\s*\$\$', lambda m:f'<div class="math-block">{ESC(m.group(1))}</div>', text, flags=re.S)
    md = markdown.Markdown(extensions=['tables','fenced_code','toc','attr_list','md_in_html'], extension_configs={'toc':{'toc_depth':'2-3'}})
    result = md.convert(text)
    result = wrap_tables(result, lang)
    bibliography = []
    for i,key in enumerate(refs,1):
        source = sources[key]
        backlinks = ' '.join(f'<a class="ref-back" href="#cite-{key}-{j}" aria-label="{tr(lang,"Back to citation","返回正文引用")} {i}.{j}">↩{j if counts[key]>1 else ""}</a>' for j in range(1,counts[key]+1))
        bibliography.append(f'<li id="ref-{key}"><a class="ref-title" href="{ESC(source["url"],quote=True)}">{ESC(source["title"])}</a> · {ESC(source["year"])} {backlinks}</li>')
    ref_title = tr(lang,'References','参考文献')
    result += f'<section class="references" aria-labelledby="references"><h2 id="references">{ref_title}</h2><ol>{"".join(bibliography)}</ol></section>'
    toc = md.toc.replace('</ul>\n</div>', f'<li><a href="#references">{tr(lang,"References","参考文献")}</a></li></ul>\n</div>')
    return result,toc,refs


def wrap_tables(text, lang):
    label = tr(lang,'Comparison table; scroll horizontally','对照表，可横向滚动')
    return re.sub(r'<table>.*?</table>', lambda m:f'<div class="table-wrap" tabindex="0" role="region" aria-label="{label}">{m.group(0)}</div>', text, flags=re.S)


def card(post, editions):
    lang = post['lang']
    # Stable category values and bilingual search keep filters when changing language.
    category = editions['en']['category']
    search = ' '.join(value for edition in editions.values() for value in [edition['title'],edition['description'],edition['category'],*edition['tags']])
    date_label = f'{tr(lang,"Topic date","主题日期")}: {post["date_event"]}' if post.get('date_event') else post['date']
    return f'''<article class="post-card" data-category="{ESC(category)}" data-search="{ESC(search,quote=True)}" data-date="{post['date']}" data-number="{post['number']}"><time datetime="{post['date']}" title="{ESC(date_label,quote=True)}" aria-label="{ESC(date_label + ': ' + post['date'],quote=True)}">{post['date']}</time><div class="post-copy"><h2><a href="blog/{filename(post['slug'],lang)}">{ESC(post['title'])}</a></h2><p>{ESC(post['description'])}</p></div></article>'''


def archive_view(posts, lang, paired):
    ordered = sorted(posts, key=lambda p: (p['date'], -p['number']), reverse=True)
    categories = {}
    for post in posts:
        categories.setdefault(paired[post['slug']]['en']['category'], post['category'])
    options = ''.join(f'<option value="{ESC(value,quote=True)}">{ESC(label)}</option>' for value,label in categories.items())
    suffix = '-zh' if lang == 'zh' else ''
    return f'''<main id="blog{suffix}" class="blog-archive" data-blog-archive lang="{HTML_LANG[lang]}" tabindex="-1" aria-labelledby="blog-heading{suffix}">
<header class="archive-header"><h1 id="blog-heading{suffix}">Blog</h1>{language_switch('index',lang)}</header>
<div class="archive-tools">
<label class="archive-search"><span>{tr(lang,'Search','搜索')}</span><input id="blog-query{suffix}" data-filter="query" type="search" placeholder="{tr(lang,'Title or topic','标题或主题')}" autocomplete="off"></label>
<label><span>{tr(lang,'Topic','主题')}</span><select id="blog-topic{suffix}" data-filter="topic"><option value="all">{tr(lang,'All topics','全部主题')}</option>{options}</select></label>
<label><span>{tr(lang,'Order','排序')}</span><select id="blog-sort{suffix}" data-filter="sort"><option value="newest">{tr(lang,'Topic date, newest first','按技术时间线')}</option><option value="series">{tr(lang,'Topic order','按主题顺序')}</option></select></label>
</div>
<div class="archive-count"><span id="result-count{suffix}" data-result-count role="status" aria-live="polite">{len(posts)} {tr(lang,'posts','篇文章')}</span></div>
<section class="post-list" aria-label="{tr(lang,'All blog posts','全部文章')}">{''.join(card(p,paired[p['slug']]) for p in ordered)}</section>
<div id="empty-state{suffix}" class="empty-state" hidden><p>{tr(lang,'No matching posts.','没有找到相关文章。')}</p><button type="button" id="reset-filters{suffix}" data-reset-filters>{tr(lang,'Clear search','清除筛选')}</button></div>
<footer class="blog-footer"><span>Xiaofan Li</span><a href="blog/feed{'.zh' if lang=='zh' else ''}.xml">RSS</a></footer>
</main>'''


def build_home_archive(grouped):
    homepage = ROOT / 'index.html'
    text = homepage.read_text(encoding='utf-8')
    start, end = '<!-- BLOG ARCHIVE START -->', '<!-- BLOG ARCHIVE END -->'
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError('The homepage must contain one BLOG ARCHIVE marker pair')
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    paired = {}
    for lang, entries in grouped.items():
        for post in entries:
            paired.setdefault(post['slug'], {})[lang] = post
    body = '\n'.join(archive_view(grouped[lang],lang,paired) for lang in LANGS)
    schema = {'@context':'https://schema.org','@type':'Blog','name':'Xiaofan Li · Blog','url':SITE+'/#blog','inLanguage':list(HTML_LANG.values()),'author':{'@type':'Person','name':'Xiaofan Li'}}
    body += '\n<script type="application/ld+json">' + json.dumps(schema,ensure_ascii=False).replace('</','<\\/') + '</script>'
    # Only this bounded region is generated; all original homepage content stays intact.
    homepage.write_text(before + start + '\n' + body + '\n' + end + after, encoding='utf-8')


def build_legacy_index(lang):
    target = index_url(lang)
    text = f'''<!DOCTYPE html>
<html lang="{HTML_LANG[lang]}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blog · Xiaofan Li</title><link rel="canonical" href="{SITE}/">
<script>const destination = new URL('../', location.href); destination.search = location.search; destination.hash = '{archive_hash(lang)}'; location.replace(destination.href);</script>
<noscript><meta http-equiv="refresh" content="0;url={target}"></noscript>
</head><body><p><a href="{target}">{tr(lang,'Continue to Blog','进入 Blog')}</a></p></body></html>
'''
    (BLOG/filename('index',lang)).write_text(text, encoding='utf-8')


def build_article(post, posts, sources):
    lang = post['lang']
    content,toc,refs = compile_body(post,sources)
    i = posts.index(post)
    neighbors = []
    for label,index in [(tr(lang,'Previous post','上一篇'),i-1),(tr(lang,'Next post','下一篇'),i+1)]:
        if 0 <= index < len(posts):
            other = posts[index]
            neighbors.append(f'<a href="{filename(other["slug"],lang)}"><small>{label}</small>{ESC(other["title"])}</a>')
    url = SITE + '/blog/' + filename(post['slug'],lang)
    dates = f'<time class="article-date" datetime="{post["date"]}">{post["date"].replace("-",".")}</time>'
    if post.get('date_event'):
        dates = f'<span class="article-topic-date" title="{ESC(post["date_event"],quote=True)}">{tr(lang,"Topic date","主题日期")} {dates}</span>'
    if post['updated'] != post['date']:
        dates += f'<span class="article-updated">{tr(lang,"Updated","更新")} <time datetime="{post["updated"]}">{post["updated"].replace("-",".")}</time></span>'
    body = f'''<div class="reading-progress" aria-hidden="true"><span></span></div>
<main id="main" class="site-width">
<div class="article-topline"><a href="{index_url(lang)}">← Blog</a>{language_switch(post['slug'],lang)}</div>
<header class="article-header"><h1>{ESC(post['title'])}</h1><div class="article-meta"><span class="article-author">Xiaofan Li</span>{dates}</div></header>
<div class="article-layout"><aside class="article-toc" aria-label="{tr(lang,'Contents','目录')}"><p>{tr(lang,'Contents','目录')}</p>{toc}<div class="toc-extra"><a href="#main">{tr(lang,'Back to top','回到顶部')} ↑</a></div></aside>
<article class="prose"><details class="mobile-toc"><summary>{tr(lang,'Contents','目录')}</summary>{toc}</details>
<figure class="article-cover"><img src="{cover(post['slug'],lang)}" alt="{ESC(post['visual_alt'],quote=True)}" width="800" height="420"></figure>
{content}<nav class="article-end" aria-label="{tr(lang,'More posts','更多文章')}">{''.join(neighbors)}</nav></article></div></main>'''
    schema = {'@context':'https://schema.org','@type':'BlogPosting','headline':post['title'],'description':post['description'],'author':{'@type':'Person','name':'Xiaofan Li','url':SITE+'/'},'dateModified':post['updated'],'inLanguage':HTML_LANG[lang],'mainEntityOfPage':url,'image':SITE+'/blog/'+cover(post['slug'],lang)}
    if not post.get('date_event'):
        schema['datePublished'] = post['date']
    (BLOG/filename(post['slug'],lang)).write_text(shell(post['title'],post['description'],post['slug'],body,lang=lang,image='blog/'+cover(post['slug'],lang),article=True,schema=schema))
    return len(refs)


def build_feed(posts, lang):
    rss = ET.Element('rss',version='2.0')
    channel = ET.SubElement(rss,'channel')
    for tag,value in [('title','Xiaofan Li · Blog'),('link',SITE+'/'+archive_hash(lang)),('description',tr(lang,'Notes on models, systems, and robotics by Xiaofan Li.','李晓帆关于模型、系统和机器人的技术文章。')),('language',HTML_LANG[lang])]:
        ET.SubElement(channel,tag).text = value
    latest_revision = datetime.fromisoformat(max(p['updated'] for p in posts)).strftime('%a, %d %b %Y 00:00:00 +0800')
    ET.SubElement(channel, 'lastBuildDate').text = latest_revision
    for p in sorted(posts, key=lambda p: (p['date'], -p['number']), reverse=True):
        item = ET.SubElement(channel,'item')
        url = SITE+'/blog/'+filename(p['slug'],lang)
        # The feed announces the current revision, not a historical topic event.
        feed_date = p['updated'] if p.get('date_event') else p['date']
        date = datetime.fromisoformat(feed_date).strftime('%a, %d %b %Y 00:00:00 +0800')
        for tag,value in [('title',p['title']),('link',url),('guid',url),('description',p['description']),('pubDate',date),('category',p['category'])]:
            ET.SubElement(item,tag).text = value
    ET.indent(rss)
    (BLOG/f'feed{".zh" if lang=="zh" else ""}.xml').write_bytes(ET.tostring(rss,encoding='utf-8',xml_declaration=True))


def main():
    sources = json.loads((CONTENT/'sources.json').read_text())
    posts = [read_post(p) for p in sorted((CONTENT/'posts').glob('*.md'))]
    if not posts:
        raise ValueError('No posts found')
    grouped = {lang:sorted([p for p in posts if p['lang']==lang],key=lambda p:p['number']) for lang in LANGS}
    for lang, entries in grouped.items():
        if len({p['slug'] for p in entries})!=len(entries) or len({p['number'] for p in entries})!=len(entries):
            raise ValueError(f'Duplicate slug or number: {lang}')
    if [p['slug'] for p in grouped['en']] != [p['slug'] for p in grouped['zh']]:
        raise ValueError('Every article must have matching English and Chinese editions')
    for en,zh in zip(grouped['en'],grouped['zh']):
        for post in (en,zh):
            if post.get('date_source') and post['date_source'] not in sources:
                raise ValueError(f'{post["slug"]}: unknown topic-date source')
        for pattern,label in [(r'\[@([a-z0-9-]+)\]','citations'),(r'\{#([a-z0-9-]+)\}','heading IDs'),(r'\{\{widget:([a-z-]+)\}\}','widgets')]:
            if re.findall(pattern,en['body']) != re.findall(pattern,zh['body']):
                raise ValueError(f'{en["slug"]}: editions differ in {label}')
        if any(en.get(field) != zh.get(field) for field in ('date', 'updated', 'date_source')):
            raise ValueError('Edition dates or revision dates differ')
    date = max(p['updated'] for p in posts)
    for lang,entries in grouped.items():
        for p in entries:
            if not (BLOG/cover(p['slug'],lang)).exists():
                raise ValueError('Missing cover '+cover(p['slug'],lang))
            count = build_article(p,entries,sources)
            print(f'{p["slug"]} ({lang}): {count} sources')
        build_legacy_index(lang)
        build_feed(entries,lang)
    build_home_archive(grouped)
    sitemap = ET.Element('urlset',xmlns='http://www.sitemaps.org/schemas/sitemap/0.9')
    homepage = ET.SubElement(sitemap,'url')
    ET.SubElement(homepage,'loc').text = SITE+'/'
    ET.SubElement(homepage,'lastmod').text = date
    for lang in LANGS:
        modified = {p['slug']: p['updated'] for p in grouped[lang]}
        for slug in [p['slug'] for p in grouped[lang]]:
            url = ET.SubElement(sitemap,'url')
            ET.SubElement(url,'loc').text = SITE+'/blog/'+filename(slug,lang)
            ET.SubElement(url,'lastmod').text = modified[slug]
    ET.indent(sitemap)
    (BLOG/'sitemap.xml').write_bytes(ET.tostring(sitemap,encoding='utf-8',xml_declaration=True))
    print(f'Built {len(posts)//2} bilingual articles, homepage archive, legacy redirects, feeds, and sitemap.')


if __name__ == '__main__':
    main()

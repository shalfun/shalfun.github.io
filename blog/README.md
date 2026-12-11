# Blog

Twenty articles, each with complete English and Chinese editions. English is the default. Article language links work without JavaScript; with JavaScript, switching languages also preserves the current section anchor.

## Build and preview

From the repository root, with Python 3.10 or newer:

```bash
python -m pip install -r requirements-blog.txt
python scripts/blog-figures.py
python scripts/build-blog.py
python -m http.server 8088 --bind 0.0.0.0
```

Open `http://localhost:8088/` and use the Main Page / Blog navigation. `http://localhost:8088/#blog` opens the archive directly; `#blog-zh` selects Chinese. Both views use the same document and URL path. Old `/blog/` and `/blog/index.zh.html` links redirect to those views. On a remote workspace, use the Codex preview or forward port 8088. Generated HTML, XML, and SVG files are served directly by GitHub Pages; production needs no Python process. The normal build uses local public files and needs no network or private cache.

The archive shows all twenty posts, newest topic date first. Search, topic selection, and date/topic-order sorting run locally; the URL retains the selected filters. Search covers both languages, and category values stay consistent when changing language. Without JavaScript, the views, all articles, and language links remain available; interactive filters are hidden. There is no pagination or homepage article preview. Each language has an RSS feed. The sitemap includes the shared homepage and forty article editions.

## Add or edit an article

1. Add `content/posts/my-topic.en.md` and `content/posts/my-topic.zh.md`. Each starts with JSON metadata, a line containing `---`, and Markdown. Copy an existing pair's fields; keep `slug`, `number`, `date`, and `updated` consistent between editions. Give each article a unique positive `number` for topic order and neighboring-article links.
2. Add original references to `content/sources.json`, using `title`, `url`, `year`, and optional `publication_date`. Cite a record with `[@source-id]`. The builder adds numbered references and return links.
3. Keep corresponding heading IDs, citations, and widgets in the same order, for example `## The mechanism {#mechanism}` and `## 机制 {#mechanism}`. The builder checks these relationships.
4. Supply English and Chinese diagrams in `assets/covers/`, with an 800 × 420 view box and accessible titles/descriptions. The figure script generates the current twenty pairs.
5. Rebuild and inspect both editions and the archive. Detailed reading records and topic dossiers belong in the private directory described below.

Block formulas use `$$` on separate lines and render with bundled KaTeX. Their source remains readable without JavaScript. Interactive examples use `{{widget:name}}` and paired files in `templates/`. Keep their assumptions and initial values visible; controls that need JavaScript are hidden when it is disabled.

## Writing and dates

Explain mechanisms, assumptions, derivations, and tradeoffs directly. Familiar LLM concepts need only brief context; avoid presenting them as discoveries. Do not open sections with stock author commentary such as “When I think about,” “I care about,” or “我更关心.” Describe an experiment proposal as a proposal and reported measurements as the cited authors' results. Keep the technical argument, equations, citations, and evidence limits aligned across languages.

Use ordinary technical-blog language. Name the mechanism or comparison in headings, and avoid slogans, repeated abstract metaphors, and forced first-person framing. In Chinese, keep established technical terms such as rollout, KV cache, and policy lag, but use natural Chinese for ordinary words rather than mixing languages for effect. Check descriptions and interactive captions as well as article bodies.

`date` determines the archive chronology. These twenty articles use the dates of relevant technical events, with a localized `date_event` and bibliographic `date_source`. The header labels this “Topic date / 主题日期,” and archive dates identify the event on hover. They are not claims about when an article was originally written or deployed. The supporting date evidence is retained privately.

Optional `updated` records the latest revision and defaults to `date`; both use `YYYY-MM-DD`. The builder rejects revisions earlier than the topic date and mismatched edition dates or date sources. Headers show “Updated / 更新” when the dates differ. Current topic dates span 18 January 2024 to 6 November 2026; this prose revision is dated 4 December 2026 (UTC+8) and retains the existing technical sources. RSS announces the current revision. Structured data omits `datePublished` for event-dated articles; `dateModified` and sitemap `lastmod` use `updated`. For future articles with an actual publication date, omit both event fields.

## Homepage and shared style

`../index.html` retains the original biography, personal note, 38 news items, 56 publications, 14 talks, two academic-service entries, links, badges, and publication controls. The Scholar citation count is 1820. The Main Page view shows this original content; Blog shows the full archive in its place. Publications and About return to their original homepage anchors.

`../assets/navigation.css` is shared by the homepage and article pages. `../assets/home-polish.css` contains the homepage's small visual refinements. `../assets/page-views.css` switches views using fragment targets and scopes the archive layout to its own containers. `../assets/page-views.js` updates navigation, language, and filters without a page reload. Article pages load the homepage's `../stylesheet.css`, their existing base styles in `../assets/site.css` and `assets/blog.css`, and the matching layout in `assets/notebook.css`. The homepage does not load article scripts or widget styles.

The blog builder updates only the bounded `BLOG ARCHIVE START` / `BLOG ARCHIVE END` region of `../index.html`; keep both markers. All original homepage markup outside this region is maintained independently. The two archive views precede the `#home` container so that fragment navigation also works without JavaScript. Article navigation and back links return to the corresponding view at the root URL.

Article pages contain the title, author/date, contents, mechanism diagram, body, references, and neighboring posts. They omit the former promotional masthead, reading-time labels, thesis boxes, source-count labels, and internal research links.

## Private reading records

Reading desk and Research trail are local documents in `../shalfun-blog-private` relative to the repository root, outside the served site and outside this Git repository. The directory also contains full source records, topic dossiers, access notes, collection logs, and validation reports. Its filesystem permissions restrict access to the owning account.

The public `content/sources.json` contains bibliographic fields only. Article references continue to link to original papers and code. Neither the detailed notes nor their old HTML pages are generated under `blog/`; removing navigation links alone would not make them private.

When the private records are available, regenerate their standalone local reader with:

```bash
python scripts/build-private-blog.py
```

Open the resulting sibling `shalfun-blog-private/index.zh.html` directly as a local file. It needs no server or remote assets. Keep that output outside the public directory.

After a research pass, optional maintenance updates the private corpus and exports the public bibliography:

```bash
python -m pip install -r requirements-research.txt
python scripts/build-research.py --cache /path/to/private-research-cache
python scripts/build-blog.py
python scripts/build-private-blog.py
```

The original 235 detailed source records preserve their reading scope, retrieval data, and evidence limits. The separate reading log distinguishes discovery and extraction from actual reading. Third-party full texts remain in a separate private cache.

## Interactive cost examples

The calculators use explicit hypothetical inputs, not hardware measurements. Arithmetic is isolated in `assets/compute-models.js`, `assets/rl-systems-model.js`, and `assets/infra-model.js`; the corresponding widget files update localized controls. The standalone `resources/gpu_budget.py` CLI applies serving demand, platform reserve, compute, and model-state constraints before estimating training size.

With a current Node.js release (18 or newer), optional arithmetic checks write their reports outside the public site:

```bash
python scripts/check-compute.py --report ../shalfun-blog-private/validation/compute-extension-arithmetic.json
node scripts/check-rl-systems.cjs --report ../shalfun-blog-private/validation/rl-framework-arithmetic.json
node scripts/check-infra.cjs --report ../shalfun-blog-private/validation/deepseek-infra-arithmetic.json
```

The supplied Chinese RL companion is `resources/agentic-rl-tutorial.pdf`. Its original numerical checks are not a claim that the blog work reran its training code. KaTeX's license is in `assets/katex/LICENSE`.

# shalfun.github.io

Xiaofan Li's academic homepage, project pages, and bilingual blog.

- Homepage: `index.html`
- Blog: `index.html#blog` (English), `index.html#blog-zh` (中文)
- Build and editing instructions: [blog/README.md](blog/README.md)

Main Page and Blog share the same document and URL path. The upper-left navigation switches between the original homepage and the complete twenty-post archive, using the same type and colors. Individual articles have their own URLs and English/Chinese editions. Old archive URLs redirect to the Blog view.

Preview from this directory:

```bash
python -m http.server 8088 --bind 0.0.0.0
```

Open `http://localhost:8088/` and use the Main Page / Blog navigation, or open `http://localhost:8088/#blog` directly. For a remote workspace, use the Codex preview or forward port 8088.

Reading desk, Research trail, detailed source records, and validation logs are stored outside this repository in the sibling `shalfun-blog-private` directory. The public blog includes ordinary article references. Its build does not require the private records.

The original project pages and Scholar citation updater remain independent of the blog build.

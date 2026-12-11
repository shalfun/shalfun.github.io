#!/usr/bin/env python3
"""Fetch a public research corpus. Extraction and reading are separate stages.

Snapshots stay in --cache, outside GitHub Pages. No credentials, paywall bypass,
or browser automation is used. Search snippets are discovery evidence only.
"""
from __future__ import annotations
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import gzip
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.parse import parse_qs, quote, urlparse, urlunparse

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT.parent / 'shalfun-blog-private' / 'research'
HEADERS = ['-A', 'Mozilla/5.0 (compatible; ResearchNotes/1.0; public academic reading)']
locks = {}
lock_guard = threading.Lock()
last_request = {}


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def canonical(url):
    p = urlparse(url)
    if p.scheme not in ('https', 'http'):
        raise ValueError('Only public HTTP(S) sources are supported')
    return urlunparse((p.scheme, p.netloc.lower(), p.path, p.params, p.query, ''))


def public_record(record):
    result = dict(record)
    p = urlparse(result.get('resolved_url', ''))
    if {key.lower() for key in parse_qs(p.query)} & {'x-amz-signature', 'signature', 'x-goog-signature', 'key-pair-id'}:
        result['resolved_url'] = urlunparse(p._replace(query='', fragment=''))
    return result


def retrieve(url, output):
    host = urlparse(url).netloc
    with lock_guard:
        host_lock = locks.setdefault(host, threading.Lock())
    # At most one request per host at a time, separated by one second.
    with host_lock:
        time.sleep(max(0, last_request.get(host, 0) + 1 - time.monotonic()))
        cmd = ['curl', '--compressed', '-4', '-L', '--max-redirs', '5', '--connect-timeout', '7',
               '--max-time', '35', '--max-filesize', '45000000', '-sS', *HEADERS,
               '-o', str(output), '-w', '%{http_code}\t%{url_effective}\t%{content_type}', url]
        result = subprocess.run(cmd, capture_output=True, text=True)
        last_request[host] = time.monotonic()
    bits = result.stdout.split('\t')
    return {'status': bits[0] if bits else '000', 'resolved_url': bits[1] if len(bits) > 1 else url,
            'content_type': bits[2] if len(bits) > 2 else '', 'transport_error': result.stderr[:240] if result.returncode else ''}


def decode_search_url(url):
    p = urlparse(url)
    encoded = parse_qs(p.query).get('u', [''])[0]
    if p.netloc.endswith('bing.com') and encoded.startswith('a1'):
        try:
            return base64.urlsafe_b64decode(encoded[2:] + '===').decode()
        except (ValueError, UnicodeError):
            pass
    return url


def search_one(job, cache):
    ident = hashlib.sha256(job['query'].encode()).hexdigest()[:16]
    meta_path = cache / 'search' / (ident + '.json')
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    raw_path = cache / 'search' / (ident + '.html')
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    url = 'https://www.bing.com/search?q=' + quote(job['query']) + '&count=10'
    info = retrieve(url, raw_path)
    record = {**job, 'searched_at': utcnow(), 'search_url': url, **info, 'results': []}
    if info['status'] == '200':
        soup = BeautifulSoup(raw_path.read_bytes(), 'html.parser')
        for block in soup.select('li.b_algo'):
            anchor = block.select_one('h2 a')
            if not anchor:
                continue
            link = decode_search_url(anchor.get('href', ''))
            if not link.startswith(('https://', 'http://')):
                continue
            snippet = block.select_one('.b_caption p')
            record['results'].append({'title': anchor.get_text(' ', strip=True), 'url': canonical(link),
                                      'snippet': snippet.get_text(' ', strip=True) if snippet else ''})
    write_json(meta_path, record)
    print('SEARCH', job['topic'], len(record['results']), job['query'], flush=True)
    return record


def extract(raw, content_type, path):
    if raw.startswith(b'\x1f\x8b'):
        raw = gzip.decompress(raw)
    if raw.startswith(b'%PDF'):
        from pypdf import PdfReader
        reader = PdfReader(path)
        text = '\n'.join(f'[Page {i + 1}]\n' + (p.extract_text() or '') for i, p in enumerate(reader.pages))
        return str((reader.metadata or {}).get('/Title', '')), text, [], 'pdf'
    decoded = raw.decode('utf-8', 'replace')
    if 'json' in content_type:
        try:
            data = json.loads(decoded)
        except ValueError:
            data = None
        if isinstance(data, dict) and data.get('type') == 'file' and data.get('encoding') == 'base64':
            text = base64.b64decode(data['content']).decode('utf-8', 'replace')
            return data.get('name', ''), text, [], 'github-content'
    if '<html' not in decoded[:10000].lower() and '<!doctype' not in decoded[:1000].lower():
        return '', decoded, [], 'text'
    soup = BeautifulSoup(decoded, 'html.parser')
    title = soup.title.get_text(' ', strip=True) if soup.title else ''
    dates = []
    for m in soup.select('meta[content]'):
        field = m.get('property') or m.get('name') or m.get('itemprop', '')
        if field.lower() in ('article:published_time', 'article:modified_time', 'citation_date', 'citation_publication_date', 'date', 'datepublished', 'dc.date'):
            dates.append({'field': field, 'value': m['content']})
    for stamp in soup.select('time[datetime]')[:8]:
        dates.append({'field': 'time', 'value': stamp['datetime']})
    for script in soup.select('script[type="application/ld+json"]'):
        for field, value in re.findall(r'"(datePublished|dateModified)"\s*:\s*"([^"]+)"', script.get_text()):
            dates.append({'field': field, 'value': value})
    for node in soup.select('script,style,nav,footer,noscript,svg'):
        node.decompose()
    candidates = soup.select('main,article')
    main = max(candidates, key=lambda n: len(n.get_text())) if candidates else soup.body or soup
    text = main.get_text('\n', strip=True)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return title, text, dates, 'html'


def fetch_one(item, cache):
    url = canonical(item['url'])
    ident = hashlib.sha256(url.encode()).hexdigest()[:20]
    meta_path = cache / 'documents' / (ident + '.json')
    if meta_path.exists():
        previous = json.loads(meta_path.read_text())
        # Reuse successful snapshots; failures stay visible and are not hammered.
        previous.update(topics=sorted(set(previous.get('topics', []) + item.get('topics', []))),
                        discovered_by=sorted(set(previous.get('discovered_by', []) + item.get('discovered_by', []))))
        if not previous.get('index_date') and item.get('index_date'):
            previous['index_date'] = item['index_date']
        write_json(meta_path, previous)
        return previous
    raw_path = cache / 'documents' / (ident + '.raw')
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    info = retrieve(url, raw_path)
    record = {**item, 'id': ident, 'url': url, 'accessed_at': utcnow(), **info}
    if raw_path.exists():
        raw = raw_path.read_bytes()
        record.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    else:
        raw = b''
    if info['status'] == '200':
        try:
            title, text, dates, fmt = extract(raw, info['content_type'], raw_path)
            record.update(title=title or item.get('title', ''), text_chars=len(text), extracted_dates=dates, format=fmt,
                          text_sha256=hashlib.sha256(text.encode()).hexdigest())
            (cache / 'documents' / (ident + '.txt')).write_text(text)
            # A candidate only. Manual review is recorded separately in readings.json.
            blocked = bool(re.search(r'^(?:Access Denied|Just a moment|Verify you are human|Forbidden)', title, re.I))
            record['extraction'] = 'substantive-candidate' if len(text) >= 1800 and not blocked else 'short-or-gated'
        except Exception as e:
            record.update(extraction='failed', extraction_error=str(e)[:240])
    else:
        record['extraction'] = 'http-failure'
    write_json(meta_path, record)
    print('FETCH', record['status'], record.get('text_chars', 0), url, flush=True)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['search', 'fetch'])
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--cache', required=True, type=Path)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    items = json.loads(args.input.read_text())
    function = search_one if args.action == 'search' else fetch_one
    records = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, args.workers))) as pool:
        pending = {pool.submit(function, item, args.cache): i for i, item in enumerate(items)}
        for future in as_completed(pending):
            i = pending[future]
            try:
                records.append((i, future.result()))
            except Exception as e:
                records.append((i, {**items[i], 'error': str(e)[:250]}))
                print('ERROR', i, str(e)[:250], flush=True)
    public_records = [public_record(record) for _, record in sorted(records)]
    if args.action == 'search':
        # Preserve raw discovery in the private cache; the public index is metadata only.
        public_records = [{**record, 'results': [{k: v for k, v in result.items() if k != 'snippet'}
                                               for result in record.get('results', [])]}
                          for record in public_records]
    write_json(args.output, public_records)
    print(f'Saved {len(records)} records to {args.output}', flush=True)


if __name__ == '__main__':
    main()

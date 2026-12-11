#!/usr/bin/env python3
"""Maintain the owner's local research records and the public bibliography.

The website build does not need the private cache; this command is only used
after an editorial research pass. Fetching alone never marks a source as read.
"""
import argparse
from collections import Counter
from datetime import datetime
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlparse, urlunparse

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT.parent / 'shalfun-blog-private'
RESEARCH = PRIVATE / 'research'


def public_url(url):
    """Keep stable locations, not temporary signed-download query strings."""
    p = urlparse(url)
    keys = {k.lower() for k in parse_qs(p.query)}
    if keys & {'x-amz-signature', 'signature', 'x-goog-signature', 'key-pair-id'}:
        return urlunparse(p._replace(query='', fragment=''))
    return url


def date_of(record, overrides=None):
    if overrides and record['id'] in overrides:
        override = overrides[record['id']]
        datetime.fromisoformat(override['date'])
        return override['date'], override['basis']
    dates = record.get('extracted_dates', [])
    for field in ('article:published_time', 'datePublished', 'citation_publication_date', 'citation_date', 'date', 'dc.date'):
        for date in dates:
            if date['field'] == field and re.match(r'^\d{4}[-/]\d{1,2}[-/]\d{1,2}', date['value']):
                return date['value'][:10].replace('/', '-'), field
    value = record.get('index_date', '')
    if value:
        try:
            date = datetime.fromisoformat(value.replace('Z', '+00:00')) if value[:4].isdigit() else parsedate_to_datetime(value)
            return date.date().isoformat(), 'publisher feed / arXiv metadata'
        except ValueError:
            pass
    path = urlparse(record['url']).path
    match = re.search(r'/(20\d\d)-(\d\d)-(\d\d)-', path)
    if match:
        return '-'.join(match.groups()), 'dated publisher URL'
    # First time element is accepted only when the fetched title/intro confirms it.
    for date in dates:
        if date['field'] == 'time' and re.match(r'^20\d\d-\d\d-\d\d', date['value']):
            return date['value'][:10], 'first publisher time element; verify before citing'
    return None, 'publication date not established'


def document_key(record):
    p = urlparse(public_url(record.get('article_url') or record.get('resolved_url') or record['url']))
    if p.netloc.endswith('arxiv.org'):
        match = re.search(r'(\d{4}\.\d{4,5})(?:v\d+)?', p.path)
        if match:
            return 'arxiv:' + match[1]
    host = p.netloc.removeprefix('www.')
    path = p.path.rstrip('/')
    if host == 'anthropic.com':
        path = path.replace('/engineering/', '/research/')
    return host + path + ('?' + p.query if p.query else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    args = parser.parse_args()
    records = [json.loads(p.read_text()) for p in sorted((args.cache / 'documents').glob('*.json'))]
    candidates = [r for r in records if r.get('role') in ('article', 'paper')]
    notes = json.loads((RESEARCH / 'readings.json').read_text())
    screening = json.loads((RESEARCH / 'screening.json').read_text())
    excluded = screening.get('excluded', {})
    topic_overrides = screening.get('topic_overrides', {})
    date_overrides = screening.get('publication_dates', {})
    # PDF and HTML snapshots of the same paper can carry different metadata.
    # Keep a publisher-established date even when the readable copy lacks it.
    known_dates = {}
    for record in records:
        date, basis = date_of(record, date_overrides)
        if date:
            known_dates.setdefault(document_key(record), (date, basis, record['url']))

    def document_date(record):
        date, basis = date_of(record, date_overrides)
        if not date and document_key(record) in known_dates:
            date, original_basis, origin = known_dates[document_key(record)]
            basis = original_basis + '; same document metadata: ' + origin
        return date, basis

    sources_path = PRIVATE / 'content/sources.json'
    sources = json.loads(sources_path.read_text())
    reviewed = {}
    for note in notes:
        matches = [r for r in candidates if note['match'] in r['url'] and r['status'] == '200']
        if not matches:
            raise ValueError('Reading has no retrieved source: ' + note['id'])
        match = max(matches, key=lambda r: r.get('text_chars', 0))
        if match['id'] in excluded:
            raise ValueError('A cited reading is excluded by the corpus screen: ' + note['id'])
        if match.get('text_chars', 0) < 1000:
            raise ValueError('Reading must have substantive text: ' + note['id'])
        date, basis = document_date(match)
        if note.get('publication_date'):
            datetime.fromisoformat(note['publication_date'])
            date, basis = note['publication_date'], note['date_basis']
        year = date[:4] if date else note.get('year', 'Date not established')
        pair = lambda name: dict(zip(('en', 'zh'), note[name]))
        source = dict(title=note.get('title') or match['title'].split(' | ')[0], url=note.get('url') or match['url'], year=year,
                      family=note.get('family', 'Recent engineering & independent research'),
                      kind=pair('kind'), scope=pair('scope'), insight=pair('insight'), note=pair('boundary'),
                      accessed=match['accessed_at'][:10], topics=note['topics'], research_id=match['id'],
                      publication_date=date, date_basis=basis,
                      retrieval=dict(requested_url=match['url'], resolved_url=public_url(match['resolved_url']),
                                     status=match['status'], sha256=match['sha256'], bytes=match['bytes'],
                                     text_chars=match['text_chars']))
        sources[note['id']] = source
        reviewed.setdefault(document_key(match), []).append(note['id'])
    sources_path.write_text(json.dumps(sources, ensure_ascii=False, indent=2) + '\n')
    fields = ('title', 'url', 'year', 'publication_date')
    bibliography = {key: {field: source[field] for field in fields if field in source}
                    for key, source in sources.items()}
    (ROOT / 'blog/content/sources.json').write_text(
        json.dumps(bibliography, ensure_ascii=False, indent=2) + '\n')

    merged = {}
    for record in candidates:
        key = document_key(record)
        text_path = args.cache / 'documents' / (record['id'] + '.txt')
        text = text_path.read_text() if text_path.exists() else ''
        partial = bool(re.search(r'This post is for paid subscribers|Subscribe to continue reading|Subscribe to keep reading|Sign in to read', text, re.I))
        date, basis = document_date(record)
        extracted = record.get('extraction') == 'substantive-candidate'
        readings = reviewed.get(key, [])
        assigned = set(topic_overrides.get(record['id'], record.get('topics', [])))
        for source_id in readings:
            assigned.update(sources[source_id]['topics'])
        row = dict(id=record['id'], document_key=key, url=record['url'],
                   resolved_url=public_url(record.get('resolved_url') or record['url']), title=record.get('title', ''),
                   platform=urlparse(record['url']).netloc.removeprefix('www.'),
                   role=record['role'], topics=sorted(assigned),
                   accessed_at=record.get('accessed_at'), publication_date=date, date_basis=basis,
                   status=record['status'], extraction=record.get('extraction'),
                   access_scope='public-preview' if partial else 'retrieved-text' if extracted else 'unavailable-or-short',
                   text_chars=record.get('text_chars', 0), sha256=record.get('sha256'),
                   text_sha256=record.get('text_sha256'), reading_ids=readings,
                   excluded_reason=excluded.get(record['id']))
        if key in merged:
            previous = merged[key]
            row['topics'] = sorted(set(previous['topics'] + row['topics']))
            if previous['text_chars'] > row['text_chars']:
                previous['topics'] = row['topics']
                continue
        merged[key] = row
    corpus = sorted(merged.values(), key=lambda r: r['document_key'])
    (RESEARCH / 'corpus.json').write_text(json.dumps(corpus, ensure_ascii=False, indent=2) + '\n')
    topics = json.loads((RESEARCH / 'topic-rules.json').read_text())
    summary = {}
    for topic in topics:
        rows = [r for r in corpus if topic in r['topics'] and not r['excluded_reason']]
        successful = [r for r in rows if r['access_scope'] == 'retrieved-text']
        summary[topic] = dict(candidates=len(rows), retrieved=len(successful),
                             recent_2026=sum(bool(r['publication_date'] and r['publication_date'].startswith('2026')) for r in successful),
                             platforms=sorted(set(r['platform'] for r in successful)),
                             readings=[n['id'] for n in notes if topic in n['topics']])
    (RESEARCH / 'topics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    counts = Counter(r['access_scope'] for r in corpus if not r['excluded_reason'])
    print(json.dumps(dict(unique_candidates=len(corpus), excluded=sum(bool(r['excluded_reason']) for r in corpus),
                          retained_access=dict(counts), curated_new=len(notes), total_sources=len(sources)), indent=2))


if __name__ == '__main__':
    main()

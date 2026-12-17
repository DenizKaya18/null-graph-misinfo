"""PHEME-9 (all-rnr-annotated-threads) parser -> parsed_threads.pkl.

An exact copy of the parser used in the original PHEME graph-classification notebook (logic unchanged); E9 / E13,
null_validation and export_splits read its output. Pickle content: (threads, label_counts); every thread is
{thread_id, event, label, source_tweet, reaction_tweets, structure_edges}. Labels: non-rumour, true-rumour,
false-rumour, unverified-rumour; rumours with an invalid annotation combination are skipped.
Expected total: 6425 threads.

Usage:
    python -m src.data.pheme_parse <all-rnr-annotated-threads dir> --out data/parsed_threads.pkl
"""

import argparse
import json as jsonlib
import pickle
from collections import defaultdict
from pathlib import Path

LABELS = ['non-rumour', 'true-rumour', 'false-rumour', 'unverified-rumour']
LABEL2IDX = {l: i for i, l in enumerate(LABELS)}


def veracity_label(annotation):
    """annotation.json content -> one of the 4 classes, or None (invalid).
    For some events (e.g. ebola-essien) annotation.json only lists the positive / relevant
    fields - a missing 'misinformation' or 'true' field means 0, not None (missing / invalid)."""
    mis = str(annotation.get('misinformation', 0))
    tru = str(annotation.get('true', 0))
    if mis == '0' and tru == '1':
        return 'true-rumour'
    if mis == '1' and tru == '0':
        return 'false-rumour'
    if mis == '0' and tru == '0':
        return 'unverified-rumour'
    return None


def flatten_structure(node, parent_id=None, edges=None):
    if edges is None:
        edges = []
    if isinstance(node, dict):
        for tweet_id, children in node.items():
            if parent_id is not None:
                edges.append((parent_id, tweet_id))
            flatten_structure(children, tweet_id, edges)
    elif isinstance(node, list):
        pass
    return edges


def load_json(path):
    with open(path, 'rb') as f:
        raw = f.read()
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        text = raw.decode('utf-8', errors='replace')
    return jsonlib.loads(text, strict=False)


def real_json_files(directory):
    """The PHEME archive was zipped on a Mac - next to every real file there is an
    '._<name>.json' AppleDouble metadata file - these are filtered out."""
    return sorted(p for p in directory.glob('*.json') if not p.name.startswith('._'))


def load_thread(thread_dir, event, is_rumour):
    thread_id = thread_dir.name

    source_files = real_json_files(thread_dir / 'source-tweets')
    if not source_files:
        return None, 'no_source_tweets'
    try:
        source_tweet = load_json(source_files[0])
    except (jsonlib.JSONDecodeError, OSError):
        return None, 'bad_source_json'

    reaction_tweets = []
    reactions_dir = thread_dir / 'reactions'
    if reactions_dir.is_dir():
        for rf in real_json_files(reactions_dir):
            try:
                reaction_tweets.append(load_json(rf))
            except (jsonlib.JSONDecodeError, OSError):
                continue

    structure_edges = []
    structure_path = thread_dir / 'structure.json'
    if structure_path.exists():
        try:
            structure_edges = flatten_structure(load_json(structure_path))
        except (jsonlib.JSONDecodeError, OSError):
            structure_edges = []

    if is_rumour:
        annotation_path = thread_dir / 'annotation.json'
        if not annotation_path.exists():
            return None, 'no_annotation'
        try:
            label = veracity_label(load_json(annotation_path))
        except (jsonlib.JSONDecodeError, OSError):
            return None, 'bad_annotation_json'
        if label is None:
            return None, 'invalid_label_combo'
    else:
        label = 'non-rumour'

    record = {
        'thread_id': thread_id,
        'event': event,
        'label': label,
        'source_tweet': source_tweet,
        'reaction_tweets': reaction_tweets,
        'structure_edges': structure_edges,
    }
    return record, None


def parse_pheme(root_dir, max_per_event=None):
    threads = []
    label_counts = defaultdict(int)
    skip_reasons = defaultdict(int)
    per_event_seen = defaultdict(int)
    per_event_kept = defaultdict(int)
    event_dirs = sorted(p for p in Path(root_dir).iterdir() if p.is_dir())

    print(f'{len(event_dirs)} event directories found: {[e.name for e in event_dirs]}')

    for event_dir in event_dirs:
        event = event_dir.name.replace('-all-rnr-threads', '')
        for split_name, is_rumour in [('rumours', True), ('non-rumours', False)]:
            split_dir = event_dir / split_name
            if not split_dir.is_dir():
                print(f'  WARNING: {split_dir} not found (event={event}, split={split_name})')
                continue
            thread_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
            if max_per_event is not None:
                thread_dirs = thread_dirs[:max_per_event]
            per_event_seen[event] += len(thread_dirs)
            for thread_dir in thread_dirs:
                record, reason = load_thread(thread_dir, event, is_rumour)
                if record is None:
                    skip_reasons[reason] += 1
                    continue
                threads.append(record)
                label_counts[record['label']] += 1
                per_event_kept[event] += 1

    print('\nThread directories found / kept per event:')
    for event in sorted(per_event_seen):
        print(f'  {event}: seen={per_event_seen[event]}, kept={per_event_kept.get(event, 0)}')

    if skip_reasons:
        print('\nReasons for skipped threads:')
        for reason, count in sorted(skip_reasons.items(), key=lambda x: -x[1]):
            print(f'  {reason}: {count}')

    return threads, label_counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root_dir', help='all-rnr-annotated-threads directory (containing the event directories)')
    ap.add_argument('--out', required=True, help='output pickle (parsed_threads.pkl)')
    args = ap.parse_args()

    threads, label_counts = parse_pheme(args.root_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump((threads, label_counts), f)
    print(f'\nTotal threads: {len(threads)} (expected: 6425) -> {out}')
    for l in LABELS:
        print(f'  {l}: {label_counts.get(l, 0)}')


if __name__ == '__main__':
    main()

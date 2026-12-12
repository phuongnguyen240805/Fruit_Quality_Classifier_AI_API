"""Audit a human-reviewed manifest before training. No automatic relabeling."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

FRUITS = ('apple', 'banana', 'orange', 'mango', 'dragon_fruit')
FIELDS = ('path', 'fruit_type', 'quality_label', 'source', 'group_id', 'split')


def read_manifest(path):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError('Required columns: ' + ', '.join(FIELDS))
        rows = list(reader)
    for row in rows:
        row['absolute_path'] = str((path.parent / row['path']).resolve())
    return rows


def audit(rows, require_splits=True, require_all=True):
    errors, counts = [], Counter()
    hashes, groups = {}, {}
    for index, row in enumerate(rows, 2):
        prefix = f'Row {index}: '
        if row['fruit_type'] not in FRUITS or row['quality_label'] not in ('fresh', 'rotten'):
            errors.append(prefix + 'invalid label')
            continue
        if not row['source'].strip() or not row['group_id'].strip():
            errors.append(prefix + 'source and group_id are required')
        split = row['split']
        if require_splits and split not in ('train', 'val', 'test'):
            errors.append(prefix + 'split must be train, val or test')
        path = Path(row['absolute_path'])
        if not path.is_file():
            errors.append(prefix + 'missing image: ' + row['path'])
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        labels = (row['fruit_type'], row['quality_label'])
        if digest in hashes:
            errors.append(prefix + 'duplicate image bytes; remove duplicate before splitting')
        hashes[digest] = labels
        group = row['group_id']
        group_value = (split, row['fruit_type'])
        if group in groups and groups[group] != group_value:
            errors.append(prefix + 'group crosses splits or fruit types')
        groups[group] = group_value
        counts[(split, *labels)] += 1
    if require_all:
        for split in (('train', 'val', 'test') if require_splits else ('',)):
            for fruit in FRUITS:
                for quality in ('fresh', 'rotten'):
                    if not counts[(split, fruit, quality)]:
                        errors.append(f'Missing {split or "unsplit"}/{fruit}/{quality}')
    return {'images': len(rows), 'counts': {'/'.join(key): value for key, value in sorted(counts.items())},
            'errors': errors, 'ready': not errors}


def assign_splits(rows, seed=42):
    # Keep all views of one physical fruit/session together. Exact duplicates must
    # have been removed first. Require validation of coverage after this split.
    groups = defaultdict(list)
    for row in rows:
        groups[row['group_id']].append(row)
    strata = defaultdict(list)
    for group, members in groups.items():
        fruits = {row['fruit_type'] for row in members}
        if len(fruits) != 1:
            raise ValueError('A group may contain only one fruit type')
        qualities = tuple(sorted({row['quality_label'] for row in members}))
        strata[(members[0]['fruit_type'], qualities)].append(group)
    rng = random.Random(seed)
    for keys in strata.values():
        rng.shuffle(keys)
        # Allocate by image count rather than group count. Large near-duplicate
        # groups stay intact and otherwise distort the intended 70/15/15 split.
        keys.sort(key=lambda key: -len(groups[key]))
        if len(keys) < 3:
            for group in keys:
                for row in groups[group]:
                    row['split'] = 'train'
            continue
        total = sum(len(groups[key]) for key in keys)
        targets = {'train': total * .7, 'val': total * .15, 'test': total * .15}
        allocated = {key: 0 for key in targets}
        for group in keys:
            size = len(groups[group])
            def benefit(split):
                target = targets[split]
                before = target - allocated[split]
                return (before ** 2 - (before - size) ** 2) / max(target, 1)
            split = max(targets, key=benefit)
            allocated[split] += size
            for row in groups[group]:
                row['split'] = split
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest')
    parser.add_argument('--split', action='store_true', help='Write a grouped split to a NEW output file')
    parser.add_argument('--output')
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    if args.split:
        if not args.output or Path(args.output).exists():
            parser.error('--output must name a new file')
        if any(row['split'] for row in rows):
            parser.error('Refusing to reshuffle an existing experiment split')
        report = audit(rows, require_splits=False)
        if not report['ready']:
            print(json.dumps(report, indent=2))
            raise SystemExit(1)
        assign_splits(rows)
        report = audit(rows)
        if not report['ready']:
            print(json.dumps(report, indent=2))
            raise SystemExit(1)
        output = Path(args.output).resolve()
        with output.open('w', encoding='utf-8', newline='') as stream:
            output_fields = [*FIELDS, *[key for key in rows[0] if key not in (*FIELDS, 'absolute_path')]]
            writer = csv.DictWriter(stream, fieldnames=output_fields)
            writer.writeheader()
            for row in rows:
                # Preserve resolution even when the output is in another folder.
                item = {key: row[key] for key in output_fields}
                item['path'] = row['absolute_path']
                writer.writerow(item)
    print(json.dumps(audit(rows), indent=2))
    raise SystemExit(0 if audit(rows)['ready'] else 1)


if __name__ == '__main__':
    main()

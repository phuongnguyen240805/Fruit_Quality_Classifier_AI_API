"""Create a deduplicated candidate manifest and contact sheets for group review.

Perceptual clusters are only suggestions. They do NOT prove physical-fruit identity.
Training rejects provisional groups unless the experiment explicitly opts in.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from training.manifest import FIELDS, FRUITS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_hash(image):
    gray = image.convert('L').resize((9, 8))
    values = list(gray.getdata())
    result = 0
    for y in range(8):
        for x in range(8):
            result = (result << 1) | (values[y * 9 + x] > values[y * 9 + x + 1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', default='datasets')
    args = parser.parse_args()
    root = Path(args.datasets).resolve()
    output = root / 'candidate-manifest.csv'
    if output.exists():
        parser.error('Candidate manifest already exists; retain its review history or choose a new datasets folder')
    with (root / 'public-candidates.csv').open(encoding='utf-8-sig') as stream:
        candidates = list(csv.DictReader(stream))
    for row in candidates:
        row['path'] = str((root / row['path']).resolve())
    # Join old type and quality labels by file content, not ambiguous filenames.
    labels = {}
    repo = Path(__file__).resolve().parents[1]
    for folder, quality in [('fresh', 'fresh'), ('Rotten', 'rotten')]:
        for path in (repo / 'data/quality' / folder).glob('*'):
            key = digest(path)
            labels.setdefault(key, set()).add(quality)
    for fruit in FRUITS[:3]:
        for path in (repo / 'data/Fruit_category' / fruit).glob('*'):
            quality = labels.get(digest(path), set())
            if len(quality) == 1:
                candidates.append({'path': str(path), 'fruit_type': fruit, 'quality_label': next(iter(quality)),
                                   'source': 'user-repository-legacy', 'original_label': fruit})
    seen, groups, rows, rejected = {}, {}, [], []
    sheet_items = {}
    for row in sorted(candidates, key=lambda value: value['path']):
        path = Path(row['path'])
        key = digest(path)
        label = (row['fruit_type'], row['quality_label'])
        if key in seen:
            rejected.append({'path': str(path), 'reason': 'exact_duplicate' if seen[key] == label else 'conflicting_label'})
            continue
        try:
            with Image.open(path) as source:
                source.load()
                image = ImageOps.exif_transpose(source).convert('RGB')
                hashes = [image_hash(image.rotate(angle, expand=True)) for angle in (0, 90, 180, 270)]
                category = (row['source'], row['fruit_type'])
                clusters = groups.setdefault(category, [])
                # Conservative transitive matching: every member contributes its
                # hashes so a chain of near duplicates remains in the same group.
                matches = [cluster for cluster in clusters if any((a ^ b).bit_count() <= 4 for a in hashes for b in cluster['hashes'])]
                if matches:
                    group = matches[0]
                    for other in matches[1:]:
                        group['hashes'].extend(other['hashes'])
                        for prior in rows:
                            if prior['group_id'] == other['id']:
                                prior['group_id'] = group['id']
                        clusters.remove(other)
                    group['hashes'].extend(hashes)
                else:
                    group = {'id': f'{row["fruit_type"]}-{key[:16]}', 'hashes': hashes}
                    clusters.append(group)
                preview = ImageOps.contain(image, (140, 115))
                sheet_items.setdefault(label, []).append((preview, path.name, group['id']))
        except (OSError, ValueError) as error:
            rejected.append({'path': str(path), 'reason': 'unreadable:' + str(error)})
            continue
        seen[key] = label
        rows.append({**{field: row.get(field, '') for field in FIELDS}, 'group_id': group['id'], 'split': '',
                     'group_method': 'perceptual_candidate', 'sha256': key})
    fields = [*FIELDS, 'group_method', 'sha256']
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({**row, 'path': os.path.relpath(row['path'], root).replace('\\', '/')} for row in rows)
    previews = root / 'previews'
    previews.mkdir(exist_ok=True)
    for (fruit, quality), entries in sheet_items.items():
        # Evenly sample the sorted source list instead of adjacent frames only.
        selected = entries[::max(1, len(entries) // 24)][:24]
        sheet = Image.new('RGB', (900, 600), 'white')
        draw = ImageDraw.Draw(sheet)
        for index, (image, name, group) in enumerate(selected):
            x, y = (index % 6) * 150, (index // 6) * 150
            sheet.paste(image, (x, y))
            draw.text((x, y + 116), name[:22], fill='black')
            draw.text((x, y + 130), group[-8:], fill='black')
        sheet.save(previews / f'{fruit}-{quality}.jpg')
    report = {'images': len(rows), 'by_class': dict(Counter(f'{r["fruit_type"]}/{r["quality_label"]}' for r in rows)),
              'groups': len({r['group_id'] for r in rows}), 'rejected': rejected,
              'group_limitation': 'Perceptual clusters are provisional, not verified physical fruit/session IDs. Review before independent evaluation.'}
    (root / 'curation-report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'rejected'}, indent=2))


if __name__ == '__main__':
    main()

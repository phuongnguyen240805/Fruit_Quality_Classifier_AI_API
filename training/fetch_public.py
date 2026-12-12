"""Download only verified original public fruit datasets; retain attribution/checksums."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import time
import threading

import requests

_local = threading.local()

SOURCES = [
    {'id': '6ps7gtp2wg', 'version': 1, 'folder': '2539cae0-aadd-46a7-b856-f8602c02eda8', 'name': 'mango-fresh', 'fruit': 'mango', 'label': 'fresh'},
    {'id': '6ps7gtp2wg', 'version': 1, 'folder': '784c00a2-474a-4b2d-8887-907fa3027f6f', 'name': 'mango-spoiled', 'fruit': 'mango', 'label': 'rotten'},
    {'id': 'kpsywfwkrf', 'version': 1, 'folder': '17f98091-2a23-48f4-980f-3dc3797f4248', 'name': 'dragon-fresh', 'fruit': 'dragon_fruit', 'label': 'fresh'},
    {'id': 'kpsywfwkrf', 'version': 1, 'folder': 'ca534ab6-8cc7-483a-b931-7c56f079789e', 'name': 'dragon-blackrot', 'fruit': 'dragon_fruit', 'label': 'rotten'},
]


def get(url):
    if not hasattr(_local, 'session'):
        _local.session = requests.Session()
        _local.session.headers.update({'User-Agent': 'FruitQualityResearch/1.0', 'Accept': 'application/vnd.mendeley-public-dataset.1+json'})
    for attempt in range(4):
        try:
            response = _local.session.get(url, timeout=60)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download_one(item, directory):
    details = item['content_details']
    filename = Path(item['filename']).name
    if filename != item['filename'] or Path(filename).suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
        raise ValueError('Unexpected image name')
    expected = details['sha256_hash']
    target = directory / filename
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return target
    data = get(details['download_url'])
    if hashlib.sha256(data).hexdigest() != expected or len(data) != details['size']:
        raise ValueError('Download checksum/size mismatch: ' + filename)
    target.write_bytes(data)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='datasets')
    parser.add_argument('--limit-per-class', type=int, default=0, help='0 downloads all originals')
    args = parser.parse_args()
    root = Path(args.output).resolve()
    metadata = root / 'sources'
    metadata.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    for source in SOURCES:
        dataset_id, version = source['id'], source['version']
        # Read authoritative license from the server-rendered public page.
        page = get(f'https://data.mendeley.com/datasets/{dataset_id}/{version}').decode('utf-8')
        marker = 'window.INITIAL_STATE = '
        if marker not in page:
            raise ValueError('Could not verify source license')
        state, _ = json.JSONDecoder().raw_decode(page.split(marker, 1)[1])
        snapshot = state['dataset']['snapshot']
        if snapshot['licence']['short_name'] != 'CC BY 4.0':
            raise ValueError('Unexpected license; manual review required')
        (metadata / f'{dataset_id}-attribution.json').write_text(json.dumps(snapshot, indent=2), encoding='utf-8')
        files, start = [], 0
        while True:
            url = f'https://data.mendeley.com/public-api/datasets/{dataset_id}/files?folder_id={source["folder"]}&version={version}&$start={start}&$limit=1000'
            page_files = json.loads(get(url))
            files.extend(page_files)
            if len(page_files) < 1000:
                break
            start += len(page_files)
        files.sort(key=lambda item: item['filename'])
        # Deterministic hash ordering avoids selecting only adjacent capture frames.
        files.sort(key=lambda item: hashlib.sha256(item['id'].encode()).hexdigest())
        if args.limit_per_class:
            files = files[:args.limit_per_class]
        (metadata / f'{source["name"]}.json').write_text(json.dumps(files, indent=2), encoding='utf-8')
        directory = root / 'raw' / source['name']
        directory.mkdir(parents=True, exist_ok=True)
        completed = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(download_one, item, directory): item for item in files}
            for future in as_completed(futures):
                target = future.result()
                item = futures[future]
                rows.append({'path': str(target.relative_to(root)).replace('\\', '/'), 'fruit_type': source['fruit'],
                             'quality_label': source['label'], 'source': f'https://doi.org/10.17632/{dataset_id}.{version}',
                             'group_id': '', 'split': '', 'original_label': source['name'], 'sha256': item['content_details']['sha256_hash']})
                completed += 1
                if completed % 50 == 0 or completed == len(files):
                    print(f'{source["name"]}: {completed}/{len(files)}', flush=True)
        summary.append({'class': source['name'], 'downloaded': completed, 'bytes': sum(item['content_details']['size'] for item in files)})
        # Checkpoint after each class; source labels are candidates, not a claimed
        # human-reviewed manifest. Group identities still need curation.
        with (root / 'public-candidates.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['path', 'fruit_type', 'quality_label', 'source', 'group_id', 'split', 'original_label', 'sha256'])
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: row['path']))
        (root / 'download-summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Downloaded with checksums. Curate image/group labels before splitting or training.', flush=True)


if __name__ == '__main__':
    main()

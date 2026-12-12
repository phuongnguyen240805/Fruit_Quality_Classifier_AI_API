"""Assemble explicit serving metadata for trained candidates, without activating them."""
import argparse
import hashlib
import json
from pathlib import Path

from model_contract import validate_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    config = {}
    for task in ('fruit', 'quality'):
        spec = json.loads((root / f'{task}.json').read_text(encoding='utf-8-sig'))
        validate_spec(spec, task)
        model = root / spec['path']
        if hashlib.sha256(model.read_bytes()).hexdigest() != spec['model_sha256']:
            raise ValueError(f'{task} checksum mismatch')
        metrics = json.loads((root / f'{task}-val-metrics.json').read_text(encoding='utf-8'))
        if metrics['model_sha256'] != spec['model_sha256'] or metrics['manifest_sha256'] != spec['manifest_sha256']:
            raise ValueError('Metrics and model experiment mismatch')
        spec['review_required'] = True
        config[task] = spec
    if not set(config['fruit']['labels']).issubset(config['quality']['supported_fruits']):
        raise ValueError('Fruit and quality scopes do not match')
    target = root / 'candidate.json'
    if target.exists():
        raise ValueError('Candidate config already exists; retain its history')
    target.write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(target)
    print('Candidate assembled. This does not change MODEL_CONFIG or validate physical-fruit independence.')


if __name__ == '__main__':
    main()

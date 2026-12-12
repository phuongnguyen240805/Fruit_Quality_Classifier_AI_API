"""Smoke-test loaded candidate models on one validation image per target fruit."""
import argparse
import json
from pathlib import Path
import my_tf_mod
from training.manifest import FRUITS, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    capabilities = my_tf_mod.capabilities()
    if set(capabilities['supported_fruits']) != set(FRUITS):
        raise ValueError('Candidate does not support all five target fruits')
    summaries = []
    for fruit in FRUITS:
        row = next(row for row in rows if row['split'] == 'val' and row['fruit_type'] == fruit)
        result = my_tf_mod.predict(Path(row['absolute_path']).read_bytes(), fruit)
        if set(result['fruit_predictions']) != set(FRUITS) or not result['review_required']:
            raise ValueError('Candidate contract mismatch')
        if result['heatmap_target'] != result['quality_status'] or not result['heatmap_image'].startswith('data:image/png;base64,'):
            raise ValueError('Candidate Grad-CAM mismatch')
        summaries.append({'expected_fruit': fruit, **{key: value for key, value in result.items() if key not in ('original_image', 'heatmap_image')}})
    Path(args.output).write_text(json.dumps(summaries, indent=2), encoding='utf-8')
    print('Five-class inference and Grad-CAM smoke passed. This is not an accuracy test.')


if __name__ == '__main__':
    main()

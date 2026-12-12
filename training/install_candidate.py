"""Install a verified candidate bundle into an explicitly chosen NEW directory."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from model_contract import TARGET_FRUITS, validate_spec

EXPECTED_MODELS = {
    'fruit': '41939c4cfe326eb087ddb440b2fc72a88fd83d3542339699afdf65b2e59a1435',
    'quality': 'f7509935b26b75e2faa6783723d99138855a5e69a8ccbfb68000e2f4584a72a1',
}
ARTIFACT_SHA256 = '8216dfffc638efc38b29723538e8926f5a8e2f4331a265fb656340e0a533c93d'


def install(archive_path, output):
    archive_path, output = Path(archive_path), Path(output)
    if output.exists():
        raise ValueError('Destination already exists; choose a new directory')
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != ARTIFACT_SHA256:
        raise ValueError('Artifact SHA-256 does not match the reviewed training run')
    contents = {}
    with zipfile.ZipFile(archive_path) as archive:
        config = json.loads(archive.read('runs/exploratory/candidate.json'))
        for task, checksum in EXPECTED_MODELS.items():
            spec = validate_spec(config[task], task)
            if spec['path'] != f'{task}.keras' or not spec['review_required'] or not spec.get('provisional_groups'):
                raise ValueError('Candidate metadata mismatch')
            if task == 'fruit' and spec['labels'] != list(TARGET_FRUITS):
                raise ValueError('Candidate label order mismatch')
            model = archive.read(f'runs/exploratory/{task}.keras')
            if hashlib.sha256(model).hexdigest() != checksum or spec['model_sha256'] != checksum:
                raise ValueError('Model checksum mismatch')
            metrics = archive.read(f'runs/exploratory/{task}-val-metrics.json')
            if json.loads(metrics)['model_sha256'] != checksum:
                raise ValueError('Metrics do not match model')
            contents[f'{task}.keras'] = model
            contents[f'{task}-val-metrics.json'] = metrics
        contents['candidate.json'] = json.dumps(config, indent=2).encode()
    # Write only known file names; never extract archive-supplied paths.
    output.mkdir(parents=True, exist_ok=False)
    for name, data in contents.items():
        (output / name).write_bytes(data)
    return output.resolve() / 'candidate.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--output', default='models/candidate-v1')
    args = parser.parse_args()
    print(install(args.archive, args.output))
    print('Installed exploratory candidates with mandatory review. Default serving config is unchanged.')


if __name__ == '__main__':
    main()

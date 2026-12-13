"""Ensure a plain checkout contains the reviewed five-fruit model bytes."""
import hashlib
import json
from pathlib import Path
import unittest

from model_contract import TARGET_FRUITS, validate_spec
from training.install_candidate import EXPECTED_MODELS


class BundledModelsTests(unittest.TestCase):
    def test_checkout_contains_complete_verified_bundle(self):
        root = Path(__file__).resolve().parents[1] / 'models/candidate-v1'
        config = json.loads((root / 'candidate.json').read_text())
        self.assertEqual(config['fruit']['labels'], list(TARGET_FRUITS))
        for task, checksum in EXPECTED_MODELS.items():
            spec = validate_spec(config[task], task)
            self.assertEqual(spec['model_sha256'], checksum)
            self.assertTrue(spec['review_required'])
            self.assertTrue(spec['provisional_groups'])
            self.assertEqual(hashlib.sha256((root / spec['path']).read_bytes()).hexdigest(), checksum)
            metrics = json.loads((root / f'{task}-val-metrics.json').read_text())
            self.assertEqual(metrics['model_sha256'], checksum)

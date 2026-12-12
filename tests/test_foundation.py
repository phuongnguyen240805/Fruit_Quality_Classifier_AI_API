import json
from pathlib import Path
import tempfile
import unittest

from model_contract import prediction_percentages, validate_spec
from training.manifest import audit, assign_splits


class ModelContractTests(unittest.TestCase):
    def test_real_scores_are_not_inflated(self):
        self.assertEqual(prediction_percentages([.4, .35, .25], ['apple', 'banana', 'orange']),
                         {'apple': 40, 'banana': 35, 'orange': 25})

    def test_sigmoid_label_mapping_and_complement(self):
        self.assertEqual(prediction_percentages([.8], ['rotten', 'fresh'], 'fresh'),
                         {'rotten': 20, 'fresh': 80})

    def test_invalid_output_fails_closed(self):
        for values in ([float('nan'), 0], [2, -1], [.2, .2], [.5]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                prediction_percentages(values, ['fresh', 'rotten'])

    def test_legacy_does_not_claim_five_fruits(self):
        config = json.loads((Path(__file__).parents[1] / 'models/legacy.json').read_text(encoding='utf-8-sig'))
        for task, spec in config.items():
            validate_spec(spec, task)
            self.assertTrue(spec['review_required'])
        self.assertNotIn('mango', config['fruit']['labels'])
        self.assertNotIn('dragon_fruit', config['fruit']['labels'])


class ManifestTests(unittest.TestCase):
    def test_detects_duplicate_bytes_and_group_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / 'a.jpg', Path(directory) / 'b.jpg'
            first.write_bytes(b'same image')
            second.write_bytes(b'same image')
            rows = [dict(path=str(p), absolute_path=str(p), fruit_type='apple', quality_label='fresh',
                         source='self', group_id='fruit-1', split=s) for p, s in [(first, 'train'), (second, 'test')]]
            errors = audit(rows, require_all=False)['errors']
            self.assertTrue(any('duplicate' in e for e in errors))
            self.assertTrue(any('crosses' in e for e in errors))

    def test_split_keeps_views_of_one_fruit_together(self):
        rows = [dict(fruit_type='mango', quality_label='fresh', group_id=str(group), split='')
                for group in range(12) for _ in range(2)]
        assign_splits(rows)
        for group in range(12):
            self.assertEqual(len({r['split'] for r in rows if r['group_id'] == str(group)}), 1)
        self.assertEqual({r['split'] for r in rows}, {'train', 'val', 'test'})

    def test_large_group_goes_to_train_without_splitting_views(self):
        rows = [dict(fruit_type='mango', quality_label='fresh', group_id='large', split='') for _ in range(100)]
        rows.extend(dict(fruit_type='mango', quality_label='fresh', group_id=str(i), split='') for i in range(100))
        assign_splits(rows)
        self.assertEqual({r['split'] for r in rows if r['group_id'] == 'large'}, {'train'})
        counts = {split: sum(r['split'] == split for r in rows) for split in ('train', 'val', 'test')}
        self.assertEqual(counts, {'train': 140, 'val': 30, 'test': 30})

    def test_rare_mixed_quality_group_stays_in_train(self):
        rows = [dict(fruit_type='apple', quality_label=quality, group_id='same-fruit', split='') for quality in ('fresh', 'rotten')]
        assign_splits(rows)
        self.assertEqual({r['split'] for r in rows}, {'train'})

    def test_missing_new_fruits_cannot_pass_audit(self):
        report = audit([])
        self.assertFalse(report['ready'])
        self.assertTrue(any('mango' in e for e in report['errors']))
        self.assertTrue(any('dragon_fruit' in e for e in report['errors']))


if __name__ == '__main__':
    unittest.main()

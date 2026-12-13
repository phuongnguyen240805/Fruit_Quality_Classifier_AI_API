"""Real TensorFlow smoke tests, separate from dependency-free contract tests."""
from io import BytesIO
import base64
from pathlib import Path
import os
from unittest.mock import patch
import unittest
import numpy as np
from PIL import Image
import my_tf_mod as engine
import tensorflow as tf


class InferenceTests(unittest.TestCase):
    def setUp(self):
        engine._models = None

    def tearDown(self):
        engine._models = None

    def test_legacy_models_load_and_produce_real_scores_and_gradcam(self):
        path = Path(__file__).resolve().parents[1] / 'data/Fruit_category/apple/download.jpg'
        with patch.dict(os.environ, {'MODEL_CONFIG': str(Path(__file__).resolve().parents[1] / 'models/legacy.json')}):
            result = engine.predict(path.read_bytes())
        self.assertEqual(set(result['fruit_predictions']), {'apple', 'banana', 'orange'})
        self.assertAlmostEqual(sum(result['fruit_predictions'].values()), 100, places=1)
        self.assertAlmostEqual(sum(result['quality_predictions'].values()), 100, places=1)
        self.assertEqual(result['heatmap_target'], result['quality_status'])
        self.assertTrue(result['review_required'])
        self.assertIn('model_not_validated', result['review_reasons'])
        self.assertTrue(result['heatmap_image'].startswith('data:image/png;base64,'))
        # Selecting another supported crop cannot override the image prediction.
        expected = next(label for label in result['supported_fruits'] if label != result['best_fruit'])
        same = engine.predict(path.read_bytes(), expected)
        self.assertEqual(same['fruit_predictions'], result['fruit_predictions'])
        self.assertIn('expected_fruit_mismatch', same['review_reasons'])

    def test_unsupported_crop_fails_without_fabricated_confidence(self):
        image = Image.new('RGB', (32, 32), 'red'); stream = BytesIO(); image.save(stream, format='PNG')
        with self.assertRaises(ValueError):
            engine.predict(stream.getvalue(), 'tomato')

    def test_bundled_default_loads_five_fruits_and_produces_gradcam(self):
        with patch.dict(os.environ):
            os.environ.pop('MODEL_CONFIG', None)
            capabilities = engine.capabilities()
            self.assertEqual(set(capabilities['supported_fruits']), {'apple', 'banana', 'orange', 'mango', 'dragon_fruit'})
            for fruit in ('mango', 'dragon_fruit'):
                image = Image.new('RGB', (64, 64), 'green')
                stream = BytesIO(); image.save(stream, format='PNG')
                result = engine.predict(stream.getvalue(), fruit)
                self.assertEqual(len(result['fruit_predictions']), 5)
                self.assertTrue(result['review_required'])
                self.assertEqual(result['heatmap_target'], result['quality_status'])
                self.assertTrue(result['heatmap_image'].startswith('data:image/png;base64,'))

    def test_preprocessing_scales_only_when_declared(self):
        image = Image.new('RGB', (32, 32), 'white')
        raw = engine.prepare_image(image, {'input_size': [32, 32], 'preprocessing': 'raw_rgb'})
        unit = engine.prepare_image(image, {'input_size': [32, 32], 'preprocessing': 'unit_rgb'})
        self.assertTrue(np.all(raw == 255)); self.assertTrue(np.all(unit == 1))

    def test_gradcam_supports_both_sigmoid_targets(self):
        inputs = tf.keras.Input((32, 32, 3))
        conv = tf.keras.layers.Conv2D(2, 3, activation='relu', kernel_initializer='ones')(inputs)
        pooled = tf.keras.layers.GlobalAveragePooling2D()(conv)
        output = tf.keras.layers.Dense(1, activation='sigmoid', kernel_initializer=tf.keras.initializers.Constant(.001))(pooled)
        model = tf.keras.Model(inputs, output)
        image = Image.new('RGB', (32, 32), 'white')
        values = np.ones((1, 32, 32, 3), dtype=np.float32)
        spec = {'labels': ['rotten', 'fresh'], 'sigmoid_positive_label': 'fresh'}
        fresh = engine.generate_gradcam(values, model, spec, 'fresh', image)
        rotten = engine.generate_gradcam(values, model, spec, 'rotten', image)
        self.assertNotEqual(fresh, rotten)

    def test_gradcam_overlay_keeps_prediction_and_increases_display_resolution(self):
        inputs = tf.keras.Input((32, 32, 3))
        conv = tf.keras.layers.Conv2D(2, 3, activation='relu', kernel_initializer='ones')(inputs)
        output = tf.keras.layers.Dense(2, activation='softmax')(tf.keras.layers.GlobalAveragePooling2D()(conv))
        model = tf.keras.Model(inputs, output)
        values = np.random.default_rng(42).random((1, 32, 32, 3)).astype(np.float32)
        before = model(values, training=False).numpy().copy()
        image = Image.new('RGB', (1200, 900), 'white')
        spec = {'labels': ['fresh', 'rotten']}
        label = spec['labels'][int(before.argmax())]
        rendered = engine.generate_gradcam(values, model, spec, label, image)
        with Image.open(BytesIO(base64.b64decode(rendered))) as overlay:
            self.assertEqual(overlay.size, (800, 600))
        np.testing.assert_array_equal(before, model(values, training=False).numpy())


if __name__ == '__main__':
    unittest.main()

"""HTTP tests inject an inference stub; these do not assert model accuracy."""
import sys
from io import BytesIO
import types
import unittest

stub = types.ModuleType('my_tf_mod')
stub.capabilities = lambda: {'supported_fruits': ['apple', 'banana', 'orange']}
stub.predict = lambda raw, crop: {'success': True, 'length': len(raw), 'crop': crop}
sys.modules.setdefault('my_tf_mod', stub)
from app import create_app


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(stub).test_client()

    def test_health_returns_actual_scope(self):
        result = self.client.get('/api/health')
        self.assertEqual(result.status_code, 200)
        self.assertNotIn('mango', result.json['supported_fruits'])

    def test_missing_file(self):
        self.assertEqual(self.client.post('/api/predict').status_code, 400)

    def test_oversize_file(self):
        result = self.client.post('/api/predict', data={'file': (BytesIO(b'x' * (10 * 1024 * 1024 + 1)), 'large.jpg')})
        self.assertEqual(result.status_code, 413)

    def test_metadata_is_forwarded_without_filename_heuristics(self):
        result = self.client.post('/api/predict', data={'file': (BytesIO(b'image'), 'mango.jpg'), 'crop_type': 'auto'})
        self.assertEqual(result.json['crop'], 'auto')

    def test_invalid_image_is_422(self):
        def fail(*_args):
            raise ValueError('Invalid image')
        bad = types.SimpleNamespace(predict=fail)
        result = create_app(bad).test_client().post('/api/predict', data={'file': (BytesIO(b'bad'), 'a.jpg')})
        self.assertEqual(result.status_code, 422)


if __name__ == '__main__':
    unittest.main()

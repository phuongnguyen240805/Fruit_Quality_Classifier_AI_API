"""Installer rejects tampering and overwrite without loading TensorFlow."""
import tempfile
from pathlib import Path
import unittest
from training.install_candidate import install

class CandidateInstallerTests(unittest.TestCase):
    def test_rejects_unrecognized_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / 'artifact.zip'
            archive.write_bytes(b'not the reviewed artifact')
            output = Path(folder) / 'candidate'
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                install(archive, output)
            self.assertFalse(output.exists())

    def test_does_not_overwrite_existing_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / 'existing'
            destination.mkdir()
            (destination / 'keep.txt').write_text('keep')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                install(Path(folder) / 'missing.zip', destination)
            self.assertEqual((destination / 'keep.txt').read_text(), 'keep')

if __name__ == '__main__':
    unittest.main()

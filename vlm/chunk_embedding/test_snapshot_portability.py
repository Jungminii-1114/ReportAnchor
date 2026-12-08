"""Checkout line endings may change; pinned source content must not."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import connect


class SnapshotPortability(unittest.TestCase):
    def test_lf_and_crlf_load_but_changed_source_is_rejected(self):
        original=Path(connect.__file__).with_name('rag_data_snapshot.py').read_bytes()
        lf=original.replace(b'\r\n',b'\n')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            snapshot=root/'rag_data_snapshot.py'
            with patch.object(connect,'__file__',str(root/'connect.py')):
                for contents in (lf,lf.replace(b'\n',b'\r\n')):
                    snapshot.write_bytes(contents)
                    module,path=connect.load_jm()
                    self.assertTrue(callable(module.build_chunks))
                    self.assertEqual(connect.snapshot_hash(path),connect.SNAPSHOT_SHA256)
                snapshot.write_bytes(lf+b'\n# modified\n')
                with self.assertRaisesRegex(ValueError,'snapshot changed'):
                    connect.load_jm()

    def test_input_file_hash_still_measures_exact_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            a=Path(folder)/'a';b=Path(folder)/'b'
            a.write_bytes(b'value\n');b.write_bytes(b'value\r\n')
            self.assertNotEqual(connect.file_hash(a),connect.file_hash(b))
            self.assertEqual(connect.snapshot_hash(a),connect.snapshot_hash(b))


if __name__=='__main__':unittest.main()

"""Test the subprocess transport; real FAISS test runs if installed."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_answerability import a


class FaissIsolationTests(unittest.TestCase):
    def test_proxy_protocol(self):
        replies = [
            subprocess.CompletedProcess([], 0, '{"d": 2, "ntotal": 3}', ''),
            subprocess.CompletedProcess([], 0, '{"scores": [[1, 0.5]], "indices": [[0, 1]]}', ''),
        ]
        with patch.object(a.subprocess, 'run', side_effect=replies) as call:
            index = a.IsolatedFaissIndex('demo.index')
            scores, ids = index.search(np.array([[1, 0]], dtype=np.float32), 2)
        self.assertEqual(ids.tolist(), [[0, 1]])
        self.assertEqual(scores.dtype, np.float32)
        self.assertEqual(call.call_args.args[0][0], sys.executable)
        self.assertEqual(json.loads(call.call_args.kwargs['input'])['action'], 'search')
        self.assertNotIn('KMP_DUPLICATE_LIB_OK', call.call_args.kwargs['env'])

    def test_worker_crash_is_not_a_void(self):
        with patch.object(a.subprocess, 'run', return_value=subprocess.CompletedProcess([], -6, '', 'OpenMP conflict')):
            with self.assertRaisesRegex(RuntimeError, 'Search was not completed'):
                a.IsolatedFaissIndex('demo.index')

    @unittest.skipUnless(importlib.util.find_spec('faiss') is not None, 'FAISS is not installed')
    def test_actual_index_in_separate_process(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.index'
            create = '''import sys
import faiss
import numpy as np
index = faiss.IndexFlatIP(2)
index.add(np.array([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32))
faiss.write_index(index, sys.argv[1])
'''
            subprocess.run([sys.executable, '-c', create, str(path)], check=True, capture_output=True, timeout=120)
            index = a.IsolatedFaissIndex(path)
            self.assertEqual((index.d, index.ntotal), (2, 3))
            scores, ids = index.search(np.array([[1., 0.]], dtype=np.float32), 3)
            np.testing.assert_allclose(scores, [[1., 0., -1.]])
            self.assertEqual(ids.tolist(), [[0, 1, 2]])


if __name__ == '__main__':
    unittest.main()

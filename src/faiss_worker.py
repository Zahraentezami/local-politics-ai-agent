"""FAISS-only subprocess.
Protocol: one JSON request from stdin, one JSON response on stdout.
"""
import json
import sys


def main():
    import numpy as np
    import faiss

    request = json.load(sys.stdin)
    faiss.omp_set_num_threads(1)
    index = faiss.read_index(request['index_path'])
    action = request['action']
    if action == 'inspect':
        result = {'d': int(index.d), 'ntotal': int(index.ntotal)}
    elif action == 'search':
        vectors = np.ascontiguousarray(request['vectors'], dtype=np.float32)
        k = int(request['k'])
        if vectors.ndim != 2 or vectors.shape[1] != index.d:
            raise ValueError('Query embedding shape does not match FAISS index.')
        if not np.isfinite(vectors).all() or not 1 <= k <= index.ntotal:
            raise ValueError('Invalid query vectors or search depth.')
        if index.ntotal != request['expected_ntotal'] or index.d != request['expected_d']:
            raise ValueError('Index dimensions or vector count changed. Reload the agent.')
        scores, indices = index.search(vectors, k)
        result = {'scores': scores.tolist(), 'indices': indices.tolist()}
    else:
        raise ValueError(f'Unknown FAISS worker action: {action}')
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()

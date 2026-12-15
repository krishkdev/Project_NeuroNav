"""Regression tests for cross-session contamination of stateful filtering."""
import numpy as np

from app.core.signal_processor import create_processor


def _chunks(seed, n=40):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 1, (8, 1024)) for _ in range(n)]


def _run(processor, chunks):
    return [processor.process_chunk_vectorized(c, i)["heatmap"] for i, c in enumerate(chunks)]


def test_interleaved_sessions_match_isolated_runs():
    a_chunks, b_chunks = _chunks(1), _chunks(2)
    expected_a = _run(create_processor(), a_chunks)
    expected_b = _run(create_processor(), b_chunks)

    a, b = create_processor(), create_processor()
    got_a, got_b = [], []
    for i, (ca, cb) in enumerate(zip(a_chunks, b_chunks)):
        got_a.append(a.process_chunk_vectorized(ca, i)["heatmap"])
        got_b.append(b.process_chunk_vectorized(cb, i)["heatmap"])
    np.testing.assert_array_equal(got_a, expected_a)
    np.testing.assert_array_equal(got_b, expected_b)


def test_reset_restores_fresh_state():
    chunks = _chunks(3)
    fresh = _run(create_processor(), chunks)
    p = create_processor()
    _run(p, _chunks(4))  # unrelated earlier session
    p.reset()
    np.testing.assert_array_equal(_run(p, chunks), fresh)

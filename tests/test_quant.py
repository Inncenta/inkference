import mlx.core as mx
import numpy as np
import np_ref

from inkference_ref.quant import mxfp8_activation, nvfp4_activation_4over6, round_e2m1

E2M1_GRID = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def nvfp4_inputs() -> np.ndarray:
    rng = np.random.default_rng(0)
    rows = [rng.standard_normal(2304).astype(np.float32) for _ in range(4)]
    rows.append(np.zeros(2304, np.float32))                                   # all-zero row
    outlier = rng.standard_normal(2304).astype(np.float32)
    outlier[777] = 4000.0                                                     # one huge value
    rows.append(outlier)
    # Row max 1536 makes normalizer = decoder = 1; a block with max 6 then has scale 1, so its values hit
    # the E2M1 midpoints exactly and exercise the tie rules.
    ties = np.zeros(2304, np.float32)
    ties[0] = 1536.0
    ties[16:32] = [6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5, 0.1]
    rows.append(ties)
    x = np.stack(rows)
    return np_ref.to_bf16(x)          # the model feeds bf16 activations


def level_distance(a: np.ndarray, b: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Distance in E2M1 grid steps between two reconstructions sharing a block scale."""
    def level(v):
        idx = np.searchsorted(E2M1_GRID, np.abs(v) / np.maximum(scale, 1e-30) - 1e-6)
        return np.sign(v) * idx
    return np.abs(level(a) - level(b))


def test_round_e2m1_ties_to_even():
    x = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.2, 0.3, 7.0, -0.75, -5.0], np.float32)
    got = np.array(round_e2m1(mx.array(x)))
    np.testing.assert_array_equal(got, np_ref.round_e2m1(x))
    np.testing.assert_array_equal(got[:7], [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])


def test_nvfp4_activation_matches_numpy():
    x = nvfp4_inputs()
    inner, amax = nvfp4_activation_4over6(mx.array(x).astype(mx.bfloat16))
    inner, amax = np.array(inner), np.array(amax)
    want_inner, want_amax = np_ref.nvfp4_4over6(x)
    assert np.isfinite(inner).all() and np.isfinite(amax).all()
    np.testing.assert_array_equal(amax, want_amax)
    mismatch = inner != want_inner
    assert mismatch.mean() <= 1e-4, f"{mismatch.sum()} of {mismatch.size} values differ"
    np.testing.assert_array_equal(inner[4], 0.0)                     # zero row stays zero
    # The tie block: the 4-range scale (1.5) reconstructs these midpoints with less L1 error than the
    # 6-range scale (1.0), so 4-over-6 must pick it (and the NumPy port above agrees element for element).
    np.testing.assert_array_equal(inner[6, 17:24], [0, 0.75, 1.5, 1.5, 2.25, 3.0, 4.5])


def test_nvfp4_activation_reconstructs_input():
    x = nvfp4_inputs()[:4]
    inner, amax = nvfp4_activation_4over6(mx.array(x).astype(mx.bfloat16))
    recon = np.array(inner) * np.array(amax) / 1536
    rel = np.linalg.norm(recon - x) / np.linalg.norm(x)
    assert rel < 0.1, rel


def test_mxfp8_activation_matches_numpy():
    rng = np.random.default_rng(1)
    x = np_ref.to_bf16(np.concatenate([rng.standard_normal((3, 2304)) * s for s in (1e-3, 1.0, 300.0)]).astype(np.float32))
    x[0, :32] = 0.0                                                  # a zero block
    got = np.array(mxfp8_activation(mx.array(x).astype(mx.bfloat16)))
    want = np_ref.mxfp8(x)
    mismatch = got != want
    assert mismatch.mean() <= 1e-4, f"{mismatch.sum()} of {mismatch.size} values differ"
    rel = np.linalg.norm(got - x) / np.linalg.norm(x)
    assert rel < 0.05, rel


def test_mlx_fp8_round_trip_is_e4m3_rne():
    x = np.exp2(np.linspace(-10, np.log2(448), 20000)).astype(np.float32)
    got = np.array(mx.from_fp8(mx.to_fp8(mx.array(x)), mx.float32))
    np.testing.assert_array_equal(got, np_ref.round_e4m3(x))

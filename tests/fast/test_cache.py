import mlx.core as mx
import pytest

from inkference_fast.cache import FastVisitCache


def rows(start, n):
    """[n, 2, 4] bf16 rows whose values encode their position."""
    pos = mx.arange(start, start + n).astype(mx.float32)
    return mx.broadcast_to(pos[:, None, None], (n, 2, 4)).astype(mx.bfloat16)


def test_ring_wraps_and_reads_in_order():
    c = FastVisitCache(window=8, ring=12, kv_heads=2, head_dim=4)
    for start, n in ((0, 4), (4, 4), (8, 3), (11, 4)):          # last chunk wraps around slot 12
        c.write(rows(start, n), rows(start, n), start)
    k, v = c.ordered(15 - 8, 15)                                 # the 8 most recent positions
    assert mx.array_equal(k[:, 0, 0], mx.arange(7, 15).astype(mx.bfloat16)).item()
    assert c.length == 15


def test_linear_grows_and_clone_is_independent():
    c = FastVisitCache(window=0, ring=0, kv_heads=2, head_dim=4)
    c.write(rows(0, 5), rows(0, 5), 0)
    snap = c.clone()
    c.write(rows(5, 3), rows(5, 3), 5)
    mx.eval(c.keys, snap.keys)
    assert snap.length == 5 and c.length == 8
    assert snap.keys[5:8].sum().item() == 0                      # the snapshot did not see the new rows
    k, _ = c.ordered(0, 8)
    assert mx.array_equal(k[:, 0, 0], mx.arange(8).astype(mx.bfloat16)).item()


def test_reserve_avoids_growth():
    c = FastVisitCache(window=0, ring=0, kv_heads=2, head_dim=4)
    c.reserve(5000)
    buffer = c.keys
    assert buffer.shape[0] == 8192
    c.write(rows(0, 100), rows(0, 100), 0)
    c.write(rows(100, 4000), rows(100, 4000), 100)
    assert c.keys.shape[0] == 8192 and c.length == 4100


def test_ring_rewind_within_spare_needs_no_copy():
    c = FastVisitCache(window=4, ring=10, kv_heads=2, head_dim=4)     # 6 spare slots
    for start, n in ((0, 6), (6, 4)):
        c.write(rows(start, n), rows(start, n), start)
    tails = [None] * 4
    c.write(rows(10, 6), rows(10, 6), 10)                            # 6 later positions: the window survives
    c.rewind(10, tails, None)
    k, v = c.ordered(6, 10)
    assert c.length == 10
    assert mx.array_equal(k[:, 0, 0], mx.arange(6, 10).astype(mx.bfloat16)).item()


def test_ring_rewind_restores_saved_window():
    c = FastVisitCache(window=4, ring=10, kv_heads=2, head_dim=4)
    for start, n in ((0, 6), (6, 4)):
        c.write(rows(start, n), rows(start, n), start)
    saved = c.save_window()
    tails = [mx.ones((1, 3, 4)), None, None, None]
    for start in range(10, 22, 3):                                   # 12 later positions overwrite the window
        c.write(rows(start, 3), rows(start, 3), start)
    with pytest.raises(ValueError):
        c.rewind(10, tails, None)                                    # without the copy this cannot be undone
    c.rewind(10, tails, saved)
    assert c.length == 10 and c.conv_tails[0] is tails[0]
    k, v = c.ordered(6, 10)
    assert mx.array_equal(k[:, 0, 0], mx.arange(6, 10).astype(mx.bfloat16)).item()
    assert mx.array_equal(v[:, 1, 3], mx.arange(6, 10).astype(mx.bfloat16)).item()
    c.write(rows(10, 2), rows(10, 2), 10)                            # and writing continues from there
    k, _ = c.ordered(8, 12)
    assert mx.array_equal(k[:, 0, 0], mx.arange(8, 12).astype(mx.bfloat16)).item()


def test_rewind_forward_is_refused():
    c = FastVisitCache(window=0, ring=0, kv_heads=2, head_dim=4)
    c.write(rows(0, 5), rows(0, 5), 0)
    with pytest.raises(ValueError):
        c.rewind(6, [None] * 4, None)
    c.rewind(2, [None] * 4, None)
    c.write(rows(2, 3), rows(2, 3), 2)
    assert c.length == 5

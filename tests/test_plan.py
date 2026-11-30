from inkference_ref.config import execution_plan


def test_plan_order_and_flags(cfg):
    plan = execution_plan(cfg)
    assert len(plan) == 48
    expected = [(layer, 0) for layer in range(18)] + [(layer, 1) for layer in range(6, 18)] \
        + [(layer, 2) for layer in range(6, 18)] + [(layer, 0) for layer in range(18, 24)]
    assert [(v.layer, v.pass_) for v in plan] == expected
    assert all(v.local == (v.layer not in (5, 11, 17, 23)) for v in plan)


def test_block_boundaries(cfg):
    plan = execution_plan(cfg)
    boundaries = [(v.layer, v.pass_) for v in plan if v.layer % cfg.residual_block_size == 0]
    assert boundaries == [(0, 0), (6, 0), (12, 0), (6, 1), (12, 1), (6, 2), (12, 2), (18, 0)]

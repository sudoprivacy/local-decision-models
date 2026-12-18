def check_boundaries(torch, module, reference, update, *, generator, device):
    """Compare both flags with an unchanged model on the actual GB10 row implementation."""
    tested = 0
    with torch.inference_mode():
        for batch in (1, 2, 3, 4):
            for length in (1, 42, 63, 64, 65, 127, 128, 129, 149, 150, 151, 192, 321, 979, 2048):
                def draw(shape):
                    return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)

                q, k, v = (draw((batch, length, 32, 128)) for _ in range(3))
                g, beta = -draw(q.shape[:-1]).abs(), draw(q.shape[:-1]).sigmoid()
                args = q, k, v, g, beta
                cfg = dict(use_qk_l2norm_in_kernel=True)
                baseline, _ = reference(update, *args, **cfg)
                assert torch.isfinite(baseline).all()
                for first in (False, True):
                    actual, state = module._graph_prefill(
                        update, *args, skip_unused_tail=True, skip_zero_prefix=first, **cfg,
                    )
                    assert torch.equal(actual, baseline) and state is None, (batch, length, first)
                    tested += 1
    return tested

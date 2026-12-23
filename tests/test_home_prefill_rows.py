"""Numerical acceptance for the optional GB10 inference path."""

import unittest
from itertools import product
from unittest.mock import Mock


class PrefillRowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("PyTorch unavailable")
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GB10":
            raise unittest.SkipTest("Requires the office GB10 runtime")
        from scripts import home_prefill_graph as prefill

        cls.torch = torch
        cls.prefill = prefill
        cls.rows = prefill._row_update_for_device(torch.device("cuda", 0))
        if not isinstance(cls.rows, prefill._FusedRowUpdate):
            raise unittest.SkipTest("Fused prefill unavailable on this build")

    def test_fixed_chunks_clear_tail_and_do_not_alias_returned_scores(self):
        torch = self.torch
        gen = torch.Generator(device="cuda").manual_seed(2229)
        chunks = self.prefill._ChunkGraphs(self.rows, torch.device("cuda", 0))
        with torch.inference_mode():
            for batch, padded in chunks.shapes:
                previous = None
                for length in (padded, padded - 51, padded - 3):
                    with self.subTest(batch=batch, length=length):
                        shape = (batch, length, 32, 128)
                        q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                                               generator=gen) for _ in range(3))
                        g = -torch.rand(shape[:-1], device="cuda", generator=gen)
                        args = q, k, v, g, g.sigmoid().bfloat16()
                        ref, _ = self.prefill._graph_prefill(self.rows, *args, use_qk_l2norm_in_kernel=True)
                        actual, state = chunks.run(args)
                        self.assertIsNone(state)
                        self.assertTrue(torch.equal(actual, ref))
                        if previous:
                            self.assertTrue(torch.equal(*previous))
                        previous = actual, ref
                        self.assertIsNone(chunks.run((*args[:3], g.bfloat16(), args[-1])))
            with torch.cuda.stream(torch.cuda.Stream()):
                self.assertIsNone(chunks.run(args))

    def test_packed_inputs_match_norm_and_scaling_at_rounding_boundaries(self):
        from scripts.home_gb10_pack import DirectInputs, PackedInputs

        torch = self.torch
        device = torch.device("cuda", 0)
        gen = torch.Generator(device=device).manual_seed(2576)
        with torch.inference_mode():
            pack = PackedInputs(self.rows.cupy, device)
            direct = DirectInputs(self.rows.cupy, device)
            for batch, length in self.prefill._ChunkGraphs.shapes:
                shape = (batch, length, 32, 128)
                q, k, v = (torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)
                           for _ in range(3))
                # The squared sum is close to 1 + 2**-8. Small positive
                # terms decide which BF16 value it rounds to. Move large
                # terms across, and within, the eight-element groups.
                q.zero_()
                q[..., 0] = 1
                q[..., 1:5] = 1 / 32
                q[..., 5:10] = 1 / 8192
                q[:, ::2, :, 5:24] = 1 / 16384
                k.copy_(q)
                k[..., 5:] = 0
                k[..., 5:10] = torch.rand((*shape[:-1], 5), device=device, generator=gen) / 4096
                for x, width in ((q, 128), (k, 8)):
                    idx = torch.rand((*shape[:-1], width), device=device, generator=gen).argsort(-1)
                    x[..., :width] = x[..., :width].gather(-1, idx)
                k[:, ::7].zero_()
                g = -torch.rand(shape[:-1], device=device, generator=gen)
                args = q, k, v, g, g.sigmoid().bfloat16()
                expected = self.prefill._prepare_chunks(*args, length, True)
                for ref, actual in zip(expected, pack(*args), strict=True):
                    self.assertEqual(ref.dtype, actual.dtype)
                    self.assertTrue(torch.equal(ref, actual))
                with self.assertRaises(ValueError):
                    pack(q.transpose(0, 1), *args[1:])
                # A slice can have the right shape and contiguous strides
                # but still start two bytes past the vector alignment.
                misaligned = q.new_empty(q.numel() + 1)[1:].view_as(q)
                self.assertTrue(misaligned.is_contiguous())
                with self.assertRaises(ValueError):
                    pack(misaligned, *args[1:])
                staged = tuple(torch.empty_like(x) for x in expected)
                self.assertFalse(direct._fill((misaligned, *args[1:]), staged))
                self.assertTrue(direct._fill(args, staged))
                for left, right in zip(staged, expected, strict=True):
                    self.assertTrue(torch.equal(left.view(torch.int32), right.view(torch.int32)))

    def test_long_prefill_matches_uncaptured_path_and_rejects_other_buckets(self):
        import sys
        from pathlib import Path
        from unittest.mock import patch

        torch = self.torch
        device = torch.device("cuda", 0)
        gen = torch.Generator(device=device).manual_seed(3057)
        with torch.inference_mode(), patch.object(sys, "path", [str(Path(self.prefill.__file__).parent), *sys.path]):
            build = self.prefill._fixed_graphs
            with self.assertRaisesRegex(ValueError, "requires checked folded chunks"):
                build(self.rows, device, packed_columns=True, long_prefill=True)
            graphs = build(self.rows, device, packed_columns=True, direct=True, folded=True, long_prefill=True)
            self.assertEqual(set(graphs.entries) - set(graphs.shapes), {(1, 1024)})
            prior = None
            for i, size in enumerate((1024, 961, 128, 994, 992, 993, 192, 1023, 962, 1024, 960, 1025)):
                with self.subTest(size=size):
                    opts = dict(device=device, dtype=torch.bfloat16, generator=gen)
                    shape = (1, size, 32, 128)
                    q, k = (torch.randn(shape, **opts) for _ in range(2))
                    v = torch.randn((1, size, 64, 128), **opts)[:, :, 32:]
                    g = -torch.rand(shape[:-1], device=device, generator=gen)
                    args = q, k, v if i % 2 else v.contiguous(), g, g.sigmoid().bfloat16()
                    if size in (960, 1025):
                        self.assertIsNone(graphs.run(args))
                        continue
                    expected, _ = self.prefill._graph_prefill(self.rows, *args, use_qk_l2norm_in_kernel=True)
                    actual, state = graphs.run(args)
                    self.assertIsNone(state)
                    self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
                    if prior:
                        self.assertTrue(torch.equal(*prior))
                    prior = actual, expected

    def test_direct_graph_overwrites_padding_and_preserves_prior_output(self):
        self._check_direct_graph(folded=False)

    def test_folded_graph_overwrites_padding_and_preserves_prior_output(self):
        self._check_direct_graph(folded=True)

    def _check_direct_graph(self, *, folded):
        import sys
        from pathlib import Path
        from unittest.mock import patch

        torch = self.torch
        device = torch.device("cuda", 0)
        gen = torch.Generator(device=device).manual_seed(2920)
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, "require packed columns"):
                self.prefill._fixed_graphs(self.rows, device, packed_columns=False, direct=True)
            with patch.object(sys, "path", [str(Path(self.prefill.__file__).parent), *sys.path]):
                graphs = self.prefill._fixed_graphs(self.rows, device, packed_columns=True,
                                                    direct=True, folded=folded)
            self.assertEqual(graphs.folded is not None, folded)
            self.assertFalse(callable(graphs.packer))
            for batch, padded in graphs.shapes:
                prior = None
                for i, length in enumerate((padded, padded - 63, padded - 5, padded - 61, padded)):
                    opts = dict(dtype=torch.bfloat16, device=device, generator=gen)
                    shape = batch, length, 32, 128
                    q, k = (torch.randn(shape, **opts) for _ in range(2))
                    v = torch.randn((batch, length, 64, 128), **opts)[:, :, 32:, :]
                    g = -torch.rand(shape[:-1], device=device, generator=gen)
                    args = q, k, v.contiguous() if i % 2 else v, g, g.sigmoid().bfloat16()
                    expected, _ = self.prefill._graph_prefill(self.rows, *args, use_qk_l2norm_in_kernel=True)
                    actual, carry = graphs.run(args)
                    self.assertIsNone(carry)
                    self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))
                    if prior:
                        self.assertTrue(torch.equal(*prior))
                    prior = actual, expected
                    scratch = graphs.entries[batch, padded][0]
                    for x in scratch:
                        self.assertFalse(torch.count_nonzero(x[:, :, length:]).item())
                self.assertIsNone(graphs.run((v, *args[1:])))
                wrong_stride = torch.randn((batch, length, 33, 128), **opts)[:, :, :32, :]
                self.assertIsNone(graphs.run((q, k, wrong_stride, *args[3:])))
                with torch.cuda.stream(torch.cuda.Stream()):
                    self.assertIsNone(graphs.run(args))

    def test_folded_chunk_intermediates_match_fp32_reference(self):
        torch = self.torch
        folded = self.prefill._FoldedChunks(self.rows.cupy)
        gen = torch.Generator(device="cuda").manual_seed(3240)

        def noise(shape):
            return torch.randn(shape, generator=gen, device="cuda", dtype=torch.float32)

        with torch.inference_mode():
            mask = torch.ones(64, 64, device="cuda", dtype=torch.bool).triu_()
            for batch, length in self.prefill._ChunkGraphs.shapes:
                shape = batch, 32, length // 64, 64, 64
                decay = noise(shape).abs_().neg_().exp_().tril_()
                for scale in (0.04, 1e-38):
                    attn = noise(shape).mul_(scale)
                    attn[..., ::4] = 0
                    expected = attn.clone().mul_(decay).masked_fill_(mask, 0).neg_()
                    self.rows(expected)
                    expected.diagonal(dim1=-2, dim2=-1).fill_(1)
                    folded.update_rows(attn, decay)
                    self.assertTrue(torch.equal(attn.view(torch.int32), expected.view(torch.int32)))
                state = noise((batch, 32, 128, 128))
                change = noise(state.shape)
                factor = noise((batch, 32, 1, 1)).abs_().neg_().exp_()
                expected = state * factor + change
                actual = folded.update_state(state, factor, change)
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
                x = [noise((batch, 32, length, 128)).mul_(0.065) for _ in range(4)]
                g = noise((batch, 32, length)).abs_().neg_()
                args = self.rows, *x, g, length, torch.float32, 64
                ref, _ = self.prefill._finish_chunks(*args, packed=True)
                out, _ = self.prefill._finish_chunks(*args, packed=True, folded=folded)
                self.assertTrue(torch.equal(out.view(torch.int32), ref.view(torch.int32)))

    def test_folded_chunk_contract_and_startup_mismatch(self):
        import sys
        from pathlib import Path
        from unittest.mock import patch

        torch = self.torch
        device = torch.device("cuda", 0)
        with torch.inference_mode(), patch.object(sys, "path", [str(Path(self.prefill.__file__).parent), *sys.path]):
            with self.assertRaisesRegex(ValueError, "direct inputs"):
                self.prefill._fixed_graphs(self.rows, device, packed_columns=True, folded=True)
            folded = self.prefill._FoldedChunks(self.rows.cupy)
            dummy = torch.ones((1, 32, 64, 64), device=device)
            with self.assertRaisesRegex(ValueError, "chunk buffer"):
                folded.update_rows(dummy.transpose(-1, -2), dummy)
            with self.assertRaisesRegex(ValueError, "decay per"):
                folded.update_state(dummy, dummy, dummy)
            with self.assertRaisesRegex(ValueError, "independent direct"):
                self.prefill._finish_chunks(self.rows, dummy, dummy, dummy, dummy, dummy[..., 0],
                                            64, torch.float32, 64, packed=True, output_final_state=True,
                                            folded=folded)
            with patch.object(self.prefill._FoldedChunks, "update_rows", lambda self, attn, decay: attn.zero_()):
                with self.assertRaisesRegex(ValueError, "startup comparison failed"):
                    self.prefill._fixed_graphs(self.rows, device, packed_columns=True, direct=True, folded=True)

    def test_packed_graph_retains_table_and_clears_shorter_inputs(self):
        import gc
        import weakref

        from scripts.home_gb10_pack import PackedInputs

        torch = self.torch
        device = torch.device("cuda", 0)
        gen = torch.Generator(device=device).manual_seed(2578)
        with torch.inference_mode():
            pack = PackedInputs(self.rows.cupy, device)
            table_ref = weakref.ref(pack.table)
            graphs = self.prefill._ChunkGraphs(self.rows, device, packer=pack)
            del pack
            gc.collect()
            self.assertIsNotNone(table_ref())
            for batch, padded in graphs.shapes:
                for length in (padded, padded - 51, padded - 1, padded - 27, padded):
                    shape = (batch, length, 32, 128)
                    q, k, v = (torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)
                               for _ in range(3))
                    g = -torch.rand(shape[:-1], device=device, generator=gen)
                    args = q, k, v, g, g.sigmoid().bfloat16()
                    ref, _ = self.prefill._graph_prefill(self.rows, *args, use_qk_l2norm_in_kernel=True)
                    actual, state = graphs.run(args)
                    self.assertIsNone(state)
                    self.assertTrue(torch.equal(ref, actual))

    def test_each_row_matches_the_original_reduction(self):
        torch = self.torch
        generator = torch.Generator(device="cuda").manual_seed(7751)
        with torch.inference_mode():
            for chunks in (1, 2, 3, 7, 13, 19, 32):
                with self.subTest(chunks=chunks):
                    actual = torch.randn((1, 32, chunks, 64, 64), device="cuda", generator=generator)
                    actual.tril_(-1).mul_(0.15)
                    expected = actual.clone()
                    self.prefill._update_rows(expected)
                    self.rows(actual)
                    self.assertTrue(torch.equal(expected, actual))

    def test_fixed_column_graph_handles_the_worker_value_stride_and_changes_of_length(self):
        import sys
        from pathlib import Path
        from unittest.mock import patch

        torch = self.torch
        device = torch.device("cuda", 0)
        gen = torch.Generator(device=device).manual_seed(2694)
        with patch.object(sys, "path", [str(Path(self.prefill.__file__).parent), *sys.path]):
            with patch.object(self.prefill, "_row_update_for_device", return_value=object()):
                with self.assertRaisesRegex(ValueError, "verified GB10"):
                    self.prefill._fixed_graphs(self.rows, device, packed_columns=True)
            graphs = self.prefill._fixed_graphs(self.rows, device, packed_columns=True)
        with torch.inference_mode():
            for batch, padded in graphs.shapes:
                prior = None
                for length in (padded, padded - 63, padded - 5, padded - 1, padded):
                    args = dict(dtype=torch.bfloat16, device=device, generator=gen)
                    shape = batch, length, 32, 128
                    q, k = torch.randn(shape, **args), torch.randn(shape, **args)
                    # Last half of the convolution's 8192 channels is V.
                    v = torch.randn((batch, length, 64, 128), **args)[:, :, 32:, :]
                    g = -torch.rand(shape[:-1], device=device, generator=gen)
                    inputs = q, k, v, g, g.sigmoid().bfloat16()
                    ref, _ = self.prefill._graph_prefill(self.rows, *inputs, use_qk_l2norm_in_kernel=True)
                    out, state = graphs.run(inputs)
                    self.assertIsNone(state)
                    self.assertTrue(torch.equal(ref.view(torch.int16), out.view(torch.int16)))
                    if prior is not None:
                        self.assertTrue(torch.equal(prior[0].view(torch.int16), prior[1].view(torch.int16)))
                    prior = out, ref

    def test_column_update_preserves_fp32_order_and_untouched_entries(self):
        torch = self.torch
        device = torch.device("cuda", 0)
        generator = torch.Generator(device=device).manual_seed(2692)
        with torch.inference_mode():
            update = self.prefill._row_update_for_device(device, columns=True)
            self.assertIsInstance(update, self.prefill._FusedRowUpdate)
            for count in (64, 96, 128, 192, 256, 512):
                with self.subTest(count=count):
                    x = torch.randn((count, 64, 64), device=device, generator=generator)
                    x.tril_(-1).mul_(0.09)
                    x[::15].zero_()
                    x[1::15].mul_(1e-21)
                    x[2::15].neg_()
                    x[3::15].mul_(6.4)
                    x[4::15].tril_(-52)
                    ref = x.clone()
                    self.prefill._update_rows(ref)
                    update(x)
                    self.assertTrue(torch.equal(ref.view(torch.int32), x.view(torch.int32)))

    def test_scoring_batches_use_the_kernel_and_match_stock_prefill(self):
        torch = self.torch
        generator = torch.Generator(device="cuda").manual_seed(558609)
        with torch.inference_mode():
            for batch, length in product((1, 2, 3, 4), (42, 64, 65, 149, 321, 1025, 2048)):
                with self.subTest(batch=batch, length=length):
                    q, k, v = (torch.randn((batch, length, 32, 128), device="cuda", dtype=torch.bfloat16,
                                           generator=generator) for _ in range(3))
                    decay = -torch.randn(q.shape[:-1], device="cuda", dtype=q.dtype, generator=generator).abs()
                    args = (q, k, v, decay, decay.sigmoid())
                    stock, _ = self.prefill.torch_chunk_gated_delta_rule(*args, use_qk_l2norm_in_kernel=True)
                    rows = Mock(wraps=type(self).rows)
                    actual, _ = self.prefill._graph_prefill(rows, *args, use_qk_l2norm_in_kernel=True)
                    rows.assert_called_once()
                    self.assertTrue(torch.equal(stock, actual))

    def test_strided_inputs_and_prefix_states_match_stock(self):
        """Exercise the real capture path with mixed dtypes and a partial last chunk."""
        import sys
        from pathlib import Path
        from unittest.mock import patch

        torch = self.torch
        with patch.object(sys, "path", [str(Path(self.prefill.__file__).parent), *sys.path]):
            from compare_room_prefix import _ACTIVE

        generator = torch.Generator(device="cuda").manual_seed(1296)
        with torch.inference_mode():
            for length, normalize in product((1, 64, 65, 192, 209), (True, False)):
                with self.subTest(length=length, normalize=normalize):
                    x = torch.randn((2, length, 32, 384), device="cuda", generator=generator,
                                    dtype=torch.bfloat16).mul_(0.05)
                    original = x.clone()
                    q, k, v = x.chunk(3, dim=-1)
                    g = -torch.rand(q.shape[:-1], device="cuda", generator=generator)
                    beta = g.sigmoid().bfloat16()
                    state = torch.randn((2, 32, 128, 128), device="cuda", generator=generator)
                    args = (q, k, v, g, beta)
                    kwargs = dict(initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=normalize)
                    expected, last = self.prefill.torch_chunk_gated_delta_rule(*args, **kwargs)
                    prefix = Mock()
                    token = _ACTIVE.set(prefix)
                    try:
                        rows = Mock(wraps=type(self).rows)
                        actual, tail = self.prefill._graph_prefill(rows, *args, prefix_layer=3, **kwargs)
                    finally:
                        _ACTIVE.reset(token)
                    rows.assert_called_once()
                    self.assertTrue(torch.equal(original, x))
                    self.assertTrue(actual.is_contiguous())
                    self.assertTrue(torch.equal(expected, actual))
                    self.assertTrue(torch.equal(last, tail))
                    calls = prefix.save_recurrent.call_args_list
                    self.assertEqual([c.args[:2] for c in calls], [(3, i) for i in range(64, length + 64, 64)])
                    self.assertTrue(torch.equal(calls[-1].args[2], last))

    def test_implicit_zero_prefix_and_continuation_each_match_stock(self):
        import sys
        from pathlib import Path
        from unittest.mock import patch

        torch = self.torch
        with patch.object(sys, "path", [str(Path(self.prefill.__file__).parent), *sys.path]):
            from compare_room_prefix import _ACTIVE

        generator = torch.Generator(device="cuda").manual_seed(1327)
        with torch.inference_mode():
            for length in (65, 128, 173):
                with self.subTest(length=length):
                    q, k, v = (torch.randn((1, length, 32, 128), device="cuda", dtype=torch.bfloat16,
                                           generator=generator) for _ in range(3))
                    g = -torch.rand(q.shape[:-1], device="cuda", generator=generator)
                    args = (q, k, v, g, g.sigmoid().bfloat16())
                    opts = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
                    # Match each stock call's input shape. Stock itself can round
                    # differently when the same sequence is split across calls.
                    start = tuple(x[:, :64] for x in args)
                    suffix = tuple(x[:, 64:] for x in args)
                    stock = self.prefill.torch_chunk_gated_delta_rule
                    expected, final = stock(*args, **opts)
                    head, snapshot = stock(*start, **opts)
                    suffix_out, resumed = stock(*suffix, initial_state=snapshot, **opts)
                    prefix = Mock()
                    token = _ACTIVE.set(prefix)
                    try:
                        rows = Mock(wraps=type(self).rows)
                        first, state = self.prefill._graph_prefill(
                            rows, *start, prefix_layer=3, **opts
                        )
                        prefix.save_recurrent.assert_called_once_with(3, 64, state)
                        self.assertTrue(torch.equal(head, first))
                        self.assertTrue(torch.equal(snapshot, state))
                        rest, tail = self.prefill._graph_prefill(
                            rows, *suffix, initial_state=state, prefix_layer=3, **opts
                        )
                        entire, end = self.prefill._graph_prefill(rows, *args, prefix_layer=3, **opts)
                    finally:
                        _ACTIVE.reset(token)
                    self.assertEqual(rows.call_count, 3)
                    self.assertTrue(torch.equal(suffix_out, rest))
                    self.assertTrue(torch.equal(resumed, tail))
                    self.assertTrue(torch.equal(expected, entire))
                    self.assertTrue(torch.equal(final, end))

    def test_scaled_layout_retains_fp32_products_and_masks_extreme_decay(self):
        torch = self.torch
        generator = torch.Generator(device="cuda").manual_seed(1540)
        with torch.inference_mode():
            for length, normalize in product((63, 64, 65, 257), (True, False)):
                with self.subTest(length=length, normalize=normalize):
                    x = torch.randn((1, length, 32, 384), generator=generator, device="cuda",
                                    dtype=torch.bfloat16).mul_(0.125)
                    q, k, v = x.chunk(3, dim=-1)
                    # exp of the unmasked upper triangle can overflow. Those
                    # entries must not affect any of the returned elements.
                    decay = torch.full(q.shape[:-1], -4.0, dtype=torch.float32, device="cuda")
                    beta = torch.rand(decay.shape, generator=generator, device="cuda", dtype=torch.bfloat16)
                    inputs = (q, k, v, decay, beta)
                    opts = {"use_qk_l2norm_in_kernel": normalize}
                    stock, _ = self.prefill.torch_chunk_gated_delta_rule(*inputs, **opts)
                    result, _ = self.prefill._graph_prefill(self.rows, *inputs, **opts)
                    self.assertTrue(torch.isfinite(result).all())
                    self.assertTrue(torch.equal(stock.view(torch.int16), result.view(torch.int16)))

    def test_larger_batches_use_stock_prefill(self):
        torch = self.torch
        with torch.inference_mode():
            q, k, v = (torch.ones((5, 17, 32, 128), device="cuda", dtype=torch.bfloat16) for _ in range(3))
            decay = -torch.ones(q.shape[:-1], device=q.device, dtype=q.dtype)
            args = (q, k, v, decay, decay.sigmoid())
            rows = Mock(side_effect=AssertionError("unsupported batch"))
            stock, _ = self.prefill.torch_chunk_gated_delta_rule(*args, use_qk_l2norm_in_kernel=True)
            actual, _ = self.prefill._graph_prefill(rows, *args, use_qk_l2norm_in_kernel=True)
            rows.assert_not_called()
            self.assertTrue(torch.equal(stock, actual))

    def test_chunk_boundaries_and_recurrent_state(self):
        torch = self.torch
        generator = torch.Generator(device="cuda").manual_seed(10851)

        def random_tensor(shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

        with torch.inference_mode():
            reference = self.prefill._RowGraphs()
            for length in (1, 63, 64, 65, 129, 510, 925, 1171, 1701, 2048):
                q, k, v = (random_tensor((1, length, 32, 128)) for _ in range(3))
                g = -random_tensor(q.shape[:-1]).abs()
                beta = random_tensor(q.shape[:-1]).sigmoid()
                states = [None]
                if length <= 129:
                    states.append(random_tensor((1, 32, 128, 128)).float())
                for state in states:
                    for final in ((False, True) if length <= 129 else (False,)):
                        options = dict(initial_state=state, output_final_state=final, use_qk_l2norm_in_kernel=True)
                        with self.subTest(length=length, has_state=state is not None, final=final):
                            expected, tail = self.prefill._graph_prefill(reference, q, k, v, g, beta, **options)
                            actual, last = self.prefill._graph_prefill(self.rows, q, k, v, g, beta, **options)
                            self.assertTrue(torch.equal(expected, actual))
                            if final:
                                self.assertTrue(torch.equal(tail, last))
                            else:
                                self.assertIsNone(last)


if __name__ == "__main__":
    unittest.main()

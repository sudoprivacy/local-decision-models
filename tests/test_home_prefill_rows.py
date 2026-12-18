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


    def test_stateless_chunk_boundary_options(self):
        from scripts.compare_scene_boundaries import check_boundaries
        device = self.torch.device("cuda", 0)
        gen = self.torch.Generator(device=device).manual_seed(834)
        self.assertEqual(check_boundaries(self.torch, self.prefill, self.prefill._graph_prefill, self.rows,
                                          generator=gen, device=device), 120)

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
                            if state is not None or final:
                                check, cached = self.prefill._graph_prefill(
                                    self.rows, q, k, v, g, beta, skip_unused_tail=True, skip_zero_prefix=True, **options
                                )
                                self.assertTrue(torch.equal(check, expected))
                                self.assertTrue(torch.equal(tail, cached) if final else cached is None)
                            if final:
                                self.assertTrue(torch.equal(tail, last))
                            else:
                                self.assertIsNone(last)


if __name__ == "__main__":
    unittest.main()

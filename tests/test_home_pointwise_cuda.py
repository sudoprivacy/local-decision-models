"""GB10 checks for the opt-in pointwise operators in the residential worker."""

import unittest
from types import SimpleNamespace


class PointwiseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GB10":
            raise unittest.SkipTest("Requires the office GB10 runtime")
        import cupy
        from transformers.models.qwen3_5 import modeling_qwen3_5

        from scripts import home_gb10_pointwise

        cls.torch = torch
        cls.qwen = modeling_qwen3_5
        cls.device = torch.device("cuda", 0)
        cls.ops = home_gb10_pointwise._Kernels(cupy, cls.device)

    def test_row_norm_bitwise_on_both_streams_and_reduction_boundaries(self):
        import cupy

        from scripts.home_gb10_pointwise import _Kernels, _row_eligible

        torch = self.torch
        gen = torch.Generator(device=self.device).manual_seed(2646)
        original = torch.cuda.current_stream()
        with torch.inference_mode():
            fast = _Kernels(cupy, self.device, row_norms=True)
            for stream in (torch.cuda.Stream(), original):
                stream.wait_stream(original)
                with torch.cuda.stream(stream):
                    for width, limit in [(128, 32768), (4096, 2048)]:
                        weight = torch.randn((width,), device=self.device, generator=gen,
                                             dtype=torch.float32 if width == 128 else torch.bfloat16)
                        for n in (1, 13, 15, 16, 17, 31, 37, 88, 177, 257, 956, limit, limit + 1):
                            x = torch.randn((n, width), device=self.device, generator=gen, dtype=torch.bfloat16)
                            x[::3, ::11] *= 37
                            x[1::7] *= 1e-6
                            x[2::11] = 0
                            gate = None if width == 4096 else x.roll(7, dims=-1)
                            if gate is not None:
                                gate[0, :4] = torch.tensor([-88.5, -88, -87.5, -86.5], device=self.device)
                            self.assertEqual(_row_eligible(x, weight, gate), 16 <= n <= limit)
                            expected = self.ops.norm(x, weight, 1e-6, gate)
                            actual = fast.norm(x, weight, 1e-6, gate)
                            self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)),
                                            (n, width))
                original.wait_stream(stream)

    def test_causal_silu_keeps_batch_boundaries_and_bf16_rounding(self):
        from scripts.home_gb10_pointwise import _check_conv, _wrap_conv

        torch = self.torch
        gen = torch.Generator(device=self.device).manual_seed(2554)
        with torch.inference_mode():
            ops = self.ops
            ops.causal = ops.module.get_function("causal_silu")
            conv = torch.nn.Conv1d(8192, 8192, 4, padding=3, groups=8192, bias=False,
                                   dtype=torch.bfloat16, device=self.device).eval()
            conv.weight.normal_(generator=gen)
            _check_conv(ops, conv)
            fused = _wrap_conv(ops, conv)
            for length in (1, 2, 3, 4, 79, 84, 88, 128, 167, 177, 207, 256):
                raw = torch.randn((3, length, 8192), dtype=torch.bfloat16, device=self.device, generator=gen)
                raw[0, -1].mul_(64)
                raw[1].zero_()
                for x in (raw.transpose(1, 2), raw.transpose(1, 2).contiguous()):
                    expected = torch.nn.functional.silu(conv(x)[:, :, :length])
                    actual = fused(x=x, weight=conv.weight.squeeze(1), bias=None, activation="silu", seq_idx=None)
                    self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)),
                                    (length, x.stride()))

    def test_gated_rms_matches_even_at_tiny_negative_activations(self):
        torch = self.torch
        generator = torch.Generator(device=self.device).manual_seed(2455)
        with torch.inference_mode():
            x = torch.randn((128, 128), device=self.device, dtype=torch.bfloat16, generator=generator)
            gate = torch.randn(x.shape, device=self.device, dtype=x.dtype, generator=generator).mul_(32)
            gate[:, :4] = torch.tensor([-88.5, -88.0, -87.5, -86.5], device=self.device)
            w = torch.randn(128, device=self.device, generator=generator)
            layer = SimpleNamespace(weight=w, variance_epsilon=1e-6)
            expected = self.qwen.Qwen3_5RMSNormGated.forward(layer, x, gate)
            actual = self.ops.norm(x, w, layer.variance_epsilon, gate)
            self.assertTrue(torch.equal(expected.view(torch.int16), actual.view(torch.int16)))

    def test_rms_and_product_across_worker_streams(self):
        torch = self.torch
        generator = torch.Generator(device=self.device).manual_seed(2456)
        with torch.inference_mode():
            layer = self.qwen.Qwen3_5RMSNorm(4096, eps=1e-6).to(self.device, dtype=torch.bfloat16)
            layer.weight.normal_(generator=generator)
            original = torch.cuda.current_stream()
            for stream in (torch.cuda.Stream(), original):
                stream.wait_stream(original)
                with torch.cuda.stream(stream):
                    x = torch.randn((2, 207, 4096), device=self.device, dtype=torch.bfloat16, generator=generator)
                    actual = self.ops.norm(x, layer.weight, layer.eps)
                    self.assertTrue(torch.equal(actual.view(torch.int16), layer(x).view(torch.int16)))
                    a = torch.randn((7, 12288), device=self.device, dtype=torch.bfloat16, generator=generator)
                    b = a.roll(5, dims=-1)
                    a.mul_(32)
                    expected = torch.nn.functional.silu(a) * b
                    self.assertTrue(torch.equal(self.ops.multiply(a, b).view(torch.int16), expected.view(torch.int16)))
                original.wait_stream(stream)

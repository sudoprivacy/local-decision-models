from unittest.mock import patch

import pytest
import torch

from scripts.home_jev_choice_readout import compact_choice_scores


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("verbalizer_ids", torch.tensor([1, 8, 5, 0]))
        self.register_buffer("bias", torch.tensor([0.2, 0.4, -0.9, 0.3]))

    def forward(self, hidden, logits, meta):
        values = logits[:, -1, :].float().log_softmax(-1)[:, self.verbalizer_ids]
        return ((values + self.bias) / meta["temperature"]).softmax(-1)


def test_compact_readout_uses_current_slot_map_and_original_calibration():
    head = Head()
    projection = torch.nn.Linear(8, 20, bias=False)
    generator = torch.Generator().manual_seed(97)
    hidden = torch.randn((2, 11, 8), generator=generator)
    with torch.no_grad():
        projection.weight.copy_(torch.randn(projection.weight.shape, generator=generator))
    original_ids = head.verbalizer_ids
    for ids, temperature in [([1, 8, 5, 0], 0.6), ([4, 19, 11, 6], 1.7)]:
        original_ids.copy_(torch.tensor(ids))
        frame = {"temperature": temperature}
        expected = head(hidden, projection(hidden), frame)
        got = compact_choice_scores(head, projection, hidden, frame)
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-7)
        assert head.verbalizer_ids is original_ids and original_ids.tolist() == ids
    with patch.object(head, "forward", side_effect=ValueError("invalid choice metadata")):
        with pytest.raises(ValueError, match="invalid choice metadata"):
            compact_choice_scores(head, projection, hidden, frame)
    assert head.verbalizer_ids is original_ids

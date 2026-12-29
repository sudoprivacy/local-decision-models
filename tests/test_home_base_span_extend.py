"""Bounded, synthetic checks for extending a frozen omission tagger."""

from pathlib import Path

import pytest
import torch

from ldm import home_base as h


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_span_extend as extension
    import home_base_target_spans as spans

    room = h.Room("演练间", (h.Device("壁灯", "lamp"),))
    records = [
        (spans.encode(room, "壁灯开么"), []),
        (spans.encode(room, "关壁灯和风扇么"), [(4, 6, spans.EXTRA)]),
        (spans.encode(room, "风扇旁的壁灯开么"), [(0, 2, spans.CONTEXT)]),
    ]
    chars = tuple(c for c in spans.vocabulary([r for r, _ in records]) if c != "么")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(521)
        parent = spans.Tagger(chars).eval()
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield extension, parent, records, dict(seed=43, steps=2, size=4, seconds=30)
    finally:
        torch.set_num_threads(before)


def test_frozen_rows_keep_their_meaning_after_resort(demo):
    api, parent, records, opts = demo
    snapshot = {k: v.clone() for k, v in parent.state_dict().items()}
    state = torch.random.get_rng_state()
    updated, chars = api.fit_added_symbols(parent, records, **opts)
    assert set(chars) - parent.lookup.keys() == {"么"}
    assert not updated.training and torch.equal(state, torch.random.get_rng_state())
    for key, old in parent.state_dict().items():
        assert torch.equal(snapshot[key], old)
        result = updated.state_dict()[key]
        if key == "embed.weight":
            assert not torch.equal(result[updated.lookup["么"]], old[api.UNKNOWN])
            result = result[list(range(api.FIRST)) + [updated.lookup[c] for c in sorted(parent.lookup)]]
        assert torch.equal(old, result)
    repeat, _ = api.fit_added_symbols(parent, records, **opts)
    assert torch.equal(repeat.embed.weight, updated.embed.weight)
    with pytest.raises(ValueError, match="no_new_symbols"):
        api.fit_added_symbols(updated, records, **opts)


@pytest.mark.parametrize("bad", [dict(steps=0), dict(size=129), dict(seed=False), dict(seconds=301)])
def test_invalid_extension_limits(demo, bad):
    api, parent, records, opts = demo
    with pytest.raises(ValueError, match="invalid_limits"):
        api.fit_added_symbols(parent, records, **{**opts, **bad})


def test_invalid_parent_or_incomplete_labels(demo):
    api, parent, records, opts = demo
    with pytest.raises(ValueError, match="invalid_span_parent"):
        api.fit_added_symbols(parent.train(), records, **opts)
    with pytest.raises(ValueError, match="missing_span_class"):
        api.fit_added_symbols(parent.eval(), records[:2], **opts)
    with torch.no_grad():
        parent.embed.weight[0, 0] = torch.nan
    with pytest.raises(ValueError, match="invalid_span_parent"):
        api.fit_added_symbols(parent, records, **opts)

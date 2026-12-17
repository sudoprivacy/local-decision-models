from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from compare_room_prefix import (  # noqa: E402
    _ACTIVE,
    PrefixPair,
    cut_for,
    eligible,
    same_prefix,
)


def row(n=960):
    return dict(input_ids=torch.arange(n).view(1, -1), attention_mask=torch.ones(1, n, dtype=torch.long),
                position_ids=torch.arange(n).view(1, 1, -1).expand(4, 1, -1).clone())


@pytest.mark.parametrize("n", [0, 63, 512, 639, 640, 801, 1024, 2048, 2049])
def test_room_cut_stays_on_a_complete_recurrent_chunk(n):
    k = cut_for(n)
    if 640 <= n <= 2048:
        assert k % 64 == 0 and n - 288 < k <= n - 224
    else:
        assert k == 0


@pytest.mark.parametrize("n,original,candidate", [
    (639, 0, 0), (1119, 832, 832), (1120, 896, 832), (1127, 896, 832), (1128, 896, 896), (2049, 0, 0),
])
def test_only_a_boundary_in_the_last_eight_tokens_moves(n, original, candidate):
    assert cut_for(n) == original and cut_for(n, lamp_probe=True) == candidate


@pytest.mark.parametrize("power,match", [(False, True), (True, True), (None, True), (False, False)])
@torch.inference_mode()
def test_new_boundary_requires_known_power_and_tensor_match(power, match):
    pair = PrefixPair(SimpleNamespace(active_adapters=["default"], training=False), lamp_probe=True)
    source = row(1121)
    pair.phase, pair.changed_boundary, pair.adapter = "second", True, ("default",)
    pair.cut = cut_for(1121, lamp_probe=True)
    pair.inputs = {k: v[..., :pair.cut].clone() for k, v in source.items()}
    pair.review_power = power
    pair.cache = object()
    later = row(998)
    later["input_ids"][..., 891 if match else 831:] += 1
    received = pair.apply(lambda **kw: kw, **later)
    assert pair.phase == "spent"
    assert pair.reused == (832 if match and power is not None else 0)
    assert ("past_key_values" in received) == bool(pair.reused)
    assert "past_key_values" not in pair.apply(lambda **kw: kw, **later)


@torch.inference_mode()
def test_unsupported_shapes_do_not_reuse():
    src = row()
    assert eligible((), src)
    assert not eligible((1,), src)
    for key in ("inputs_embeds", "pixel_values", "past_key_values", "cache_position", "unknown"):
        assert not eligible((), {**src, key: object()})
    assert not eligible((), row() | {"input_ids": torch.ones(2, 960)})
    src["attention_mask"][0, 0] = 0
    assert not eligible((), src)


@pytest.mark.parametrize("key", ["input_ids", "attention_mask", "position_ids"])
def test_prefix_requires_each_actual_tensor_to_match(key):
    src = row()
    k = cut_for(960)
    saved = {n: v[..., :k].clone() for n, v in src.items()}
    other = row(901)
    assert same_prefix(saved, other, k)
    other[key][..., k] += 1
    assert same_prefix(saved, other, k)
    other[key][..., k - 1] += 1
    assert not same_prefix(saved, other, k)
    assert not same_prefix(saved, row(k + 1), k)


class KV:
    def crop(self, size):
        self.length = size

    def get_seq_length(self):
        return self.length


@pytest.mark.parametrize("miss", ["", "role", "position", "token"])
@torch.inference_mode()
def test_one_shot_cache_and_fallback(miss):
    model = SimpleNamespace(active_adapters=["default"], training=False)
    pair = PrefixPair(model)
    source = row()
    cut = cut_for(960)
    kv = KV()
    layer = SimpleNamespace(conv_states=torch.zeros(1, 7, 4), recurrent_states=torch.zeros(1, 3, 2, 2))
    cache = SimpleNamespace(layers=[kv, layer], get_seq_length=kv.get_seq_length)
    projected = torch.arange(960 * 7).view(1, 960, 7)
    recurrent = torch.randn(1, 3, 2, 2)

    def first(**inputs):
        assert _ACTIVE.get() is pair and pair.phase == "first" and inputs["use_cache"]
        assert torch.equal(inputs["input_ids"], source["input_ids"])
        pair.save_conv(1, 4, None, None, projected)
        pair.save_recurrent(1, cut, recurrent)
        return SimpleNamespace(past_key_values=cache)

    pair.apply(first, **source)
    assert _ACTIVE.get() is None and pair.cache is cache
    assert kv.length == cut
    assert layer.recurrent_states is recurrent
    assert torch.equal(layer.conv_states, projected[:, cut - 4:cut].transpose(1, 2))
    later = row(917)
    if miss == "role":
        model.active_adapters = ["other"]
    elif miss == "position":
        later["position_ids"][0, 0, cut - 1] += 1
    elif miss == "token":
        later["input_ids"][0, 0] += 1
    received = pair.apply(lambda **x: x, **later)
    assert _ACTIVE.get() is None
    assert pair.cache is None and not pair.inputs and pair.phase == "spent"
    if miss:
        assert pair.reused == 0 and "past_key_values" not in received
        assert received["input_ids"].shape[-1] == 917
    else:
        assert pair.reused == cut and received["past_key_values"] is cache
        assert received["input_ids"].shape[-1] == 917 - cut
        assert received["position_ids"].shape[-1] == 917 - cut
        assert received["attention_mask"].shape[-1] == 917
    third = pair.apply(lambda **x: x, **later)
    assert "past_key_values" not in third


@torch.inference_mode()
def test_no_cache_left_on_failure():
    pair = PrefixPair(SimpleNamespace(active_adapters=["default"], training=False))

    def fail(**inputs):
        assert _ACTIVE.get() is pair
        raise ValueError("stop")

    with pytest.raises(ValueError, match="stop"):
        pair.apply(fail, **row())
    assert not pair.inputs and pair.cache is None and _ACTIVE.get() is None

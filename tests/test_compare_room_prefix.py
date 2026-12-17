from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from compare_room_prefix import (  # noqa: E402 - needs torch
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
        assert k % 64 == 0 and n - 352 < k <= n - 288
    else:
        assert k == 0


@pytest.mark.parametrize("length,expected", [(1118, 768), (1120, 832), (1121, 832), (1127, 832)])
def test_room_action_reuses_only_the_matching_part_of_the_target_question(length, expected):
    target = row(length)
    action = row(length - 123)
    action["input_ids"][..., length - 230:] += 1
    cut = cut_for(length)
    assert cut == expected
    saved = {k: v[..., :cut].clone() for k, v in target.items()}
    assert same_prefix(saved, action, cut)
    action["input_ids"][..., cut - 1] += 1
    assert not same_prefix(saved, action, cut)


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

import pytest

from ldm.mentor import power_binding as binding


def original(raw):
    state = {"员工原话": raw, "设备当前电源": "关"}
    question = "这句话现在是否要求改变灯的电源状态？"
    choices = {"power": "现在接通电源", "other": "其他"}
    return (state, question, choices), (state, question, dict(reversed(choices.items())))


ROOM = ("灯带1", "灯带2", "射灯", "壁灯")
RAW = "只打开灯带1，灯带2不要动"


@pytest.mark.parametrize("explicit", [False, True])
def test_same_request_asked_about_each_target_without_disclosing_a_label(explicit):
    for name in ROOM[:2]:
        rows = binding.prompt_batch(binding.targeted(RAW, ROOM, name, source=original, explicit=explicit))
        a, b = rows
        assert a["state"] == b["state"] == {"员工原话": RAW, "设备当前电源": "关", "选中灯具": name}
        assert tuple(a["question"]) == ("question", "options")
        assert a["codes"] == b["codes"][::-1] == ["power", "other"]
        assert a["question"]["options"] == b["question"]["options"][::-1]
        assert a["question"]["question"] == b["question"]["question"]
        if explicit:
            assert name in a["question"]["question"]
            assert all(name in option for option in a["question"]["options"])
        else:
            assert a["question"] == binding.prompt_batch(original(RAW))[0]["question"]


@pytest.mark.parametrize("text, name", [(RAW, "射灯"), ("打开灯带10和壁灯", "灯带1"), ("只开壁灯", "壁灯")])
def test_never_substitute_a_different_lamp(text, name):
    with pytest.raises(ValueError):
        binding.targeted(text, ROOM, name, source=original)


def test_do_not_mix_a_prior_question_or_reuse_same_order():
    first, second = original(RAW)
    for left, right in ((first, first), (first, original("另一句")[1]), (original("另一句")[0], second)):
        with pytest.raises(ValueError):
            binding.targeted(RAW, ROOM, ROOM[0], source=lambda _: (left, right))


def test_indeterminate_is_never_a_confirmed_vote():
    for pair in (["power", "other"], [None, "power"], ["other", None], [None, None]):
        assert binding.decision(pair) is None
    for v in ("other", "power"):
        assert binding.decision([v, v]) == v
    for invalid in (["power"], ["power", "on"], "power", [True, True]):
        with pytest.raises(ValueError):
            binding.decision(invalid)

import json
from dataclasses import replace

import pytest

from ldm.mentor import scope_student as st

ROOM = ("吊灯", "壁灯", "柜灯", "夜灯")
TEXT = "除了夜灯还有壁灯，剩下的一起打开"
PLAN = {n: "on" if n in {"吊灯", "柜灯"} else "preserve" for n in ROOM}


def provide(codes):
    def scores(batch):
        assert len(batch) == 4
        for s, q in batch:
            assert s["用户原话"] == TEXT and set(s) == {"用户原话", "当前房间"}
            assert "gold" not in q
        return [
            [float(i == k) for i in range(len(q["options"]))] for k, (_, q) in zip(codes, batch, strict=True)
        ], 512

    return scores


def test_exact_training_batch_and_reconstruction():
    rows = st.training_rows(TEXT, ROOM, PLAN)
    assert len(rows) == 4
    keys = [r["questions"][0]["gold"] for r in rows]
    assert keys == [0, 2, 2, 0]
    assert all(json.loads(r["state"])["用户原话"] == TEXT for r in rows)
    vote = st.score(TEXT, ROOM, provide(keys))
    assert st.proposal(TEXT, ROOM, vote) == PLAN
    assert vote.elapsed_ms == 512
    assert st.proposal(TEXT, ROOM, st.score(TEXT, ROOM, provide([0, 1, 0, 1]))) == {
        "夜灯": "off",
        "壁灯": "on",
        "柜灯": "off",
        "吊灯": "off",
    }
    stop = st.training_rows(TEXT, ROOM, "stop")
    assert [r["questions"][0]["gold"] for r in stop] == [1, 3, 3, 3]


@pytest.mark.parametrize("codes", [(1, 0, 0, 1), (0, 3, 2, 0), (0, 2, 3, 1), (0, 2, 2, 3), (0, 2, 2, 2)])
def test_all_parts_required(codes):
    assert st.proposal(TEXT, ROOM, st.score(TEXT, ROOM, provide(codes))) is None


@pytest.mark.parametrize(
    "target",
    [
        None,
        {},
        True,
        {"夜灯": "off"},
        dict.fromkeys(ROOM, "preserve"),
        PLAN | {"吊灯": "off"},
        PLAN | {"壁灯": "stop"},
        PLAN | {"射灯": "on"},
    ],
)
def test_reject_missing_unclear_or_split_labels(target):
    with pytest.raises(ValueError):
        st.training_rows(TEXT, ROOM, target)


def test_input_and_role_binding():
    vote = st.score(TEXT, ROOM, provide((0, 2, 2, 0)))
    with pytest.raises(ValueError):
        st.questions(TEXT, ROOM[1:])
    with pytest.raises(ValueError):
        st.proposal(TEXT + "吧", ROOM, vote)
    with pytest.raises(ValueError):
        st.proposal(TEXT, ROOM[::-1], vote)
    with pytest.raises(ValueError):
        st.proposal(TEXT, ROOM, replace(vote, votes=("operate", "on", "on", "bright")))
    with pytest.raises(ValueError):
        st.proposal(TEXT, ROOM, replace(vote, votes=("operate", "on")))
    assert st.proposal(TEXT, ROOM, replace(vote, votes=("operate", "on", None, "on"))) is None

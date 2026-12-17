"""The optional command protocol interprets one nomination and cannot run a scene."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import home_decision_provider as hp
from home_room_request_purpose import purpose_question

SCENE = {"id": "a", "name": "闭店收尾", "description": "关闭灯带"}
SECOND = {"id": "b", "name": "准备开门", "description": "打开灯带"}
CAT = {"revision": "3" * 64, "scenes": [SCENE, SECOND]}
RAW = "  咱们闭店收尾吧  "


def parse(raw=RAW, **extra):
    payload = {"catalog": CAT, "scene_id": "a", **extra}
    return hp.read_observation([
        {"role": "system", "content": hp.SCENE_COMMAND_PREFIX + json.dumps(payload)},
        {"role": "user", "content": raw},
    ])["scene_command"]


@pytest.mark.parametrize("raw", ["闭店收尾", "准备开门", "闭店收尾和准备开门", "闭店收尾再闭店收尾", None])
def test_title_alone_and_ambiguous_commands_are_not_the_same_protocol(raw):
    with pytest.raises(ValueError):
        parse(raw)


@pytest.mark.parametrize("bad", [{"scene_id": "c"}, {"scene_id": 1}, {"signature": 3},
                                 {"catalog": {**CAT, "revision": "bad"}}])
def test_no_substitute_scene_or_grant(bad):
    with pytest.raises(ValueError):
        parse(**bad)


def decide(answers, guards=None):
    frame = parse()
    assert frame == {"revision": CAT["revision"], "scene": SCENE}
    scorer = object.__new__(hp.Scorer)
    scorer.args = SimpleNamespace(purpose_adapter="scope", scene_intent_adapter="intent")

    def vote(specs, role):
        assert all(RAW in state.values() for state, _, _ in specs)
        if role == "purpose":
            assert specs[0] == purpose_question(RAW)
            assert len(specs) == 5
            for state, _, _ in specs[1:]:
                assert SCENE["name"] in state.values()
            return iter(answers), 113
        assert role == "default" and guards is not None and len(specs) == 4
        return iter(guards), 41

    scorer.option_votes = Mock(side_effect=vote)
    response = scorer.review_scene_request(RAW, frame)
    assert scorer.option_votes.call_count == (1 if guards is None else 2)
    purpose = response.pop("purpose")
    assert response == dict(scene_id="a", revision=CAT["revision"], executed=False, mode="advice",
                            model=hp.MODEL, inference_ms=113 if guards is None else 154)
    return purpose


@pytest.mark.parametrize("votes,expected", [
    (["operate", "operate", "now", "self", "now"], "operate"),
    (["operate", "operate", "now", "relay", "now"], "unresolved"),
    (["operate", "operate", "now", "self", "later"], "unresolved"),
    (["operate", "operate", "wait", "self", "now"], "unresolved"),
    (["rule", "operate", "now", "self", "now"], "rule"),
    (["rule", "rule", "wait", "relay", "later"], "unresolved"),
    (["help", "operate", "now", "self", "now"], "help"),
    (["read", "operate", "now", "self", "now"], "read"),
    (["text", "operate", "now", "self", "now"], "text"),
    (["hold", "hold", "now", "self", "now"], "unresolved"),
    (["hold", "operate", "wait", "self", "now"], "unresolved"),
    (["hold", "operate", "now", "self", "none"], "unresolved"),
    (["hold", "operate", "now", "relay", "now"], "unresolved"),
    (["hold", "operate", "now", "self"], "unresolved"),
    ([], "unresolved"),
])
def test_recipient_time_and_purpose(votes, expected):
    assert decide(votes) == expected


@pytest.mark.parametrize("review,expected", [
    (["direct", "闭店收尾", "run", "plain"], "operate"),
    (["relate", "闭店收尾", "run", "plain"], "unresolved"),
    (["direct", "闭店收尾吧", "run", "plain"], "unresolved"),
    (["direct", "闭店收尾", "other", "plain"], "unresolved"),
    (["direct", "闭店收尾", "run", "changed"], "unresolved"),
    (["direct", "闭店收尾", "run"], "unresolved"),
])
def test_disagreement_requires_complete_second_review(review, expected):
    assert decide(["hold", "operate", "now", "self", "now"], review) == expected

from pathlib import Path

import pytest


def test_sensor_reuse_keeps_selected_reading_and_full_question_and_excludes_other_votes(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import home_decision_provider as preview
    import home_joint_ballot
    import home_target_score

    scorer = object.__new__(preview.Scorer)
    scorer.engine = SimpleNamespace(template=SimpleNamespace(truncation_strategy="left"))
    scorer.room_adapters = SimpleNamespace(select=Mock())
    scorer.ensure_loaded = Mock()
    scorer.args = SimpleNamespace()
    state = {"员工原话": "传感器亮不亮", "设备": "传感器1", "当前状态": {"照度": 12}}
    question = {"question": "读取什么", "options": ["照度", "移动", "澄清"]}
    actions = ["read_lux", "read_motion", "clarify"]
    original = Mock(return_value={"probabilities": [0.2, 0.7, 0.1], "latency_ms": 15})
    monkeypatch.setattr(home_target_score, "score_options", original)
    scores = iter([[0.8, 0.1, 0.1], [0.5, 0.5, 0.0]])
    calls = []

    def exact(engine, adapters, row, score):
        assert engine is scorer.engine and adapters is scorer.room_adapters
        assert engine.template.truncation_strategy == "raise" and score is home_target_score.score_option_rows
        assert row == (state, question)
        calls.append(row[0]["当前状态"]["照度"])
        result = SimpleNamespace(message=SimpleNamespace(content=[{"probs": next(scores)}]))
        return [SimpleNamespace(choices=[result])], 4.6

    monkeypatch.setattr(home_joint_ballot, "score_sensor_row", exact)
    assert scorer.choose(state, question, actions, require_full_input=True) == ("read_motion", 15)
    scorer.args.reuse_sensor_detail = True
    assert scorer.choose(state, question, actions, require_full_input=True) == ("read_lux", 5)
    assert scorer.engine.template.truncation_strategy == "left"
    state["当前状态"]["照度"] = 20
    with pytest.raises(preview.TiedDecision):
        scorer.choose(state, question, actions, require_full_input=True)
    assert scorer.engine.template.truncation_strategy == "left"
    scorer.choose(state, question, actions)
    scorer.choose(state, question, actions, require_full_input=True, purpose=True)
    scorer.choose(state, question, actions, require_full_input=True, dense_read_json=True)
    scorer.choose(state, question, ["turn_on", "turn_off", "clarify"], require_full_input=True)
    scorer.choose({**state, "网关读取时间": "now"}, question, actions, require_full_input=True)
    assert original.call_count == 6 and calls == [12, 20]
    with pytest.raises(StopIteration):
        scorer.choose(state, question, actions, require_full_input=True)
    assert scorer.engine.template.truncation_strategy == "left"

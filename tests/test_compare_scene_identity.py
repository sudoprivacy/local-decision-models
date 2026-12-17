import pytest
from compare_scene_identity import comparisons, identity_specs, summarize


def test_identity_questions_keep_utterance_and_refer_to_the_registered_object():
    seen = set()
    for _i, _j, _group, title, raw in comparisons():
        assert raw not in seen
        seen.add(raw)
        assert raw.count(title) == 1
        specs = identity_specs(raw, title)
        assert len(specs) == 4
        for state, _question, choices in specs:
            assert title in state.values() and raw in state.values()
            assert set(choices) == {"original", "different"}
    assert len(seen) == 156
    for bad in ("", None, "落日", "闭馆还是闭馆？"):
        with pytest.raises(ValueError):
            identity_specs(bad, "闭馆")


def sample():
    return [
        dict(i=i, j=j, tag=group, route="run_scene", purpose="operate", pt=[30, 40], total=420,
             review={name: [["original"] * 4, 100] for name in ("default", "purpose")})
        for i, j, group, _, _ in comparisons()
    ]


def test_report_separates_existing_rejections_ties_and_review_votes():
    rows = sample()
    rows[0].update(purpose="na", route="delegate", pt=[0, 0])
    rows[1]["review"]["purpose"][0] = []
    rows[2]["review"]["purpose"][0][1] = "different"
    result = summarize(reversed(rows))
    assert result["original"]["operate"] == 59
    assert result["original"]["purpose"]["unresolved"] == 1
    assert result["original"]["purpose"]["retained_by_question"] == [58, 57, 58, 58]
    assert result["original"]["purpose"]["unanimous"] == 57
    assert result["variant"]["purpose"]["unanimous"] == 60
    assert result["control"]["operate"] == 36


def test_no_partial_or_malformed_reports():
    rows = sample()
    for invalid in (rows[:-1], rows + [rows[0]], [{**rows[0], "route": "delegate"}, *rows[1:]]):
        with pytest.raises(ValueError):
            summarize(invalid)
    rows[1]["review"]["default"][0] = ["original"] * 3
    with pytest.raises(ValueError):
        summarize(rows)

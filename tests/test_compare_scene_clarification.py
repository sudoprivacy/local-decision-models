import pytest
from compare_scene_clarification import evidence, review_title

CATALOG = [dict(id="a", name="关店", description="关闭店内所有照明")]
VOTES = [("scene_intent", [True]), ("default", [None]), ("default", ["scene"])]
CONTEXT = ["operate", "now", "yes"]
REVIEW = ["direct", "关店", "run", "plain"]


def test_name_review_needs_a_model_nomination_and_a_single_registered_title():
    def review(raw="麻烦运行关店呀", catalog=CATALOG, route="clarify_scene", votes=VOTES):
        return review_title(raw, catalog, route, votes)

    assert review() == "关店"
    assert review(raw="关店") is None
    assert review(raw="关店或关店第二版") is None
    assert review(raw="运行下班离场") is None
    assert review(catalog=[]) is None
    assert review(catalog=[*CATALOG, dict(id="b", name="关店副本", description="快速关店")]) is None
    for route in ("delegate", "run_scene", "hold"):
        assert review(route=route) is None
    for votes in ([], VOTES[:-1], [("scene_intent", [1]), *VOTES[1:]],
                  [("scene_intent", [False]), *VOTES[1:]], [VOTES[0], ("default", ["tie"]), VOTES[2]],
                  [*VOTES[:2], ("default", ["unclear"])], [*VOTES[:2], ("default", ["devices"])]):
        assert review(votes=votes) is None


def test_vote_disagreement_is_distinct_from_complete_evidence():
    def assess(raw="麻烦运行关店呀", review=REVIEW, purpose="operate", timing="now", context=CONTEXT):
        return evidence(raw, "关店", review, purpose, timing, context)

    assert assess() == "concordant"
    assert assess(raw="运行关店", review=REVIEW[:-1]) == "concordant"
    for purpose in ("hold", "rule"):
        assert assess(purpose=purpose) == "timing_conflict"
    assert assess(purpose="text") == "other_purpose"
    for partial in (None, [], REVIEW[:-1], ["direct", "关店副本", "run", "plain"],
                    ["relate", "关店", "run", "plain"], ["direct", "关店", "run", "changed"]):
        assert assess(review=partial) == "name_or_speaker"
    for timing in ("unknown", "later", "other", None):
        assert assess(timing=timing) == "timing"
    for context in (["operate"], ["operate", "stop", "yes"], ["hold", "now", "yes"]):
        assert assess(context=context) == "context"
    with pytest.raises(ValueError):
        assess(raw="请运行别的场景")

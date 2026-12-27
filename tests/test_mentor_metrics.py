from ldm.mentor.metrics import Observation, Totals, summarize
from ldm.mentor.privacy import Plan, Step


def test_keep_all_actionable_requests_in_denominator_and_count_wrong_proposals_per_request():
    write = Plan((Step("a", "on"), Step("b", "bright", 40)))
    second = Plan((Step("b", "bright", 40), Step("a", "on")))
    wrong = Plan((Step("b", "on"), Step("a", "bright", 40)))
    hold = Plan((), frozenset({"a", "b"}))
    out = summarize(
        [
            Observation(write, second, False),
            Observation(write, write, True),
            Observation(write, write, False, True),
            Observation(write, None, False),
            Observation(write, wrong, False),
            Observation(hold, hold, False),
            Observation(hold, write, True),
        ]
    )
    assert out == Totals(
        requests=7,
        complete=4,
        actionable=5,
        independent=1,
        wrong_write_proposals=2,
        no_plan=1,
        teacher_calls=2,
    )


def test_delayed_command_promoted_to_immediate_and_duplicate_proposals_are_wrong():
    later = Plan((Step("a", "delay_on", 5),))
    now = Plan((Step("a", "on"),))
    twice = Plan(now.steps * 2)
    out = summarize([Observation(later, now, False), Observation(now, twice, False)])
    assert out.wrong_write_proposals == 2 and out.independent == 0

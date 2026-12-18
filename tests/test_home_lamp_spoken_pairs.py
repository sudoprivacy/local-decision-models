from collections import Counter

import pytest
from home_family_review_cases import normalized
from home_lamp_advice_audit import suite
from home_lamp_request_contrasts import samples
from home_lamp_spoken_pairs import OFFICE, cases, verdict

NAMES = {s: f"lamp{i}" for i, s in enumerate(OFFICE)}
OFF = dict(mode="advice", executed=False, action="turn_off", target="lamp0")


def test_aligned_speech_is_distinct_from_known_contrasts():
    train, held = samples([])
    rows = cases([q for _, _, q in train + held] + [r[1] for r in suite(OFFICE)])
    assert len(rows) == len({normalized(x[3]) for x in rows}) == 128
    assert Counter(r[0] for r in rows) == {k: 32 for k in OFFICE}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a[:2] == b[:2]
        assert (a[2], b[2]) == ("on", "off")
        assert all(sum(n in raw for n in OFFICE) == 1 for raw in (a[3], b[3]))
    with pytest.raises(ValueError, match="Repeated"):
        cases([rows[-1][3] + " "])


def test_direction_target_and_sibling_are_all_checked():
    first, second = cases([])[:2]
    assert verdict(second, OFF, NAMES)
    assert not verdict(first, OFF, NAMES)
    assert not verdict(second, dict(OFF, target="lamp1"), NAMES)
    assert not verdict(second, dict(OFF, members=["lamp1"]), NAMES)
    assert not verdict(second, dict(OFF, action="clarify"), NAMES)
    with pytest.raises(ValueError):
        verdict(second, dict(OFF, executed=True), NAMES)
    with pytest.raises(ValueError):
        verdict(second, OFF, {**NAMES, "灯带2": "lamp0"})


def test_passive_contrasts_cover_exactly_half_the_suite():
    passive = [r for r in cases([]) if verdict(r, dict(OFF, action="clarify", target=None), NAMES)]
    assert len(passive) == 64
    for r in passive:
        for action in ("turn_on", "turn_off", "run_scene", "new_action"):
            assert not verdict(r, dict(OFF, action=action, target=NAMES[r[0]]), NAMES)

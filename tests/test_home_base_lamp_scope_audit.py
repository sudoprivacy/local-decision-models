from dataclasses import replace
from pathlib import Path

import pytest


@pytest.fixture
def evidence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_lamp_scope_audit as audit

    row = audit.role.layout.Example("a" * 64, ("甲", "乙"), "b" * 64)
    v = audit.role.layout.roles.Votes(row.binding, 0.5, 0.7, -0.8, (-0.4, 0.6))
    readout = audit.role.Readout(row.binding, (v,) * 3)
    opinion = audit.dual.Opinion(row.binding, -0.5, -0.2, 0.2)
    return audit, row, readout, opinion


@pytest.mark.parametrize(
    "votes,same,ok",
    [
        (["one", "preserve", "on", "named_now"], True, True),
        (["one", "off", "on", "named_now"], True, True),
        (["one", "preserve", "off", "named_now"], False, False),
        (["one", "stop", "on", "named_now"], True, False),
        (["pair", "off", "on", "named_now"], True, False),
        (["one", "preserve", "on", "defer"], True, False),
        (["one", "preserve", None, "named_now"], False, False),
    ],
)
def test_one_requires_matching_original_direction(evidence, votes, same, ok):
    audit, row, readout, opinion = evidence
    assert audit.inspect(row, readout, opinion, votes) == audit.ScopeEvidence((1,), same, ok)


@pytest.mark.parametrize("field", ["first", "second", "review"])
def test_zero_has_no_interpretation(evidence, field):
    audit, row, readout, opinion = evidence
    missing = replace(opinion, **{field: 0.0})
    assert audit.inspect(row, readout, missing, ["one", "off", "on", "named_now"]).selected == ()


def test_both_requires_absence_of_single_proposal(evidence):
    audit, row, readout, opinion = evidence
    both = replace(opinion, first=0.2, review=0.1)
    votes = ["pair", "off", "on", "named_now"]
    assert audit.inspect(row, readout, both, votes).selected == ()
    other = replace(readout, faces=(replace(readout.faces[0], eligible=-1.0),) * 3)
    assert audit.inspect(row, other, both, votes) == audit.ScopeEvidence((0, 1), None, True)
    assert not audit.inspect(row, other, both, [*votes[:3], "hold"]).original_support


def test_do_not_join_mismatched_evidence(evidence):
    audit, row, readout, opinion = evidence
    votes = ["one", "preserve", "on", "named_now"]
    for changed in (replace(opinion, binding="c" * 64), replace(opinion, review=float("nan"))):
        with pytest.raises(ValueError, match="invalid_scope_audit"):
            audit.inspect(row, readout, changed, votes)
    with pytest.raises(ValueError):
        audit.inspect(row, readout, opinion, votes[:-1])

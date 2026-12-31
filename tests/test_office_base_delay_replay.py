"""Only private, pinned proposals may become synthetic timer trials."""

from dataclasses import replace

import pytest
from test_home_base_delay_local import api as api
from test_home_base_delay_local import setup_replay
from test_home_base_delay_local import source as source
from test_home_base_delay_semantics import frozen
from test_home_base_delay_semantics import sem as sem


@pytest.fixture
def sample(api, source, tmp_path, sem):
    import office_base_delay_replay as replay

    room = api._room(source)
    old = frozen(sem, room, tmp_path, seed=3, pick="once")[0]
    new = frozen(sem, room, tmp_path, seed=7, pick="once")[0]
    contracts = []

    def builder(path, pin, *, score, **opts):
        contracts.append(
            replay.trace.Source(opts["parent"], opts["training"], opts["digest"], pin, opts["contrast"])
        )
        return sem.paired(path, pin, score=score, reference=old, candidate=new, **opts)

    for dev, name in zip(source["snapshot"]["devices"][:2], ("筒灯", "射灯"), strict=True):
        dev["display_name"] = name
    compare, _, _ = setup_replay(api, tmp_path, source, builder=builder)
    goal = dict(
        route="delay", steps=[dict(device="筒灯", operation="delay_on", seconds=10)], preserve=["射灯"]
    )
    text = "十秒后开筒灯，射灯保持"
    r, a, b = compare(text)
    cases = [dict(text=text, expected=goal)]
    rows = [[0, api.sha(text.encode()), r, 4, a, b]]
    config = dict(
        reference=(old.pin, old.digest),
        candidate=(new.pin, new.digest),
        catalog=tmp_path / "catalog",
        source=contracts[0],
        indices=(0,),
    )

    def pin(name, objects):
        path = tmp_path / name
        data = b"".join(api.encoded(obj) + b"\n" for obj in objects)
        path.write_bytes(data)
        return path, api.sha(data)

    def run(**kwargs):
        return replay.reviewed(pin("truth", cases), pin("records", rows), **(config | kwargs))

    return run, cases, rows, config, compare


def test_only_agreed_plan_with_all_fields(sample):
    run, *_ = sample
    jobs, withheld = run()
    [(trial, key, mode)] = jobs
    assert (trial.name, trial.power, trial.seconds, trial.held) == ("筒灯", True, 10, ("射灯",))
    assert trial.key == key[:32] and mode == "apply" and withheld == 0
    assert run() == (jobs, withheld)


@pytest.mark.parametrize("indices", [(), [0], (True,), (-1,), (1,), (0, 0)])
def test_reject_bad_selection(sample, indices):
    with pytest.raises(ValueError):
        sample[0](indices=indices)


def test_an_unselected_wrong_plan_stops_all(sample, api):
    run, cases, rows, _, compare = sample
    text = "等十秒开筒灯，射灯保持"
    raw, ref, alt = compare(text)
    cases.append(dict(text=text, expected=None))
    rows.append([1, api.sha(text.encode()), raw, 4, ref, alt])
    with pytest.raises(ValueError, match="unexpected_delay_rehearsal_input"):
        run()


def test_no_replay_with_different_model_or_prompt_count(sample):
    run, _, rows, cfg, _ = sample
    with pytest.raises(ValueError, match="wrong_delay_binding"):
        run(source=replace(cfg["source"], digest="9" * 64))
    rows[0][3] = 6
    with pytest.raises(ValueError, match="unexpected_delay_rehearsal_input"):
        run()


def test_expected_plan_cannot_fix_wrong_preserve(sample):
    run, cases, *_ = sample
    cases[0]["expected"]["preserve"].clear()
    with pytest.raises(ValueError, match="unexpected_delay_rehearsal_input"):
        run()


@pytest.mark.parametrize("should_act", [True, False])
def test_withheld_proposals_do_not_seed_timer_from_ground_truth(sample, api, sem, should_act):
    run, cases, rows, cfg, compare = sample
    text = "等十秒开筒灯，射灯保持"
    raw, ref, alt = compare(text)
    assert alt["proposals"]["agree"]["steps"]
    stopped = {key: dict(route="decline", steps=[], preserve=[]) for key in alt["proposals"]}
    alt.update(proposals=stopped, review="timing")
    alt["request_binding"] = api.sha(
        api.encoded([sem.SCHEMA, raw["request_binding"], *cfg["candidate"], "timing", stopped])
    )
    cases.append(dict(text=text, expected=cases[0]["expected"] if should_act else None))
    rows.append([1, api.sha(text.encode()), raw, 4, ref, alt])
    jobs, withheld = run(indices=(0, 1))
    assert len(jobs) == 1 and withheld == int(should_act)
    with pytest.raises(ValueError, match="unexpected_delay_rehearsal_input"):
        run(indices=(1,))


def test_reject_more_than_ninety_seconds_across_trials(sample, api):
    run, cases, rows, _, compare = sample
    for i in range(1, 4):
        text = f"等{30 - i}秒开筒灯，射灯保持"
        raw, ref, alt = compare(text)
        goal = dict(
            route="delay",
            steps=[dict(device="筒灯", operation="delay_on", seconds=30 - i)],
            preserve=["射灯"],
        )
        cases.append(dict(text=text, expected=goal))
        rows.append([i, api.sha(text.encode()), raw, 4, ref, alt])
    assert len(run(indices=(1, 2, 3))[0]) == 3
    with pytest.raises(ValueError, match="unexpected_delay_rehearsal_input"):
        run(indices=(0, 1, 2, 3))

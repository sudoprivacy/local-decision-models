"""Replay pinned raw scores in a private, synthetic trial."""

import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import home_base_catalog_rehearsal as lab
    import home_base_pair_audit as job
    import home_base_pair_targets as targets
    import home_base_scope_trial as trial
    from test_home_base_catalog_rehearsal import specimen
    from test_home_base_scope_trial import bundle

    def save(name, data):
        (tmp_path / name).write_bytes(data)
        return job.sha(data)

    def dump(manifest):
        return save("audit.json", job.encoded(manifest))

    (tmp_path / "heads").mkdir()
    digest, adapter = bundle(trial, tmp_path / "heads")
    meta = dict(
        format=job.VERSION, adapter=adapter, review=job.REVIEW, heads=digest, detectors={}, streams={}
    )
    chars = ("开", "灯")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(58)
        for name in job.DETECTORS:
            model = trial.spans.spans.Tagger(chars).eval()
            with torch.no_grad():
                model.project.weight.zero_()
                model.project.bias[:] = torch.tensor([0, 12 if name == "baseline" else -12, 0])
            design = job.sha(name.encode())
            raw = trial.spans.serialize(model, design=design, chars=chars)
            meta["detectors"][name] = dict(design=design, ckpt=save(name + ".safetensors", raw), chars=chars)
    room, text, _, review = specimen((lab, targets))
    devices = [dict(label=d.name, product_type=3 if d.kind == "lamp" else 6, state={}) for d in room.devices]
    record = dict(room=room.name, text=text, snapshot=dict(devices=devices))
    batch = job.turn.questions(room, text)
    chosen = ("pair", "off", "on", "named_now")
    votes = [[float(c == v) for c in q["codes"]] for q, v in zip(batch, chosen, strict=True)]
    scores = job.score_batch(batch, lambda _: (votes, 7), turn_review=True)
    answer = dict(
        request_binding=review["request_binding"],
        expected={"壁灯83": dict(op="off", value=None), "壁灯8": dict(op="on", value=None)},
    )

    def put(key, *items):
        data = b"".join(job.encoded(i) + b"\n" for i in items)
        meta["streams"][key] = save(key + ".jsonl", data)
        return dump(meta)

    items = [record, scores, review, answer]
    for name, item in zip(job.STREAMS, items, strict=True):
        put(name, item)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield job, tmp_path, meta, dump, items, put
    finally:
        torch.set_num_threads(threads)


def test_real_replay_uses_each_frozen_model_and_returns_totals(evidence):
    job, path, spec, dump, items, put = evidence
    result = job.run(path, dump(spec), rehearse=True)
    assert result["totals"]["joint_gained"] == result["totals"]["student_gained"] == 1
    assert result["simulated"]["mock_changed"] == 3 and result["simulated"]["mock_packets"] == 6
    assert result["physical_commands_sent"] == 0
    assert "壁灯" not in json.dumps(result, ensure_ascii=False)
    with pytest.raises(ValueError, match="digest_mismatch"):
        job.run(path, "0" * 64)
    for name, item in zip(job.STREAMS, items, strict=True):
        put(name, item, item)
    with pytest.raises(ValueError, match="repeated_expectation"):
        job.run(path, dump(spec))


@pytest.mark.parametrize(
    "change",
    ["unmatched", "wrong_vote", "wrong_time", "wrong_request", "missing", "incomplete", "wrong_target"],
)
def test_invalid_streams_do_not_reach_the_fixture(evidence, monkeypatch, change):
    job, path, spec, dump, items, put = evidence
    monkeypatch.setattr(job, "rehearse_pair", lambda *a, **k: pytest.fail("opened the fixture"))
    record, trace, review, answer = items
    if change == "unmatched":
        put("inputs", dict(record, text=record["text"] + "。"))
    elif change == "wrong_vote":
        trace["votes"][0][0] = "read"
        put("scores", trace)
    elif change == "wrong_time":
        put("scores", dict(trace, ms=-1))
    elif change == "wrong_request":
        put("expectations", dict(answer, request_binding="x"))
    elif change == "missing":
        put("reviews", dict(review, raw=None))
    elif change == "incomplete":
        put("scores", trace, trace)
    else:
        put("expectations", dict(answer, expected=None))
    with pytest.raises(ValueError):
        job.run(path, dump(spec), rehearse=True)


def test_missing_or_repeated_checkpoint_cannot_substitute_for_second_opinion(evidence):
    job, path, spec, dump, _, _ = evidence
    (path / "first.safetensors").write_bytes((path / "second.safetensors").read_bytes())
    with pytest.raises(ValueError, match="mismatch"):
        job.run(path, dump(spec))
    spec["detectors"]["first"] = spec["detectors"]["second"]
    with pytest.raises(ValueError, match="repeated_audit_model"):
        job.run(path, dump(spec))

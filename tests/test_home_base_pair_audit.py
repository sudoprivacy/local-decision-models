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


def test_head_export_is_reproducible_and_excludes_audit_data(evidence, tmp_path_factory):
    job, root, spec, dump, _, _ = evidence
    base = tmp_path_factory.mktemp("kit")
    path = base / "private"
    (root / "extra.safetensors").write_bytes(b"ignore")
    digest = dump(spec)
    result = job.export_counted_heads(root, digest, path)
    assert result == job.export_counted_heads(root, digest, base / "second")
    assert result["physical_commands_sent"] == 0
    heads = job.load_heads(path, result["heads_sha256"], spec["adapter"], counted=True)
    assert set(heads) == {"scope", "revision", "omission", "first", "second"}
    assert {p.name for p in path.iterdir()} == {"heads.json"} | {n + ".safetensors" for n in heads}
    assert (path / "omission.safetensors").read_bytes() == (root / "candidate.safetensors").read_bytes()
    with pytest.raises(ValueError, match="separate_directory"):
        job.export_counted_heads(root, digest, path)
    with pytest.raises(ValueError, match="separate_directory"):
        job.export_counted_heads(root, digest, root / "nested")


def test_head_export_fails_closed_on_tampering(evidence, tmp_path_factory, monkeypatch):
    import home_base_pack

    job, root, spec, dump, _, _ = evidence
    path = tmp_path_factory.mktemp("changed") / "heads"
    with pytest.raises(ValueError, match="digest_mismatch"):
        job.export_counted_heads(root, "0" * 64, path)
    assert not path.exists()
    write = home_base_pack._write

    def corrupt(dest, data):
        write(dest, b"wrong" if dest.name == "first.safetensors" else data)

    monkeypatch.setattr(home_base_pack, "_write", corrupt)
    with pytest.raises(ValueError, match="incomplete_head_copy"):
        job.export_counted_heads(root, dump(spec), path)
    assert not (path / "heads.json").exists()


def counted_stream(job, path, items, *, labels=("pair", "off", "on", "named_now")):
    record = items[0]
    room = job.from_snapshot(record["room"], record["snapshot"])
    text = record["text"]
    batch = job.counted_pair.questions(room, text)

    def score(queries):
        assert queries == [(q["state"], q["question"]) for q in batch]
        return [[float(c == v) for c in q["codes"]] for q, v in zip(batch, labels, strict=True)], 9

    frame = job.counted_pair.experiment.probe(room, text, "counts", score)

    def store(*rows):
        file = path / "counted.jsonl"
        data = b"".join(job.encoded(r) + b"\n" for r in rows)
        file.write_bytes(data)
        return file, job.sha(data)

    return room, text, frame, store


def test_counted_pair_has_its_own_envelope_and_keeps_all_local_checks(evidence):
    from home_base_lamp_bridge import _check_envelope

    job, path, spec, dump, items, _ = evidence
    room, text, frame, store = counted_stream(job, path, items)
    heads, models, _ = job._bundle(path, dump(spec))
    _, _, proposals = job._proposals(items[0], items[1], heads, models, counted_trace=frame)
    original, candidate = proposals
    assert original["request_binding"] != candidate["request_binding"]
    assert candidate["schema"] == job.counted_pair.VERSION
    assert candidate["route"] == original["route"] == "write"
    assert original["steps"] == candidate["steps"]
    assert candidate["executed"] is False
    for p, flag in ((original, False), (candidate, True)):
        _check_envelope(room, text, p, counted=flag)
        with pytest.raises(ValueError, match="invalid_bound"):
            _check_envelope(room, text, p, counted=not flag)
    out = job.run(path, dump(spec), counted_scores=store(frame), rehearse=True)
    assert out["format"] == job.COUNTED_AUDIT and out["totals"]["student_gained"] == 0
    assert out["totals"]["joint_candidate_correct"] == 1
    assert out["simulated"]["mock_changed"] == 3
    assert out["physical_commands_sent"] == 0


@pytest.mark.parametrize("fault", ["arm", "vote", "time", "binding", "repeat", "null", "hash", "lost"])
def test_rehearsal_rejects_mismatched_or_regressed_counted_results(evidence, monkeypatch, fault):
    job, path, spec, dump, items, _ = evidence
    monkeypatch.setattr(job, "rehearse_pair", lambda *a, **k: pytest.fail("opened a fixture"))
    labels = ("pair", "off", "on", "room_now" if fault == "lost" else "named_now")
    _, _, frame, store = counted_stream(job, path, items, labels=labels)
    if fault == "arm":
        frame["arm"] = "focus"
    elif fault == "vote":
        frame["route"]["votes"][0][0] = "stop"
    elif fault == "time":
        frame["review"]["ms"] += 1
    elif fault == "binding":
        frame["binding"] = items[3]["request_binding"]
    elif fault == "null":
        frame = None
    ref = store(frame, frame) if fault == "repeat" else store(frame)
    if fault == "hash":
        ref = (ref[0], "0" * 64)
    with pytest.raises(ValueError):
        job.run(path, dump(spec), counted_scores=ref, rehearse=True)

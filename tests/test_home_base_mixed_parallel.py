"""Shadow inputs are independent. Agreement alone cannot become execution."""

import importlib
import json
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from threading import Barrier

import pytest

from ldm.mentor import native_power, nine_wire, room_client


@pytest.fixture
def study(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    parallel = importlib.import_module("home_base_mixed_parallel")
    audit = importlib.import_module("home_base_mixed_comparison")
    provider = parallel.provider
    service = provider.service
    path = tmp_path / "catalog.json"
    path.write_bytes(room_client.catalog_bytes())
    cfg = dict(kit="c" * 64, catalog=service.sha(path.read_bytes()), source=path)

    def run(text, *, other="off", vote="off", level=32, third=False):
        meet = Barrier(2, timeout=4)

        def pair(req):
            assert not third
            assert req["text"] == text and req["pair_only"] is True and "mixed_plan" not in req
            meet.wait()
            goals = {"射灯": dict(op="bright", value=level), "筒灯": dict(op=vote, value=None)}
            proof = (
                dict(source="independent_pair", goals=goals)
                if vote
                else dict(source="independent_pair", reason="incomplete")
            )
            return {k: req[k] for k in ("schema", "observed_at", "request_id")} | dict(
                evidence=proof, executed=False, review=None, elapsed_ms=1, binding=native_power._binding(req)
            )

        def ask(words):
            assert words == text
            if not third:
                meet.wait()
            q = service.packet(cfg["kit"], cfg["catalog"], words, **provider.FLAGS)
            steps = [dict(device="射灯", operation="brightness", value=32)]
            if other != "preserve":
                steps.append(dict(device="筒灯", operation=other))
            plan = dict(
                schema="home.turn.experiment.v1",
                mode="advice",
                executed=False,
                route="write",
                steps=steps,
                preserve=["筒灯"] if other == "preserve" else [],
                request_binding="d" * 64,
                inference_ms=1,
            )
            return q, dict(
                schema=q["schema"],
                plan=plan,
                binding=service.wire.digest([q, plan, 2, 1, 0]),
                scheduled=False,
                cloud=False,
                planner_ms=2,
                batches=1,
                scope_batches=0,
            )

        return parallel.measure(text, ask=ask, pair=pair, **cfg)

    return audit, run, cfg


TEXT = "射灯调到32%，把筒灯关上"


@pytest.mark.parametrize(
    "op,vote,level",
    [
        ("off", "off", 32),
        ("off", "on", 32),
        ("off", None, 32),
        ("off", "off", 61),
        ("preserve", "preserve", 32),
        ("preserve", "on", 32),
    ],
)
def test_planner_and_pair_run_concurrently_without_voting_for_each_other(study, op, vote, level):
    audit, run, cfg = study
    text = TEXT if op == "off" else "把射灯的亮度设成32%，筒灯别动"
    data = run(text, other=op, vote=vote, level=level)
    seen = set()
    out = audit.inspect(data, text, **cfg, seen=seen)
    assert not data["executed"] and out["overlap_ns"] > 0
    assert out["agree"] is (op == vote and level == 32)
    assert len(seen) == 3
    with pytest.raises(ValueError):
        audit.inspect(data, text, **cfg, seen=seen)


def test_third_name_blocks_pair_and_retains_unexecuted_raw_plan(study):
    audit, run, cfg = study
    text = TEXT + "，打开灯带2"
    item = run(text, third=True)
    out = audit.inspect(item, text, **cfg, seen=set())
    assert item["pair"] is None and out["raw"]["route"] == "write"
    assert out["eligible"] is None and not out["agree"] and not item["executed"]


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "early",
        "time",
        "text",
        "bad_step",
        "other_word",
        "shared",
        "observation",
        "delay",
        "tainted",
        "authority",
        "remote",
        "missing",
        "false_agreement",
    ],
)
def test_corrupt_or_mixed_measurements_do_not_count(study, fault):
    audit, run, cfg = study
    item = run(TEXT)
    q = item["pair"]["request"]
    a = item["pair"]["reply"]
    if fault == "source":
        a["evidence"]["source"] = "planner"
    elif fault == "early":
        item["pair"]["start_ns"] = -1
    elif fault == "time":
        item["elapsed_ns"] = item["plan"]["end_ns"] - 1
    elif fault == "text":
        q["text"] += "请"
    elif fault == "bad_step":
        item["plan"]["reply"]["evidence"]["steps"][0]["value"] = 41
    elif fault == "other_word":
        item["worker"]["packet"]["text"] += "哦"
    elif fault == "shared":
        q["request_id"] = a["request_id"] = item["plan"]["request"]["request_id"]
    elif fault == "observation":
        q["observed_at"] = a["observed_at"] = "2026-01-02T00:00:00+00:00"
    elif fault == "delay":
        a["evidence"]["goals"]["筒灯"]["op"] = "delay_on"
    elif fault == "tainted":
        q["expected"] = "off"
    elif fault == "authority":
        a["executed"] = True
    elif fault == "remote":
        item["worker"]["answer"]["cloud"] = True
    elif fault == "missing":
        item["pair"] = None
    elif fault == "false_agreement":
        a["evidence"]["goals"]["射灯"]["value"] = True
    a["binding"] = native_power._binding(q)
    with pytest.raises(ValueError):
        audit.inspect(item, TEXT, **cfg, seen=set())


@pytest.fixture
def paired(study):
    audit, run, cfg = study
    cases = [[t, "射灯", 32, "筒灯", "off"] for t in (TEXT, "把筒灯关上，射灯调到32%")]
    records = {}
    for i, row in enumerate(cases):
        text = row[0]
        scene = audit.employee.scene_catalog() | dict(office_turn=f"turn-{i}")
        room = nine_wire.synthetic_room(text)
        room.update(office_turn=scene["office_turn"])
        lamps = audit._lamps(room)
        room["devices"].extend(dict(product_type=k) for k in [6, 7, 7, 13, 13, 13, 13, 138, 138])
        base = dict(mode="advice", model=nine_wire.MODEL, executed=False, inference_ms=1)
        records[f"record-{i}.private.json"] = dict(
            index=i,
            posts=[],
            before=lamps,
            after=deepcopy(lamps),
            devices=13,
            commands=0,
            restore_commands=0,
            restored=True,
            answer="未操作",
            elapsed_ms=8,
            booking_handoff=False,
            frames=["residential.scene.catalog.v1", "residential.room.lamp_goals.v1"],
            traces=[
                [
                    "scene.catalog",
                    2,
                    [scene, text],
                    dict(base, action="delegate", scene_id=None, revision=scene["revision"]),
                ],
                [
                    "room.lamp_goals",
                    3,
                    [room, text],
                    dict(base, observed_at=room["observed_at"], action="clarify"),
                ],
            ],
            parallel_first=not i,
            parallel=run(text, vote="on" if i else "off"),
        )
    return audit, cases, records, cfg


def test_summary_pairs_reversals_and_never_infers_a_completed_write(paired):
    audit, cases, records, cfg = paired
    result = audit.compare(cases, records, **cfg)
    counts = result["comparison"]["brightness_and_switch"]
    assert counts["plan_both_orders"] == 1 and counts["agreement_one_order"] == 1
    assert counts["only_shadow"] == 1 and result["employee"]["simulated_changes"] == 0
    assert result["shared_serial_reviews_ms"] == dict(count=0)
    assert "筒灯" not in json.dumps(result, ensure_ascii=False)
    with pytest.raises(ValueError):
        audit.compare(cases, {"record-0.private.json": records["record-0.private.json"]}, **cfg)


def test_cli_emits_only_pinned_aggregates(paired, tmp_path, monkeypatch, capsys):
    audit, cases, records, cfg = paired
    args = [
        "compare",
        "--kit-sha256",
        cfg["kit"],
        "--catalog",
        str(cfg["source"]),
        "--catalog-sha256",
        cfg["catalog"],
    ]
    for name, value in (("cases", cases), ("records", records)):
        path = tmp_path / (name + ".json")
        raw = json.dumps(value, ensure_ascii=False).encode()
        path.write_bytes(raw)
        args.extend(["--" + name, str(path), "--" + name + "-sha256", sha256(raw).hexdigest()])
    monkeypatch.setattr(sys, "argv", args)
    audit.main()
    output = capsys.readouterr()
    assert json.loads(output.out) == audit.compare(cases, records, **cfg)
    assert not output.err
    (tmp_path / "records.json").write_bytes(b"{}")
    with pytest.raises(SystemExit) as error:
        audit.main()
    output = capsys.readouterr()
    assert error.value.code == 2 and not output.out
    assert (
        "invalid private receipts" in output.err
        and str(tmp_path) not in output.err
        and TEXT not in output.err
    )


def test_duplicate_request_across_reversed_phrasings_is_rejected(paired):
    audit, cases, records, cfg = paired
    one, two = [r["parallel"]["pair"] for r in records.values()]
    two["request"]["request_id"] = two["reply"]["request_id"] = one["request"]["request_id"]
    two["reply"]["binding"] = native_power._binding(two["request"])
    with pytest.raises(ValueError):
        audit.compare(cases, records, **cfg)

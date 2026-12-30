"""Offline transport and veto checks. No installed gateway, office account or network."""

import io
import json
import runpy
import subprocess
import sys
import zipfile
from copy import deepcopy
from pathlib import Path
from threading import Barrier

import pytest

from ldm.mentor import keep_review as keep
from ldm.mentor import native_power as native
from ldm.mentor import nine_wire


def packet():
    text = "给我打开灯带1，筒灯保持原样"
    snap = nine_wire.synthetic_room(text)
    return dict(
        schema=keep.SCHEMA,
        request_id="a" * 32,
        text=text,
        observed_at=snap["observed_at"],
        lamps={
            r["display_name"]: [
                r["state"][k] for k in ("power", "brightness_percent", "color_temperature_kelvin")
            ]
            for r in snap["devices"]
        },
    )


def roles(op="on", other="preserve"):
    return {
        "source": "independent_pair",
        "goals": {
            "灯带1": dict(op=op, value=45 if op == "bright" else None),
            "筒灯": dict(op=other, value=None),
        },
    }


def vote():
    return dict(target="灯带1", power=True)


def stub(monkeypatch, *, sync=False):
    gate = Barrier(2) if sync else None
    seen = []

    def independent(text):
        if gate:
            gate.wait(5)
        seen.append(text)
        return vote()

    def pair(raw):
        if gate:
            gate.wait(5)
        assert set(raw) == {"request_id", "schema", "pair_only", "text", "observed_at", "lamps"}
        assert raw["pair_only"] is True
        return dict(
            request_id=raw["request_id"],
            schema=native.SCHEMA,
            binding=native._binding(raw),
            observed_at=raw["observed_at"],
            executed=False,
            review=None,
            evidence=roles(),
            elapsed_ms=0,
        )

    monkeypatch.setattr(native, "pair_opinion", pair)
    monkeypatch.setattr(native, "_blind", independent)
    return seen


def test_combined_review_preserves_input_and_blind_has_no_plan(monkeypatch):
    seen = stub(monkeypatch, sync=True)
    req = packet()
    before = deepcopy(req)
    reply = keep.evaluate(req)
    assert req == before and seen == [req["text"]]
    assert reply["executed"] is False and reply["pair"]["review"] is None
    assert keep.checked(req, reply) == ("灯带1", True, "筒灯")


@pytest.mark.parametrize(
    "evidence,blind",
    [
        (roles(), None),
        (roles(), dict(target="筒灯", power=True)),
        (roles(), dict(target="射灯", power=True)),
        (roles("off"), vote()),
        (roles("bright"), vote()),
        (roles(other="off"), vote()),
        ({"source": "independent_pair", "reason": "location"}, vote()),
    ],
)
def test_no_partial_effect(evidence, blind):
    assert keep.agree(packet()["text"], evidence, blind) is None


@pytest.mark.parametrize(
    "field",
    [
        "actor",
        "first",
        "power",
        "stamp",
        "pair",
        "blind",
        "time",
        "write",
        "wrong_id",
        "extra",
        "other",
        "scope",
        "role",
        "elapsed",
        "duplicate",
        "label",
        "changed",
    ],
)
def test_mutations_fail_closed(monkeypatch, field):
    stub(monkeypatch)
    req = packet()
    reply = keep.evaluate(req)
    pair = reply["pair"]
    if field in ("actor", "first"):
        req[field] = "secret"
    elif field == "power":
        req["lamps"]["灯带1"][0] = 0
    elif field == "stamp":
        req["observed_at"] = "2001-01-01T00:00:00+00:00"
    elif field == "pair":
        pair["binding"] = "f" * 64
    elif field == "blind":
        reply["blind"]["power"] = 1
    elif field == "time":
        pair["elapsed_ms"] = reply["elapsed_ms"] + 1
    elif field == "write":
        reply["executed"] = 0
    elif field == "wrong_id":
        pair["request_id"] = "b" * 32
    elif field == "extra":
        reply["grant"] = True
    elif field == "other":
        pair["review"] = vote()
    elif field == "scope":
        pair["evidence"]["goals"]["射灯"] = dict(op="on", value=None)
    elif field == "role":
        pair["evidence"]["goals"]["筒灯"]["value"] = 0
    elif field == "elapsed":
        reply["elapsed_ms"] = True
    elif field == "duplicate":
        req["text"] = "灯带1开，灯带1关"
    elif field == "label":
        reply["blind"]["target"] = "另一间"
    elif field == "changed":
        req["lamps"]["筒灯"][0] = False
    with pytest.raises(ValueError):
        keep.checked(req, reply)


def test_unavailable_never_falls_back_or_exposes_internal_error(monkeypatch):
    stub(monkeypatch)

    def broken(text):
        raise OSError("fixture-private")

    monkeypatch.setattr(native, "_blind", broken)
    sink = io.BytesIO()
    raw = json.dumps(packet()).encode()
    keep.serve(io.BytesIO(raw + b'\n{"schema":1,"schema":2}\n' + b"x" * 16385 + b"\n"), sink)
    assert [json.loads(x) for x in sink.getvalue().splitlines()] == [{"error": "unavailable"}] * 2


def test_packaging_is_opt_in_and_does_not_accept_regular_packets(tmp_path):
    build = runpy.run_path(str(Path(__file__).parents[1] / "scripts/build_mentor_native.py"))["build"]
    standard, worker = tmp_path / "regular.pyz", tmp_path / "keep.pyz"
    default = build(standard)
    assert build(worker, keep_review=True) == build(tmp_path / "repeat.pyz", keep_review=True) != default
    with pytest.raises(ValueError, match="multiple_studies"):
        build(tmp_path / "bad.pyz", keep_review=True, office_preview=True)
    with zipfile.ZipFile(standard) as old, zipfile.ZipFile(worker) as new:
        assert set(new.namelist()) - set(old.namelist()) == {"mentor/keep_review.py"}
        assert all(old.read(k) == new.read(k) for k in old.namelist() if k != "__main__.py")
    raw = json.dumps(dict(packet(), schema=native.SCHEMA)).encode() + b"\n"
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(worker)], input=raw, capture_output=True, timeout=12, check=True
    )
    assert json.loads(proc.stdout) == {"error": "unavailable"} and not proc.stderr

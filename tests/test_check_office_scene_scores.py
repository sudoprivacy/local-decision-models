import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_office_scene_scores as probe
import provision_office_lamp_credentials
import site_lamp_turn as bridge


@pytest.fixture()
def registered(tmp_path, monkeypatch):
    scene = {"id": "night", "name": "试验室晚间", "description": "synthetic", "revision": "a" * 64,
             "steps": [{"hidden": "private-plan"}]}
    employee = {"actor": "private-actor", "thread": "private-thread",
                "registered_scenes": [scene], "scene_booking": True}
    folder = tmp_path / "read-profile"
    folder.mkdir()
    profile, binding = folder / "profile.json", tmp_path / "binding.json"
    key = folder / "model.key"
    key.write_bytes(b"synthetic-key-" * 4)
    turn = {"actor": employee["actor"], "thread": employee["thread"], "expires_at": time.time() + 100,
            "model_origin": "http://127.0.0.1:18769", "model_key_file": str(key)}
    doc = {k: turn[k] for k in ("actor", "thread", "expires_at")}
    doc["control"] = {"model_key_file": key.name}
    for path, data in ((binding, employee), (profile, doc), (tmp_path / "turn.json", turn),
                       (tmp_path / "enrolled.json", {"profile": str(profile)})):
        path.write_text(json.dumps(data))
    monkeypatch.setitem(sys.modules, "office_site", SimpleNamespace(DATA=tmp_path))
    monkeypatch.setattr(provision_office_lamp_credentials, "require_private_paths",
                        lambda files: [p.stat() for p in files])
    monkeypatch.setattr(sys, "argv", ["probe", "--binding", str(binding)])
    return binding, turn, employee


@pytest.fixture()
def model(monkeypatch):
    calls = []
    state = SimpleNamespace(adjust=lambda reply: None, calls=calls, closed=0)

    class Score:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 18769)

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/v1/chat/completions")
            assert headers["Authorization"] == "Bearer " + "synthetic-key-" * 4
            data = json.loads(body)
            assert set(data) == {"model", "messages"}
            assert data["model"] == "home-decision-9b"
            system, user = data["messages"]
            assert user == {"role": "user", "content": "试验室晚间"} and system["role"] == "system"
            assert b"private-" not in body
            schema, raw = system["content"].split("\n", 1)
            frame = json.loads(raw)
            calls.append((schema, frame))
            self.reply = {"mode": "advice", "executed": False, "model": data["model"], "inference_ms": 8}
            if schema == "residential.scene.catalog.v1":
                self.reply.update(revision=frame["revision"], action="run_scene", scene_id="night")
            elif schema == "residential.request.purpose.v1":
                assert frame == {}
                self.reply.update(purpose="hold", operation="hold")
            else:
                assert schema == "residential.scene.name_review.v1"
                self.reply.update(revision=frame["catalog"]["revision"], scene_id=frame["scene_id"],
                                  purpose="operate")
            state.adjust(self.reply)

        def getresponse(self):
            data = {"choices": [{"message": {"content": json.dumps(self.reply)}}]}
            return SimpleNamespace(status=200, read=lambda limit: json.dumps(data).encode())

        def close(self):
            state.closed += 1

    monkeypatch.setattr(bridge.http.client, "HTTPConnection", Score)
    return state


def output(capsys):
    raw = capsys.readouterr().out
    for private in ("private-", "synthetic", "night", "试验", "Bearer", "read-profile"):
        assert private not in raw
    report = json.loads(raw)
    assert report["device_commands_sent"] == 0
    return report


def test_two_passes_keep_first_timing_and_use_new_transport_ids(registered, model, capsys):
    assert probe.main() == 0
    report = output(capsys)
    assert report["stage"] == "scores_checked"
    assert model.closed == len(model.calls) == 6
    assert model.calls[0][1]["office_turn"] != model.calls[3][1]["office_turn"]
    for i, key in enumerate(("first", "repeat")):
        assert report[key]["sum"]["inference_ms"] == 24 and report[key]["sum"]["client_ms"] >= 0
        assert set(report[key]) == {"catalog", "purpose", "name_review", "sum"}
        assert "office_turn" not in model.calls[i * 3 + 2][1]["catalog"]


def test_operate_skips_unneeded_review(registered, model, capsys):
    def operate(vote):
        if "operation" in vote:
            vote.update(purpose="operate", operation="unsupported")

    model.adjust = operate
    assert probe.main() == 0
    report = output(capsys)
    assert model.closed == len(model.calls) == 4
    assert "name_review" not in report["first"] and "name_review" not in report["repeat"]


@pytest.mark.parametrize("bad", ["expired", "actor", "thread", "endpoint", "remote", "booking", "scenes", "pointer",
                                 "active", "missing_key"])
def test_unbound_never_contacts_model(registered, model, capsys, bad):
    binding, turn, employee = registered
    if bad in ("actor", "thread"):
        employee[bad] += "!"
    elif bad == "endpoint":
        turn["model_origin"] = "http://127.0.0.1:18770"
    elif bad == "remote":
        employee["model_endpoint_sha256"] = "d" * 64
    elif bad == "booking":
        employee["scene_booking"] = False
    elif bad == "scenes":
        employee["registered_scenes"] = []
    elif bad == "expired":
        turn["expires_at"] = time.time() - 1
        profile = binding.parent / "read-profile/profile.json"
        profile.write_text(json.dumps({**json.loads(profile.read_bytes()), "expires_at": turn["expires_at"]}))
    elif bad == "pointer":
        (binding.parent / "enrolled.json").write_text(json.dumps({"profile": str(binding)}))
    elif bad == "missing_key":
        Path(turn["model_key_file"]).unlink()
    (binding.parent / "turn.json").write_text(json.dumps(turn if bad != "active" else {}))
    binding.write_text(json.dumps(employee))
    assert probe.main() == 1 and not model.calls
    assert "error_type" in output(capsys)


@pytest.mark.parametrize("index,change", [
    (1, {"action": "delegate"}), (1, {"executed": 0}), (1, {"mode": "execute"}), (1, {"scene_id": "other"}),
    (1, {"revision": "old"}), (1, {"inference_ms": True}), (2, {"purpose": "read"}), (2, {"operation": 7}),
    (3, {"purpose": "hold"}), (3, {"model": "other"}), (3, {"extra": True}),
    (5, {"purpose": "operate"}), (6, {"revision": "old"}),
])
def test_invalid_reply_stops_without_retry(registered, model, capsys, index, change):
    model.adjust = lambda reply: reply.update(change) if len(model.calls) == index else None
    assert probe.main() == 1
    assert model.closed == len(model.calls) == index
    assert output(capsys)["stage"] != "scores_checked"


@pytest.mark.parametrize("change", ["binding", "model_key", "profile", "pointer", "turn"])
def test_change_during_score_stops_before_next_request(registered, model, capsys, change):
    binding, turn, _ = registered
    path = {"binding": binding, "model_key": Path(turn["model_key_file"]),
            "profile": binding.parent / "read-profile/profile.json", "pointer": binding.parent / "enrolled.json",
            "turn": binding.parent / "turn.json"}[change]
    model.adjust = lambda reply: path.write_bytes(b"changed")
    assert probe.main() == 1
    assert model.closed == len(model.calls) == 1
    assert output(capsys)["stage"] == "catalog"


@pytest.mark.parametrize("fault", ["none", "wrong_proof", "revoked", "model_key_changed", "outside", "cred_short"])
def test_approval_and_key_are_pinned(registered, model, capsys, fault):
    binding, _, _ = registered
    folder = binding.parent / "read-profile"
    profile, active = folder / "profile.json", binding.parent / "turn.json"
    approval = folder / "approved"
    approval.write_bytes(b"f" * 64)
    proof = dict(grant_lifetime="until_revoked", approval_file=str(approval), approval_digest="f" * 64)
    sys.modules["office_site"].durable_binding = lambda path, doc: proof
    doc = dict(json.loads(profile.read_bytes()), expires_at=None, grant_lifetime="until_revoked")
    turn = dict(json.loads(active.read_bytes()), expires_at=None, **proof)
    if fault == "wrong_proof":
        turn["approval_digest"] = "a" * 64
    if fault == "revoked":
        approval.unlink()
    if fault == "model_key_changed":
        turn["model_key_sha256"] = "b" * 64
    if fault == "outside":
        turn["model_key_file"] = doc["control"]["model_key_file"] = str(binding)
    if fault == "cred_short":
        Path(turn["model_key_file"]).write_bytes(b"short")
    profile.write_text(json.dumps(doc))
    active.write_text(json.dumps(turn))
    if fault == "none":
        model.adjust = lambda reply: approval.unlink() if len(model.calls) == 3 else None
    assert probe.main() == 1
    assert model.closed == len(model.calls) == (3 if fault == "none" else 0)
    assert output(capsys)["stage"] != "scores_checked"

"""Synthetic 13-device native scene fixture shared by archived and live-model replays.

Only load inside a disposable test process with the pinned test and plugin trees.
The caller can select no gateway address or site registration.
"""

import importlib
import json
import os
import socket
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import home_base_collective_session as collective
import site_lamp_status as status

from ldm.home_mock import MockGateway
from ldm.yeelight import exchange

scene = importlib.import_module("office-lamp.room_scene")
planner = scene.planner


def _field(pt, channel):
    return str(channel) + ("-sp" if pt == 13 else "-p")


class Bench(MockGateway):
    """Use the released lamp mock. Add only a calibrated position and bounded dry contacts."""

    positions = (25, 50)

    def respond(self, request):
        if request.get("method") != "gateway_set.prop":
            return super().respond(request)
        items = request["nodes"]
        if len(items) != 1:
            return super().respond(request)
        (item,) = items
        (node,) = (n for n in self.nodes if n["id"] == item["id"])
        if node["pt"] == 3:
            return super().respond(request)
        if node["pt"] == 6 and "action" in item:
            assert set(item) == {"id", "nt", "action"} and item["nt"] == 2
            assert item["action"] == {"motorAdjust": {"type": "pause"}}
            with self.lock:
                assert self.online and node["o"] and node["params"]["rs"] == 1
                # A synthetic drive stops where it is. Real firmware feedback
                # still requires separate validation on a physical device.
                node["params"]["tp"] = node["params"]["cp"]
                self.mock_commands_sent += 1
            return {"id": request["id"], "result": "ok"}
        (key,) = item["set"]
        value = item["set"][key]
        with self.lock:
            assert self.online and node["o"] and item["nt"] == 2 and key in node["params"]
            if node["pt"] == 6:
                assert key == "tp" and type(value) is int and value in self.positions
                node["params"]["cp"] = value
            else:
                assert node["pt"] in (7, 13) and type(value) is bool
                assert key in (_field(node["pt"], 1), _field(node["pt"], 2))
            node["params"][key] = value
            self.mock_commands_sent += 1
        return {"id": request["id"], "result": "ok"}


@contextmanager
def room(suite, *, scene_count=2, positions=(25, 50)):
    with TemporaryDirectory() as local, patch.dict(os.environ, {"LOCALAPPDATA": local}):
        with _isolated(suite, Path(local), scene_count=scene_count, positions=positions) as bench:
            yield bench


@contextmanager
def _isolated(suite, tmp_path, *, scene_count=2, positions=(25, 50)):
    doc, opts, pairs = suite
    key = tmp_path / "test.key"
    key.write_text("loopback-test-only")
    actor = dict(actor="test-user", thread="test-thread")
    with ExitStack() as stack:
        gateway = stack.enter_context(Bench())
        assert isinstance(positions, tuple) and all(type(p) is int and 0 <= p <= 100 for p in positions)
        assert {25, 50} <= set(positions) and len(set(positions)) == len(positions)
        gateway.positions = positions
        connect = socket.socket.connect

        def local_only(sock, address):
            if address != gateway.address:
                raise OSError("synthetic_loopback_only")
            return connect(sock, address)

        stack.enter_context(patch.object(socket.socket, "connect", local_only))
        nodes = []
        labels = {}
        channels = []
        lights = []
        gateway.nodes = []
        for i, row in enumerate(doc["snapshot"]["devices"], 101):
            label, pt = row["label"], row["product_type"]
            labels[label] = i
            nodes.append(dict(room_id=201, node_id=i, product_type=pt, label=label))
            if pt == 3:
                lights.append(i)
                params = dict(p=True, l=45, ct=3500)
            elif pt == 6:
                params = dict(cp=25, tp=25, rs=1)
            elif pt in (7, 13):
                params = {"0-blp": False}
                for ch in row["state"]["channel_power"]:
                    channels.append([label, int(ch)])
                    params[_field(pt, ch)] = True
            else:
                assert pt == 138
                params = dict(mv=False, luminance=37)
            gateway.nodes.append(
                dict(id=i, pt=pt, n=row.get("display_name", label), nt=2, o=True, params=params, roomid=201)
            )
        assert (len(labels), len(lights), len(channels)) == (13, 4, 10)
        gateway.nodes.reverse()
        registration = dict(
            **actor,
            gateway_identity="synthetic",
            room_id=201,
            product_type=3,
            node_id=lights[0],
            port=gateway.address[1],
            status_key_file=str(key),
            read_nodes=nodes,
            additional_lamps={str(i): f"{i:064x}" for i in lights[1:]},
        )
        folder = tmp_path / "LocalDecisionModels" / "OfficeGateway"
        folder.mkdir(parents=True)
        (folder / "status.json").write_text(json.dumps(registration))
        policy = dict(
            **actor,
            room_advice=True,
            room_lamp_control=True,
            room_named_lamp_control=True,
            room_batch_control=True,
            channel_control=True,
            curtain_control=True,
            room_batch_contacts=channels,
            curtain_positions=list(positions),
            status=dict(host=gateway.address[0], port=gateway.address[1], service_key=key.read_text()),
            registered_scenes=[],
        )

        def read(*_):
            return status.observe_devices(
                registration, for_model=True, include_backlight=True, reader=gateway.reader()
            )

        def snapshot():
            return {n["id"]: n["params"] for n in gateway.reader().query("gateway_get.node")}

        def pause(label, request_id):
            item = dict(id=labels[label], nt=2, action={"motorAdjust": {"type": "pause"}})
            sent = dict(id=request_id, method="gateway_set.prop", nodes=[item])
            return sent, exchange(*gateway.address, sent)

        def change(changes):
            if changes:
                packet = [dict(id=i, nt=2, set=fields) for i, fields in changes.items()]
                reply = exchange(*gateway.address, dict(id=2, method="gateway_set.prop", nodes=packet))
                assert reply["id"] == 2 and reply["result"] == "ok"

        def restore(before):
            current = snapshot()
            for i, values in current.items():
                for key, v in values.items():
                    if key != "cp" and v != before[i][key]:
                        change({i: {key: before[i][key]}})
            assert snapshot() == before

        initial = read()
        assert scene_count in (1, 2) and len(doc["registered_scenes"]) == scene_count
        # Author two test recipes independently of anything the model chose.
        for i, name in enumerate(doc["registered_scenes"]):
            recipe = dict(
                id=f"test-{i}",
                name=name,
                steps=[
                    dict(targets="room_lamps", goal=bool(i)),
                    dict(targets="room_curtains", goal=25 if i else 50),
                    dict(targets="room_contacts", goal=bool(i)),
                ],
            )
            revision = planner.prepare(recipe, registration, policy, initial)["revision"]
            policy["registered_scenes"].append(
                dict(**recipe, revision=revision, description="Synthetic test recipe")
            )
        pin = planner.catalog(policy)["revision"]

        def select(index, observation):
            return collective.project(
                *pairs[index],
                observation,
                now=datetime.now(UTC),
                **opts,
                scene_directory=planner.catalog(policy),
                scene_revision=pin,
            )

        yield SimpleNamespace(
            gw=gateway,
            registration=registration,
            read=read,
            select=select,
            policy=policy,
            snapshot=snapshot,
            labels=labels,
            lights=lights,
            change=change,
            pause=pause,
            restore=restore,
        )


def _mock_write(site, child, member):
    field = member["property"]
    node = member["node_id"]
    assert site.labels[member["label"]] == node
    kind = next(n["pt"] for n in site.gw.nodes if n["id"] == node)
    key, status, after = {
        "power": ("p", "power_observed", "power_after"),
        "position_percent": ("tp", "position_observed", "position_after"),
        "channel_power": (_field(kind, member["channel"]), "contact_observed", "contact_after"),
    }[field]
    site.change({node: {key: member["goal"]}})
    observed = site.snapshot()[node]
    if key == "tp":
        assert observed["tp"] == observed["cp"]
    return dict(message=child, status=status, gateway_ack=True, executed=True, **{after: observed[key]})


def _goals(site, initial):
    goal = deepcopy(initial)
    for n in site.gw.nodes:
        state = goal[n["id"]]
        if n["pt"] == 3:
            state["p"] = False
        elif n["pt"] == 6:
            state.update(cp=50, tp=50)
        elif n["pt"] in (7, 13):
            for key in state.keys() - {"0-blp"}:
                state[key] = False
    return goal


def exercise(doc, opts, text, *, ask, assess, changes):
    """One fresh top-level decision and live member scores. Never reuse an archived timestamp."""
    if changes not in (0, 1, 15):
        raise ValueError("unknown_fixture")
    pairs = []
    with room((doc, opts, pairs)) as site:
        initial = site.snapshot()
        goal = _goals(site, initial)
        if changes != 15:
            with site.gw.lock:
                for node in site.gw.nodes:
                    if changes == 0 or node["id"] != site.lights[-1]:
                        node["params"] = deepcopy(goal[node["id"]])
        before = site.snapshot()
        started = perf_counter_ns()
        req, answer = ask(text)
        pairs.append((req, answer, text))
        sample = site.read()
        selection = site.select(0, sample)
        if not selection or selection.get("scene_id") != "test-0":
            raise ValueError("scene_not_selected")
        if planner.scene_scope_issue(site.policy["registered_scenes"][0]["name"], text, sample):
            raise ValueError("unexpected_overrides")
        offer, frame = scene.offer_and_frame(site.policy, sample, selection)
        assert offer["targets"] == 15 and len(frame.frame["steps"]) == changes
        last = []
        scores = []

        def vote(current):
            result = assess(text, current)
            scores.append(result["inference_ms"])
            return result

        def submit(child, snapshot, member, decision):
            assert decision["target"] == member["label"]
            receipt = _mock_write(site, child, member)
            last.append(perf_counter_ns())
            return receipt

        def fresh(sample):
            age = datetime.now(UTC) - datetime.fromisoformat(sample["observed_at"])
            return 0 <= age.total_seconds() <= 5

        def run():
            return scene.run(
                site.policy,
                "synthetic-live",
                offer,
                raw=text,
                read=site.read,
                fresh=fresh,
                score=vote,
                write=submit,
                selection=frame,
            )

        report = run()
        elapsed = (perf_counter_ns() - started) / 1e6
        verified = site.snapshot() == goal
        packets = site.gw.mock_commands_sent
        batches = len(scores)
        assert run() == report and site.gw.mock_commands_sent == packets and len(scores) == batches
        site.restore(before)
        return dict(
            changes=changes,
            planner_ms=answer["planner_ms"],
            scores_ms=scores,
            first_mock_ms=round((last[0] - started) / 1e6, 2) if last else None,
            elapsed_ms=round(elapsed, 2),
            status=report["status"],
            at_goal=report["at_goal"],
            verified_writes=report["verified_writes"],
            packets=packets,
            complete=report["complete"],
            unchanged=report.get("other_properties_unchanged"),
            observed=verified,
            replay_packets=0,
            restored=True,
            physical_commands=0,
        )


def member_advice(protocol, score, raw, frame):
    """Use the original scene questions with the already verified local 9B engine."""
    protocol.validate_scene_steps(frame)
    specs = protocol.scene_step_options(raw, frame)
    rows = [
        (state, {"question": question, "options": list(options.values())})
        for state, question, options in specs
    ]
    probs, ms = score(rows)
    votes = []
    for step, (_, _, options), values in zip(frame["steps"], specs, probs, strict=True):
        if (
            len(values) != len(options)
            or not all(type(v) in (int, float) and 0 <= v <= 1 for v in values)
            or abs(sum(values) - 1) > 1e-4
        ):
            raise ValueError("invalid_member_probabilities")
        best = max(values)
        if values.count(best) != 1:
            raise ValueError("tied_member_vote")
        votes.append(dict(step, action=list(options)[values.index(best)]))
    return dict(
        mode="advice",
        model="home-decision-9b",
        executed=False,
        revision=frame["revision"],
        scene_id=frame["scene"]["id"],
        observed_at=frame["observed_at"],
        inference_ms=ms,
        steps=votes,
    )

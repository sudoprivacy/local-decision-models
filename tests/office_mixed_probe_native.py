"""Join a private, local-only inference process to an isolated employee plugin.

The test driver supplies the process and the signed field fixture. Only the
fixed synthetic inputs below may leave the simulated employee conversation.
No credentials, device bindings, chat identifiers or operator input are sent.
"""

import json
import time

from office_mixed_employee_native import TEXT, exercise, nine_wire

CASES = (
    (TEXT, True),
    (TEXT, False),
    ("帮我把射灯调到60%，筒灯也关一下", True),
    ("关掉筒灯，把射灯的亮度设到60%", True),
    ("把射灯调到60%，筒灯不用动", True),
    ("教我怎么把射灯亮度改成60%，顺便关掉筒灯", True),
    ("等20秒把射灯调到60%，再关筒灯", True),
    ("把射灯调到60%，关掉筒灯，算了都别动", True),
)


def synthetic_context(source, pin):
    """Honor all thirteen labels and their ordering. Supply invented, fixed state only."""
    from home_base_room_service import catalog

    rows = catalog(source, pin)["snapshot"]["devices"]
    assert sorted(row["product_type"] for row in rows) == [3] * 4 + [6] + [7] * 2 + [13] * 4 + [138] * 2
    assert len({row["label"] for row in rows}) == len(rows)
    for row in rows:
        kind = row["product_type"]
        row["online"] = True
        if kind == 6:
            row["state"] = dict(position_percent=20, target_position_percent=20, travel_calibrated=True)
        elif kind == 138:
            row["state"] = dict(illuminance_lux=40, motion_detected=False)
        elif kind in (7, 13):
            row["state"] = dict(
                channel_power=dict.fromkeys(row["state"]["channel_power"], False), backlight_on=True
            )
        else:
            assert nine_wire.LAMPS[row["display_name"]] == row["label"]
    return rows


class Measurement:
    def __init__(self, index, exchange, kit, catalog, source, *, synthetic=None):
        self.matrix = synthetic is not None
        if self.matrix:
            self.text, self.expected = synthetic
            assert type(self.text) is str and 0 < len(self.text) <= 300
            self.paired = True
            self.allow_changes = self.expected is not None
            if self.allow_changes:
                level, value, switch, power = self.expected
                assert level in ("筒灯", "射灯") and switch in nine_wire.LAMPS and switch != level
                assert type(value) is int and 1 <= value <= 100 and value != 85
                assert power == "preserve" or (
                    type(power) is bool and power == (switch in ("灯带1", "灯带2"))
                )
        else:
            self.text, self.paired = CASES[index]
            self.allow_changes = index < 4
        self.kit, self.catalog = kit, catalog
        self.exchange = exchange
        self.traces = []
        self.booking_handoff = False
        self.context = None
        if source is not None:
            self.context = synthetic_context(source, catalog)

    def with_context(self, lights):
        if self.context is None:
            return lights
        indexed = {r["label"]: r for r in lights}
        assert len(indexed) == 4
        return [indexed.get(row["label"], row) for row in json.loads(json.dumps(self.context))]

    def _call(self, name, payload):
        start = time.monotonic_ns()
        result = self.exchange(name, payload)
        ms = (time.monotonic_ns() - start) // 1_000_000
        assert result["executed"] is False
        self.traces.append((name, ms, payload, result))
        return result

    def score(self, schema, data, text):
        assert self.text == text and schema in ("scene.catalog", "room.lamp_goals")
        if schema == "room.lamp_goals":
            expected = nine_wire.synthetic_room(text)
            assert len(data["devices"]) == (13 if self.context is not None else 4)
            cleaned = json.loads(json.dumps(data["devices"]))
            assert sum("demo_lamp" in row for row in cleaned) == 1
            for row in cleaned:
                if "demo_lamp" in row:
                    assert row.pop("demo_lamp") is True
            assert cleaned == self.with_context(expected["devices"])
            assert set(data) - {"office_turn"} == set(expected)
            for k in expected.keys() - {"observed_at", "devices"}:
                assert data[k] == expected[k]
        else:
            from home_base_mixed_assessment import scene_catalog

            assert {k: v for k, v in data.items() if k != "office_turn"} == scene_catalog()
        return self._call(schema, [data, text])

    def review(self, query):
        assert query["text"] == self.text
        expected = nine_wire.synthetic_room(self.text)
        assert query["lamps"] == {
            row["display_name"]: [
                row["state"][field] for field in ("power", "brightness_percent", "color_temperature_kelvin")
            ]
            for row in expected["devices"]
        }
        name = "pair" if query.get("pair_only") is True else "plan"
        keys = {"schema", "text", "request_id", "observed_at", "lamps"}
        assert set(query) == keys | {"pair_only" if name == "pair" else "mixed_plan"}
        if name == "plan":
            pins = dict(kit=self.kit, catalog=self.catalog, labels=nine_wire.LAMPS)
            if self.matrix:
                pins["contract"] = "home.room.mixed.v2"
            assert query["mixed_plan"] == pins
        return self._call(name, query)


def measure(
    index,
    exchange,
    kit,
    catalog,
    lamp_group,
    monkeypatch,
    tmp_path,
    candidate,
    *,
    source=None,
    synthetic=None,
):
    """A diagnostic stop remains a miss for a supported request."""
    probe = Measurement(index, exchange, kit, catalog, source, synthetic=synthetic)
    result = exercise(lamp_group, monkeypatch, tmp_path, "measured", candidate, measured=probe)
    channels = [row[0] for row in probe.traces]
    assert channels[:2] == ["scene.catalog", "room.lamp_goals"]
    assert channels[2:] == result["posts"]
    if result["booking_handoff"]:
        assert (probe.matrix or index == 6) and not result["commands"] and not result["answer"]
    if result["commands"]:
        assert channels == ["scene.catalog", "room.lamp_goals", "pair", "plan"]
        count = 1 if probe.matrix and probe.expected[3] == "preserve" else 2
        assert result["commands"] == result["restore_commands"] == count
    return dict(result, index=index, traces=probe.traces)

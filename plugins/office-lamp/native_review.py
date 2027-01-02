"""Local second opinions for a supervised trial or already eligible named lamp turns."""

import hashlib
import http.client
import json
import os
import re
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "residential.review_power.v1"
ORIGIN = "http://127.0.0.1:18769"
DAILY_FILE = "office-named-power-review.json"
DAILY_SCHEMA = "office.named-power-review.v1"


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")


def _valid_scope(record):
    common = {"binding", "mode", "until", "nonce"}
    if set(record) == common | {"lamp"}:
        return isinstance(record["lamp"], str) and bool(record["lamp"])
    if set(record) != common | {"targets"}:
        return False
    return _valid_targets(record["targets"])


def _valid_targets(targets):
    if type(targets) is not dict or not 1 <= len(targets) <= 4:
        return False
    identities = set()
    for name, rule in targets.items():
        if (not name or name.strip() != name or type(rule) is not dict
                or set(rule) != {"identity", "powers"}):
            return False
        identity, powers = rule["identity"], rule["powers"]
        if (not isinstance(identity, str) or not re.fullmatch(r"(?:primary:)?[0-9a-f]{64}", identity)
                or identity in identities or type(powers) is not list or not 1 <= len(powers) <= 2
                or not all(type(p) is bool for p in powers) or len(set(powers)) != len(powers)):
            return False
        identities.add(identity)
    return True


def window(policy):
    # This file can only narrow the site's existing rights. It carries no secret.
    binding = Path(os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json")))
    path = binding.with_name("office-native-review.json")
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    record = json.loads(raw, object_pairs_hook=unique)
    if (type(record) is not dict or not _valid_scope(record)
            or record["binding"] != hashlib.sha256(encode(policy)).hexdigest()
            or record["mode"] not in ("preview", "supervised")
            or type(record["until"]) is not int or not 0 < record["until"] - time.time() <= 1800
            or not re.fullmatch("[a-f0-9]{32}", record["nonce"])):
        raise ValueError("inactive trial")
    return record


def daily_profile(policy):
    """Optional extra checks, never a grant. A changed registration cannot silently fall back."""
    binding = Path(os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json")))
    path = binding.with_name(DAILY_FILE)
    if path.is_symlink():
        raise ValueError("invalid review profile")
    try:
        with path.open("rb") as stream:
            data = stream.read(8193)
    except FileNotFoundError:
        return None
    if len(data) > 8192:
        raise ValueError("oversized review profile")
    record = json.loads(data, object_pairs_hook=unique)
    if (type(record) is not dict or set(record) != {"schema", "binding", "mode", "nonce", "targets"}
            or record["schema"] != DAILY_SCHEMA or record["mode"] not in ("preview", "review")
            or record["binding"] != hashlib.sha256(encode(policy)).hexdigest()
            or not isinstance(record["nonce"], str) or not re.fullmatch("[0-9a-f]{32}", record["nonce"])
            or not _valid_targets(record["targets"]) or len(record["targets"]) != 4):
        raise ValueError("invalid review profile")
    return record


def active_profile(policy, *, daily):
    trial = window(policy)
    if trial is None:
        return daily_profile(policy) if daily else None
    if daily or daily_profile(policy) is not None:
        raise ValueError("overlapping review profiles")
    return trial


def check_scope(record, name, goal, identity):
    """Check the reviewed target against local rights without hinting it to either model."""
    if "targets" in record:
        rule = record["targets"].get(name)
        if not rule or rule["identity"] != identity or goal not in rule["powers"]:
            raise ValueError("unregistered lamp or direction")
    elif record["lamp"] != name:
        raise ValueError("wrong trial lamp")


def provider(model, name, path):
    root = model.root_client
    url = ORIGIN + path
    if (model.model_name.rsplit("/", 1)[-1] != name
            or str(model.openai_api_base).rstrip("/") != url or str(root.base_url).rstrip("/") != url
            or type(root.api_key) is not str or not re.fullmatch("[!-~]{32,512}", root.api_key)):
        raise ValueError("unregistered provider")
    return "Bearer " + root.api_key


def post(model, context, policy, body):
    nine = provider(model, "home-decision-9b", "/v1")
    mentor = context.model_factory.get_chat_model(policy["scene_booking"]["mentor_model"], max_retries=0)
    second = provider(mentor, "scene-mentor", "/booking/v1")
    if nine == second:
        raise ValueError("separate providers required")
    with closing(http.client.HTTPConnection("127.0.0.1", 18769, timeout=16)) as con:
        con.request("POST", "/booking/v1/review-power", body, {
            "Authorization": second, "X-Decision-Authorization": nine, "Content-Type": "application/json",
        })
        response = con.getresponse()
        data = response.read(65537)
        if response.status != 200 or len(data) > 65536:
            raise ValueError("review unavailable")
        return json.loads(data, object_pairs_hook=unique)


def lamps(snapshot):
    by_name = {}
    for row in snapshot["devices"]:
        if row["online"] is not True:
            raise ValueError("offline device")
        if row["product_type"] == 3:
            name = row["display_name"]
            state = row["state"]
            if (type(name) is not str or not name or name in by_name or type(state["power"]) is not bool
                    or type(state["brightness_percent"]) is not int or type(state["color_temperature_kelvin"]) is not int):
                raise ValueError("invalid lamp")
            by_name[name] = [state["power"], state["brightness_percent"], state["color_temperature_kelvin"]]
    if len(by_name) != 4 or snapshot.get("absolute_lamp_power") is not True:
        raise ValueError("incomplete installation")
    return by_name


def current(snapshot):
    observed = datetime.fromisoformat(snapshot["observed_at"])
    if observed.tzinfo is None or not -1 <= (datetime.now(timezone.utc) - observed).total_seconds() <= 15:
        raise ValueError("stale observation")
    return observed


def stable(before, after):
    if (current(after) <= current(before) or lamps(before) != lamps(after)
            or not before.get("lamp_bindings") or before["lamp_bindings"] != after.get("lamp_bindings")):
        return False
    # Motion/lux telemetry may vary. Compare all actuator states and identities.
    def actuators(sample):
        return sorted((d["label"], d["product_type"], d.get("display_name"), encode(d["state"]))
                      for d in sample["devices"] if d["product_type"] != 138)
    return actuators(before) == actuators(after)


def exact_room_power(text, snapshot, result):
    """A definite single-lamp result needs only a blind vote and fresh full-room confirmation."""
    names = [name for name in lamps(snapshot) if name in text]
    if (len(names) != 1 or result.get("action") not in ("turn_on", "turn_off")
            or result.get("observed_at") != snapshot["observed_at"] or result.get("mode") != "advice"
            or result.get("model") != "home-decision-9b" or result.get("executed") is not False
            or type(result.get("inference_ms")) is not int or result["inference_ms"] < 0
            or result.get("request_purpose")
            or any(k in result for k in ("members", "room_kelvin", "room_brightness", "same_lamp_open"))):
        return None
    name, = names
    row, = (r for r in snapshot["devices"] if r.get("display_name") == name)
    if result.get("target") != row["label"]:
        return None
    return name, result["action"] == "turn_on"


class Declined(ValueError):
    """A validated refusal for display only. Never a proposal or retry."""


class NotImmediate(Declined):
    """A purpose check found no immediate operation. Keep a read-only room decision."""


def _refusal(text, snapshot, evidence):
    from unicodedata import normalize

    if evidence == {"source": "independent_review", "reason": "unknown_location"}:
        return "无法确认你说的位置是否属于当前房间。请核对房间和设备名。本次没有发送设备指令。"
    if (type(evidence) is not dict or set(evidence) != {"source", "reason", "span"}
            or evidence["source"] != "independent_review" or evidence["reason"] != "additional_device"):
        return None
    span = evidence["span"]
    if (type(span) is not list or len(span) != 2 or not all(type(i) is int for i in span)
            or not 0 <= span[0] < span[1] <= len(text)):
        return None
    # Only quote a short literal from this turn. The reviewer knows lamps,
    # not the whole room. Check aliases and numbered families here.
    name = text[span[0]:span[1]]
    if not re.fullmatch(r"[一-鿿]{2,12}[0-9]{0,2}", name) or text.count(name) != 1:
        return None
    literal = normalize("NFKC", name)
    for row in snapshot["devices"]:
        for value in (row["label"], row.get("display_name")):
            if value:
                alias = normalize("NFKC", value)
                if literal in alias or alias in literal:
                    return "这句话涉及多台设备，当前方案没有覆盖完整请求。本次没有发送设备指令，请分开说。"
    return f"本房间的登记名称中没有匹配到「{name}」。请核对设备名或房间。整条指令都没有执行。"


def _request(model, context, policy, text, snapshot, timings, *, independent, pair=False):
    current(snapshot)
    states = lamps(snapshot)
    request = dict(schema=SCHEMA, text=text, request_id=uuid.uuid4().hex,
                   observed_at=snapshot["observed_at"], lamps=states)
    if pair:
        if independent:
            raise ValueError("conflicting review modes")
        request["pair_only"] = True
    elif independent:
        # Do not transmit the room's answer, allowed lamps or direction to the reviewer.
        request["review_only"] = True
    body = encode(request)
    started = time.monotonic()
    reply = post(model, context, policy, body)
    timings["native_review_ms"] = round((time.monotonic() - started) * 1000)
    if (type(reply) is not dict or set(reply) != {"schema", "request_id", "observed_at", "binding", "executed",
                                                  "evidence", "review", "elapsed_ms"}
            or any(reply[k] != request[k] for k in ("schema", "request_id", "observed_at"))
            or reply["binding"] != hashlib.sha256(body).hexdigest() or reply["executed"] is not False
            or type(reply["elapsed_ms"]) is not int or not 0 <= reply["elapsed_ms"] <= 15000):
        raise ValueError("mismatched response")
    timings["native_dgx_ms"] = reply["elapsed_ms"]
    if independent and reply["evidence"] != {"source": "independent_review"}:
        if reply["review"] is None:
            note = _refusal(text, snapshot, reply["evidence"])
            if note:
                raise Declined(note)
        raise ValueError("wrong reviewer mode")
    return reply, states


def pair_goals(model, context, policy, text, snapshot, timings):
    """Validate a non-executing pair opinion. Never synthesize a field score."""
    reply, states = _request(model, context, policy, text, snapshot, timings, independent=False, pair=True)
    proof = reply["evidence"]
    names = {name for name in states if name in text}
    if (reply["review"] is not None or type(proof) is not dict or proof.get("source") != "independent_pair"
            or len(names) != 2):
        raise ValueError("not a pair opinion")
    if set(proof) == {"source", "reason"}:
        messages = {
            "scope": "整条请求涉及的设备与这两盏灯不一致。请核对设备范围。",
            "location": "无法确认你说的位置是否属于当前房间。请核对房间和灯名。",
            "order": "这条请求对时间或先后顺序有要求，不能把两项同时执行。",
            "not_immediate": "无法确认是否要立即调整这两盏灯。",
            "incomplete": "没有核实两盏灯各自的完整目标。请分别说明要如何调整。",
        }
        error = NotImmediate if proof["reason"] == "not_immediate" else Declined
        raise error(messages[proof["reason"]] + "本次没有发送设备指令。")
    if set(proof) != {"source", "goals"} or type(proof["goals"]) is not dict or set(proof["goals"]) != names:
        raise ValueError("incomplete pair")
    goals = {}
    for name in sorted(names, key=text.index):
        item = proof["goals"][name]
        if type(item) is not dict or set(item) != {"op", "value"}:
            raise ValueError("malformed pair role")
        op, value = item["op"], item["value"]
        if op == "bright":
            if (type(value) is not int or not 1 <= value <= 100
                    or not re.search(r"(?<![\d.+-])" + str(value) + "[%％]", text)):
                raise ValueError("unbound brightness")
        elif op not in ("on", "off", "preserve") or value is not None:
            raise ValueError("unsupported pair role")
        goals[name] = (op, value)
    if sum(op == "bright" for op, _ in goals.values()) > 1:
        raise ValueError("multiple brightness bindings")
    if all(op == "preserve" for op, _ in goals.values()):
        raise ValueError("empty pair")
    return goals


PAIR_FILE = "office-pair-trial.json"
PAIR_SCHEMA = "office.opposed-power-trial.v1"
PAIR_DAILY_FILE = "office-opposed-power.json"
PAIR_DAILY_SCHEMA = "office.opposed-power.v1"
PAIR_PLANNED_SCHEMA = "office.opposed-power.v2"


def validate_planner(planner):
    if (type(planner) is not dict or set(planner) != {"kit", "catalog"}
            or any(type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin)
                   for pin in planner.values())):
        raise ValueError("invalid room planner pins")


def _pair_scope(profile, powers, before):
    if (profile["mode"] != "review" or len(powers) != 2 or set(powers.values()) != {True, False}
            or any(type(v) is not bool for v in powers.values())
            or set(before) != set(profile["targets"]) or not set(powers) <= set(before)
            or any(type(v) is not bool for v in before.values())):
        raise ValueError("not a reviewed power pair")
    for name, power in powers.items():
        check_scope(profile, name, power, profile["targets"][name]["identity"])


def pair_digest(profile, text, powers, before):
    """Pin one reviewed turn without supplying the model with an answer."""
    _pair_scope(profile, powers, before)
    return hashlib.sha256(encode([PAIR_SCHEMA, profile, text, powers, before])).hexdigest()


def _pair_file(filename):
    binding = Path(os.environ.get("MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json")))
    path = binding.with_name(filename)
    if path.is_symlink():
        raise ValueError("invalid pair approval")
    try:
        with path.open("rb") as stream:
            data = stream.read(2049)
    except FileNotFoundError:
        return None
    if len(data) > 2048:
        raise ValueError("oversized pair approval")
    record = json.loads(data, object_pairs_hook=unique)
    if type(record) is not dict:
        raise ValueError("invalid pair file")
    return record


def pair_trial(profile, text, powers, before):
    """Operator review is for one exact turn. It cannot overlap a standing registration."""
    record = _pair_file(PAIR_FILE)
    if record is None:
        return None
    if _pair_file(PAIR_DAILY_FILE) is not None:
        raise ValueError("overlapping pair registrations")
    if (type(record) is not dict or set(record) != {"schema", "digest", "mode", "nonce", "until"}
            or record["schema"] != PAIR_SCHEMA or record["mode"] not in ("preview", "supervised")
            or type(record["until"]) is not int or not 0 < record["until"] - time.time() <= 600
            or not isinstance(record["nonce"], str) or not re.fullmatch("[a-f0-9]{32}", record["nonce"])):
        raise ValueError("invalid pair approval")
    return record if record["digest"] == pair_digest(profile, text, powers, before) else None


def standing_pair(profile):
    """Bind to preapproved device pairs and the current employee review, never to wording."""
    record = _pair_file(PAIR_DAILY_FILE)
    if record is None:
        return None
    fields = {"schema", "profile", "pairs", "mode", "nonce"}
    if record.get("schema") == PAIR_PLANNED_SCHEMA:
        fields.add("planner")
        validate_planner(record.get("planner"))
    if (set(record) != fields or record["schema"] not in (PAIR_DAILY_SCHEMA, PAIR_PLANNED_SCHEMA)
            or record["mode"] not in ("preview", "direct")
            or not isinstance(record["nonce"], str) or not re.fullmatch("[0-9a-f]{32}", record["nonce"])
            or profile["mode"] != "review" or record["profile"] != hashlib.sha256(encode(profile)).hexdigest()
            or _pair_file(PAIR_FILE) is not None):
        raise ValueError("invalid pair registration")
    validate_pairs(profile, record["pairs"])
    return record


def validate_pairs(profile, pairs):
    if (type(pairs) is not list or not 1 <= len(pairs) <= 6
            or any(type(pair) is not list or len(pair) != 2
                   or not all(isinstance(n, str) and n in profile["targets"] for n in pair)
                   or pair[0] >= pair[1] for pair in pairs)
            or sorted({tuple(pair) for pair in pairs}) != list(map(tuple, pairs))):
        raise ValueError("expected distinct registered lamp pairs")
    for pair in pairs:
        for n in pair:
            for direction in (True, False):
                check_scope(profile, n, direction, profile["targets"][n]["identity"])


def pair_access(profile, text, powers, before):
    _pair_scope(profile, powers, before)
    record = standing_pair(profile)
    if record is None:
        return pair_trial(profile, text, powers, before)
    return record if sorted(powers) in record["pairs"] else None


def claim_pair(db, registration, policy, message, code, sample):
    """Run under the journal's write lock. An uncertain dispatch freezes later pairs."""
    db.execute("CREATE TABLE IF NOT EXISTS pair_claims(nonce TEXT PRIMARY KEY, code TEXT UNIQUE)")
    nonce = registration["nonce"]
    if registration["schema"] in (PAIR_DAILY_SCHEMA, PAIR_PLANNED_SCHEMA):
        nonce = hashlib.sha256(encode([nonce, message])).hexdigest()
    # Serialize distinct messages as well as duplicate submissions. A room sample
    # taken while another write was in flight cannot start a second packet.
    db.execute("CREATE TABLE IF NOT EXISTS pair_completions(code TEXT PRIMARY KEY, observed REAL NOT NULL)")
    if db.execute(
            "SELECT 1 FROM pair_claims c JOIN batches b USING(code) LEFT JOIN pair_completions p USING(code) "
            "WHERE b.actor=? AND b.thread=? AND (b.state!='complete' OR p.observed>=?) LIMIT 1",
            (policy["actor"], policy["thread"], current(sample).timestamp())).fetchone():
        return False
    return db.execute("INSERT OR IGNORE INTO pair_claims VALUES (?,?)", (nonce, code)).rowcount == 1


def member_vote(raw, name, before):
    """A 9B vote sees the employee's original words and one real observation, never a proposed goal."""
    item = json.loads(raw, object_pairs_hook=unique)
    if (type(item) is not dict or set(item) != {"model", "mode", "executed", "inference_ms",
                                                 "lamp_name", "power_before", "model_action"}
            or item["model"] != "home-decision-9b" or item["mode"] != "advice"
            or item["executed"] is not False or type(item["inference_ms"]) is not int
            or not 0 <= item["inference_ms"] <= 15000 or item["lamp_name"] != name
            or type(before) is not bool or item["power_before"] is not before
            or item["model_action"] not in ("turn_on", "turn_off", "keep")):
        raise ValueError("incomplete lamp vote")
    return item


def verify_transitions(initial, current_sample, powers):
    """Two full reads must agree on every actuator except the intended power changes."""
    from copy import deepcopy

    expected = deepcopy(initial)
    for row in expected["devices"]:
        name = row.get("display_name")
        if row["product_type"] == 3 and name in powers:
            row["state"]["power"] = powers[name]
    return stable(expected, current_sample)


def compare_pair(snapshot, result, goals):
    """Let only an unchanged, fully covered original proposal continue along its own route."""
    labels = {row["display_name"]: row["label"] for row in snapshot["devices"] if row["product_type"] == 3}
    action = {"turn_on": "on", "turn_off": "off"}.get(result["action"])
    want = {labels[name]: op for name, (op, _) in goals.items() if op != "preserve"}
    if action and not any(k in result for k in ("room_brightness", "room_kelvin", "same_lamp_open",
                                                 "room_contact", "room_backlight", "curtain_position")):
        if result["target"] == "group":
            members = result["members"]
            if (type(members) is list and len(members) == len(want) == 2
                    and {label: action for label in members} == want):
                return None
        elif want == {result["target"]: action}:
            return None
    parts = []
    for name, (op, value) in goals.items():
        change = {"on": "打开", "off": "关闭", "preserve": "保持不变", "bright": f"亮度调到 {value}%"}[op]
        parts.append(name + change)
    summary = "待核对的方案是" + "，".join(parts) + "。两盏灯均未操作。"
    operations = {op for op, _ in goals.values()}
    if len(goals) == 2 and "bright" in operations and operations & {"on", "off"}:
        name = next(n for n, (op, _) in goals.items() if op == "bright")
        row, = (d for d in snapshot["devices"] if d["product_type"] == 3 and d["display_name"] == name)
        note = "目前不能把调亮度和另一盏灯的开关一起执行，请分开发送。"
        if row.get("online") is True and row["state"].get("power") is False:
            note += f"刚才读到{name}关着，调亮度前需要先开灯。"
        return summary + note
    if (operations == {"on", "preserve"} and result.get("action") == "clarify"
            and result.get("power_confirmation_required") is True):
        name = next(n for n, (op, _) in goals.items() if op == "on")
        if result.get("target") == labels[name]:
            return summary + f"未能确认现在要打开{name}。如果只想开这盏灯，请单独发送「打开{name}」。"
    return summary + "整组执行条件尚未满足。"


def review_scope(model, context, policy, text, snapshot, timings, *, group=None, unchanged=None):
    """Veto only. Never turn an abstention or a state observation into a write."""
    if unchanged is not None and group is not None:
        raise ValueError("conflicting scope checks")
    reply, _ = _request(model, context, policy, text, snapshot, timings, independent=True)
    if group is None and unchanged is None:
        return
    name, goal = unchanged if unchanged is not None else group
    vote = reply["review"]
    if (type(vote) is not dict or vote.get("power") is not goal or vote != {"target": name, "power": goal}):
        if unchanged is not None:
            raise Declined("未能核实你说的灯和目标状态。请说明房间、灯名和要做的操作。本次没有发送设备指令，也没有创建预约。")
        raise Declined("当前方案只包含一盏灯，无法核实整句要求。本次没有发送设备指令，请分开说。")


def plan(model, context, policy, text, snapshot, timings, *, exact=None):
    reply, states = _request(model, context, policy, text, snapshot, timings, independent=exact is not None)
    vote = reply["review"]
    if exact is not None:
        name, goal = exact
        if (type(vote) is not dict or vote.get("power") is not goal
                or vote != {"target": name, "power": goal}):
            return None
        timings["native_reused_room"] = 1
        return name, goal, [], False
    if vote is None and reply["evidence"] is None:
        return None
    if (type(vote) is not dict or set(vote) != {"power", "target"} or type(vote["power"]) is not bool
            or type(vote["target"]) is not str):
        raise ValueError("invalid independent review")
    name = vote["target"]
    if name not in states or name not in text:
        raise ValueError("out of scope")
    power = vote["power"]
    step = {"设备": name, "动作": "on" if power else "off", "值": None}
    preserve = sorted(n for n in states if n != name and n in text)
    evidence = reply["evidence"]
    if (type(evidence) is not dict or set(evidence) != {"计划", "9B", "路径", "实物写入", "云端调用"}
            or evidence["实物写入"] is not False or evidence["云端调用"] is not False
            or evidence["计划"] != {"步骤": [step], "保持原状": preserve}
            or evidence["路径"] not in ("本地 9B", "本地 9B → 本地 30B 对照")):
        raise ValueError("incomplete proposal")
    first = evidence["9B"]
    named_review = False
    if first["动作"] == "clarify" and first["候选"] is None:
        if evidence["路径"] == "本地 9B":
            raise ValueError("missing role review")
        if "待确认目标" in first or "逐灯复核" in first:
            required = {lamp: "keep" for lamp in preserve}
            required[name] = "turn_on" if power else "turn_off"
            if first.get("待确认目标") != name or first.get("逐灯复核") != required:
                raise ValueError("incomplete role review")
            named_review = True
    elif (first["动作"] != ("turn_on" if power else "turn_off")
          or first["候选"] != {"步骤": [step], "保持原状": []}):
        raise ValueError("conflicting proposal")
    if preserve and evidence["路径"] == "本地 9B":
        raise ValueError("missing preservation check")
    return name, power, preserve, named_review

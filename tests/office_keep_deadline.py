"""Measure the second 9B decision up to the unmodified lamp baseline verifier.

For isolated experiments only. No gateway, runtime identity, real key path or
dispatch callback. Only a stage and elapsed times leave this process boundary.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from time import monotonic_ns
from types import ModuleType
from uuid import uuid4


def _module(path, pin):
    source = Path(path).read_bytes()
    if sha256(source).hexdigest() != pin:
        raise ValueError("unexpected_fixture_source")
    mod = ModuleType(Path(path).stem)
    exec(compile(source, mod.__name__, "exec"), vars(mod))
    return mod


def load_sources(directory):
    """Require exact LF blobs from fd3cab84. The receipt blob also matches 7fa1e7d8."""
    root = Path(directory)
    native = _module(
        root / "native_review.py", "b003ea5d4d8e65dd363143bf8473fc891644ff9cdd9f441be94be52a5d84486c"
    )
    receipt = _module(
        root / "lamp_score_receipt.py", "2a6243712b9884ff1f305ee07d3d8d61cdba4239a82042874bdc65ef4569588c"
    )
    return native, receipt


@dataclass(frozen=True)
class Result:
    stage: str
    score_ms: float | None = None
    verify_ms: float | None = None
    age_ms: float | None = None


def _elapsed(start):
    return (monotonic_ns() - start) / 1e6


def _age(snap):
    return (datetime.now(UTC) - datetime.fromisoformat(snap["observed_at"])).total_seconds() * 1000


def _measure(turn, capture, native, receipt, key):
    text = turn.text
    turn.prepare_intent()
    before = capture()
    first = turn.score(text, before)
    if first["action"] == "hold":
        return Result("not_applicable")
    review = dict(
        schema=native.SCHEMA,
        text=text,
        observed_at=before["observed_at"],
        lamps=native.lamps(before),
        request_id=uuid4().hex,
        pair_only=True,
    )
    turn.pair(review)
    opinion = turn.agreement(text, before)
    if opinion is None:
        return Result("disagree")
    name, goal, _ = opinion
    power = review["lamps"][name][0]
    if power is goal:
        return Result("already_at_goal")
    snap = capture()
    start = monotonic_ns()
    if not native.stable(before, snap):
        return Result("unstable")
    if not 0 <= _age(snap) <= 2000:
        return Result("invalid_initial_age")
    fresh = turn.score(text, snap, confirmation=True)
    score_ms = _elapsed(start)
    (row,) = (d for d in snap["devices"] if d.get("display_name") == name)
    if not (
        fresh["observed_at"] == snap["observed_at"]
        and first["observed_at"] == before["observed_at"]
        and first["target"] == fresh["target"] == row["label"]
        and first["action"] == fresh["action"] == ("turn_on" if goal else "turn_off")
        and first["executed"] is fresh["executed"] is False
        and row["state"]["power"] is power
    ):
        return Result("unconfirmed", score_ms)
    context = receipt.lamp_context(
        "fixture", "fixture", uuid4().hex, text, snap["lamp_bindings"][name].get("target_handle")
    )
    fields = {k: fresh[k] for k in ("mode", "model", "executed", "inference_ms")}
    fields.update(model_action=fresh["action"], lamp_name=name, power_before=power)
    advice = receipt.sign(key, fields, context, receipt.NAMED_LAMP)
    try:
        baseline = receipt.bind_observation(key, snap, advice)
        body = receipt.verify_lamp_baseline(key, context, advice, baseline)
    except ValueError as error:
        if str(error) != "Invalid lamp observation time" or _age(snap) <= 2000:
            raise
        return Result("expired", score_ms, _elapsed(start), _age(snap))
    if body["observed_at"] != snap["observed_at"]:
        raise ValueError("different_signed_observation")
    return Result("verified", score_ms, _elapsed(start), _age(snap))


def measure(turn, capture, native, receipt):
    """Use a disposable random test key, never return signed data or any household details."""
    with TemporaryDirectory() as temp:
        key = Path(temp) / "fixture.key"
        key.write_text(token_hex(32), encoding="ascii")
        return _measure(turn, capture, native, receipt, key)

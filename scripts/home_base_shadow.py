"""Private room-planning candidate, with no gateway or scheduling interface.

The caller pins the 9B release independently and supplies its scoring function.
The request-facing entry point accepts the original room and text only.
"""

from __future__ import annotations

import json
from dataclasses import astuple, dataclass
from pathlib import Path

import home_base_lamp_equivalence as eq
import home_base_readout_pack as pack
import home_base_speaker as speaker
from home_base_prepare import encoded, private_path, sha

plans, routes = eq.plans, eq.routes
VERSION = "home.offline.shadow.v1"
ROLES = (
    "backlight_off",
    "backlight_on",
    "brightness",
    "close:1",
    "close:2",
    "fully_closed",
    "fully_open",
    "halt",
    "kelvin",
    "lux",
    "motion",
    "off",
    "on",
    "open:1",
    "open:2",
    "position",
    "preserve",
    "run",
    "status",
)
LAYOUT = (
    tuple(sorted(plans.ROUTES)),
    ROLES,
    tuple(sorted(plans.TASKS)),
    ("now", "wait"),
    plans.ROUTES,
    eq.lamps.ROLES,
    ("combined",),
)
WIDTH = (2, 1, 1, 1, 2, 2, 2)


@dataclass(frozen=True)
class Keys:
    base: str
    plan: str
    purpose: str
    scope: str
    lamps: str
    speech: str


def _schema(keys):
    if (
        type(keys) is not Keys
        or not all(plans._pin(k) for k in astuple(keys))
        or len(set(astuple(keys))) != 6
    ):
        raise ValueError("invalid_shadow_keys")
    for i, names in enumerate(LAYOUT):
        for j, role in enumerate(names):
            if i < 2:
                key = keys.plan
            elif i < 4:
                key = plans._view(keys.purpose, i - 2, role)
            elif i == 4:
                key = routes.head_key(keys.scope, keys.plan, "flat", 0, role)
            elif i == 5:
                key = eq.head_key(keys.lamps, "context", role)
            else:
                key = sha(encoded([speaker.VERSION, role, keys.speech]))
            yield i, role, f"bank-{i}-{j}.safetensors", key


def _inventory(keys, hashes):
    schema = tuple(_schema(keys))
    if type(hashes) is not list or len(hashes) != len(schema) or not all(plans._pin(x) for x in hashes):
        raise ValueError("invalid_shadow_inventory")
    return encoded([VERSION, plans.frames.VERSION, astuple(keys), LAYOUT, hashes])


def export(destination: Path, keys: Keys, sources: tuple):
    """Copy pre-verified checkpoints by digest. Publish the manifest last."""
    schema = tuple(_schema(keys))
    if (
        type(sources) is not tuple
        or len(sources) != len(LAYOUT)
        or any(
            type(bank) is not dict or set(bank) != set(names)
            for bank, names in zip(sources, LAYOUT, strict=True)
        )
    ):
        raise ValueError("incomplete_shadow_banks")
    private_path(destination)
    destination.mkdir(mode=0o700)
    hashes = []
    for i, name, file, key in schema:
        path, pin = sources[i][name]
        pack.restore(path, pin, key)
        data = path.read_bytes()
        if sha(data) != pin:
            raise ValueError("changed_shadow_source")
        with (destination / file).open("xb") as f:
            f.write(data)
        hashes.append(pin)
    doc = _inventory(keys, hashes)
    _load_banks(destination, keys, hashes)
    with (destination / "manifest.json").open("xb") as f:
        f.write(doc)
    return sha(doc)


def _load_banks(root, keys, hashes):
    banks = tuple({} for _ in LAYOUT)
    width = None
    for (i, name, file, key), pin in zip(_schema(keys), hashes, strict=True):
        h = pack.restore(root / file, pin, key)
        if width is None:
            width = len(h.center) // 2
        if not width or len(h.center) != WIDTH[i] * width:
            raise ValueError("wrong_shadow_width")
        banks[i][name] = h
    return banks


@dataclass(frozen=True, repr=False)
class Candidate:
    keys: Keys
    digest: str
    banks: tuple

    def replay(self, room, text, activation):
        """For offline evaluation using the original bound activation only."""
        frame = plans.frames.identify(room, text)
        fs = (frame,)
        xs = (activation,)
        banks = self.banks
        k = self.keys
        base = plans.predict(banks[:2], fs, xs, contract=k.plan)
        (rp,) = routes.predict((banks[4],), fs, xs, base, source=k.plan, contract=k.scope, arm="flat")
        (purpose,) = plans.purposes(banks[2:4], fs, xs, contract=k.purpose)
        if eq.lamps.supports(frame):
            (member,) = eq.predict(banks[5], fs, xs, contract=k.lamps, arm="context")
            rp, _, _ = eq.evaluate(
                room, text, rp, member, purpose, route_key=k.scope, member_key=k.lamps, review_key=k.purpose
            )
        (vote,) = speaker.predict(banks[6]["combined"], fs, xs, contract=k.speech, arm="combined")
        return speaker.reviewed(
            room, text, rp, purpose, vote, plan_key=rp.contract, purpose_key=k.purpose, speaker_key=k.speech
        )

    def bind(self, *, base_digest, head, score):
        """Capture exactly one bound forward. Never accept outside votes or features."""
        if self.keys.base != base_digest or not callable(score):
            raise ValueError("wrong_shadow_base")

        def ask(room, text):
            frame, record, vector = plans.frames.capture(room, text, head, score)
            decision = self.replay(room, text, (frame.binding, vector))
            return dict(
                schema=VERSION,
                mode="advice",
                executed=False,
                scheduled=False,
                cloud=False,
                binding=sha(encoded([self.digest, frame.binding, astuple(decision)])),
                route=decision.route,
                steps=decision.steps,
                preserve=decision.preserve,
                inference_ms=record["ms"],
            )

        return ask


def load(root: Path, *, digest: str, base_digest: str):
    private_path(root)
    path = root / "manifest.json"
    if (
        not plans._pin(digest)
        or not plans._pin(base_digest)
        or root.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 16384
    ):
        raise ValueError("invalid_shadow_location")
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError("wrong_shadow_digest")
    doc = json.loads(data)
    if type(doc) is not list or len(doc) != 5 or type(doc[2]) is not list or len(doc[2]) != 6:
        raise ValueError("invalid_shadow_manifest")
    keys = Keys(*doc[2])
    if keys.base != base_digest or data != _inventory(keys, doc[-1]):
        raise ValueError("wrong_shadow_release")
    if {f.name for f in root.iterdir()} != {"manifest.json", *(x[2] for x in _schema(keys))}:
        raise ValueError("unexpected_shadow_files")
    banks = _load_banks(root, keys, doc[-1])
    if path.read_bytes() != data:
        raise ValueError("changed_shadow_manifest")
    return Candidate(keys, digest, banks)

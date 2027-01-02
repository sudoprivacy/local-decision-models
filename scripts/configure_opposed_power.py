"""Opt into repeatable opposite power requests on already enrolled device pairs.

The deployment operator passes a fresh trusted room snapshot and the installed
plug-in. Only a matching preview can be promoted. No new field rights, credentials,
user phrases or desired lamp states are stored in this profile.
"""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


def configure_pairs(home, native, site, policy, observation, pairs, mode, *, expected=None, apply=False,
                    planner=None):
    binding = Path(home) / ".mosswork/office-lamp-binding.json"
    marker = binding.with_name(native.PAIR_DAILY_FILE)
    if (mode not in ("preview", "direct", "disable") or type(apply) is not bool
            or binding.resolve() != Path(os.environ.get(
                "MOSSWORK_LAMP_BINDING", Path.home() / ".mosswork/office-lamp-binding.json")).resolve()
            or binding.is_symlink() or marker.is_symlink()):
        raise ValueError("unexpected installation")

    def read():
        if marker.is_symlink():
            raise ValueError("unexpected link")
        try:
            return marker.read_bytes()
        except FileNotFoundError:
            return None

    prior = read()
    digest = hashlib.sha256(prior).hexdigest() if prior is not None else None
    if digest != expected:
        raise ValueError("check prior registration")
    if mode == "disable":
        # An exact rollback is still possible after the underlying rights expire.
        if apply and prior is not None:
            if read() != prior:
                raise ValueError("registration changed")
            marker.unlink()
        return None

    def checked():
        native.current(observation)
        profile = native.active_profile(policy, daily=True)
        if (not profile or profile["mode"] != "review" or binding.is_symlink()
                or json.loads(binding.read_bytes(), object_pairs_hook=native.unique) != policy
                or native._pair_file(native.PAIR_FILE) is not None or not policy.get("web_score_key_file")
                or not all(policy.get(k) is True for k in ("room_batch_control", "room_lamp_control",
                                                            "room_named_lamp_control"))
                or not all(observation.get(k) is True for k in ("group_lamp_member_goals", "group_lamp_power"))
                or policy.get("legacy_field_transport") or not site._baseline_enabled(policy)
                or not site._baseline_enabled(policy, group=True)):
            raise ValueError("active employee and group control required")
        observed = native.lamps(observation)
        if set(observed) != set(profile["targets"]):
            raise ValueError("room changed")
        for row in observation["devices"]:
            if row["product_type"] == 3:
                name = row["display_name"]
                bound = site.absolute_binding(policy, observation, row)
                if (not bound or bound[0] != profile["targets"][name]["identity"]
                        or bound[1]["power"] is not observed[name][0] or row.get("online") is not True):
                    raise ValueError("mismatched lamp binding")
        return profile

    profile = checked()
    if planner is not None:
        native.validate_planner(planner)
        planner = dict(planner)
    if not isinstance(pairs, (list, tuple)) or not all(isinstance(pair, (list, tuple)) for pair in pairs):
        raise ValueError("expected explicit pairs")
    keys = sorted(sorted(pair) for pair in pairs)
    native.validate_pairs(profile, keys)
    if prior is None:
        if mode != "preview":
            raise ValueError("require preview first")
    else:
        active = native.standing_pair(profile)
        if (not active or active["pairs"] != keys or active.get("planner") != planner
                or active["mode"] != "preview" or mode != "direct"):
            raise ValueError("promotion requires the original pair scope")
    entry = dict(schema=native.PAIR_DAILY_SCHEMA, profile=hashlib.sha256(native.encode(profile)).hexdigest(),
                 pairs=keys, nonce=uuid4().hex, mode=mode)
    if planner is not None:
        entry.update(schema=native.PAIR_PLANNED_SCHEMA, planner=planner)
    if not apply:
        return digest
    data = native.encode(entry)
    scratch = marker.with_name(".pair-" + uuid4().hex + ".tmp")
    with scratch.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        if checked() != profile or read() != prior:
            raise ValueError("installation changed before activation")
        if prior is None:
            os.link(scratch, marker)
        else:
            os.replace(scratch, marker)
        if read() != data or native.standing_pair(checked()) != entry:
            raise ValueError("activation could not be verified")
    except BaseException:
        if read() == data:
            marker.unlink()
        raise
    finally:
        scratch.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()

"""Manage the optional named-lamp second opinion for an existing office installation.

The operator supplies a trusted local room observation. This module can only
install or remove an additional veto. It does not edit employee or field grants.
"""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


def configure(home, plugin, site, policy, observation, mode, *, apply=False, expected=None):
    """Use the installed plug-in's own validation, pinning and readback logic.

    First install in preview. To promote, pass the digest of the exact preview
    that was exercised. Roll back by removing that exact registration.
    """
    conf = Path(home) / ".mosswork"
    binding = conf / "office-lamp-binding.json"
    path = conf / plugin.DAILY_FILE
    if (mode not in ("preview", "review", "disable")
            or binding.resolve() != Path(os.environ.get(
                "MOSSWORK_LAMP_BINDING", str(Path.home() / ".mosswork/office-lamp-binding.json"))).resolve()
            or path.is_symlink() or binding.is_symlink()):
        raise ValueError("unexpected installation or mode")

    def inspect():
        if (json.loads(binding.read_bytes(), object_pairs_hook=plugin.unique) != policy
                or plugin.window(policy) is not None or path.is_symlink()):
            raise ValueError("changed installation or active trial")
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None

    original = inspect()
    previous = None if original is None else hashlib.sha256(original).hexdigest()
    if previous != expected:
        raise ValueError("unexpected prior review profile")
    if mode == "disable":
        if original is None:
            return None
        if apply:
            if inspect() != original:
                raise ValueError("profile changed before removal")
            path.unlink()
        return None

    if (not site._baseline_enabled(policy) or policy.get("room_lamp_control") is not True
            or policy.get("room_named_lamp_control") is not True or not policy.get("scene_booking")
            or policy.get("legacy_field_transport")):
        raise ValueError("existing named-power path required")
    plugin.current(observation)
    names = plugin.lamps(observation)
    targets = {}
    for row in observation["devices"]:
        if row["product_type"] != 3:
            continue
        name = row["display_name"]
        ref = site.absolute_binding(policy, observation, row)
        if not ref or ref[1]["name"] != name or ref[1]["power"] is not names[name][0]:
            raise ValueError("unregistered lamp")
        targets[name] = dict(identity=ref[0], powers=[True, False])
    if not plugin._valid_targets(targets) or len(targets) != 4:
        raise ValueError("expected four distinct registered identities")
    digest = hashlib.sha256(plugin.encode(policy)).hexdigest()
    if original is None:
        if mode != "preview":
            raise ValueError("require a local preview first")
    else:
        active = plugin.daily_profile(policy)
        if not active or active["targets"] != targets or active["mode"] != "preview" or mode != "review":
            raise ValueError("expected a matching preview")
    data = dict(schema=plugin.DAILY_SCHEMA, binding=digest, targets=targets, nonce=uuid4().hex, mode=mode)
    if not apply:
        return previous
    scratch = path.with_name(f".review-{uuid4().hex}.tmp")
    with scratch.open("xb") as stream:
        stream.write(plugin.encode(data))
    try:
        plugin.current(observation)
        if inspect() != original or not site._baseline_enabled(policy):
            raise ValueError("registration changed before activation")
        if original is None:
            os.link(scratch, path)
        else:
            os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)
    if plugin.daily_profile(policy) != data or inspect() != plugin.encode(data):
        raise ValueError("review profile verification failed")
    return hashlib.sha256(plugin.encode(data)).hexdigest()

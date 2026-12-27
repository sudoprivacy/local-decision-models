"""Scope one operator-reviewed opposite-power trial to an existing employee installation."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4


@contextmanager
def reviewed_pair(home, native, policy, observation, text, powers, *, mode="preview", ttl=120):
    """Arm only during a supervised turn. Pass the expected goals, never a proposed model vote."""
    binding = Path(home) / ".mosswork/office-lamp-binding.json"
    path = binding.with_name(native.PAIR_FILE)
    if (mode not in ("preview", "supervised") or type(ttl) is not int or not 1 <= ttl <= 600
            or type(text) is not str or not 1 <= len(text.strip()) <= 300
            or not all(name in text for name in powers)
            or binding.resolve() != Path(os.environ.get("MOSSWORK_LAMP_BINDING",
                                                        Path.home() / ".mosswork/office-lamp-binding.json")).resolve()
            or path.is_symlink() or binding.is_symlink()
            or json.loads(binding.read_bytes(), object_pairs_hook=native.unique) != policy):
        raise ValueError("check the installation and reviewed pair")
    profile = native.active_profile(policy, daily=True)
    native.current(observation)
    before = {n: state[0] for n, state in native.lamps(observation).items()}
    digest = native.pair_digest(profile, text, powers, before)
    record = dict(schema=native.PAIR_SCHEMA, digest=digest, nonce=uuid4().hex,
                  until=int(time.time()) + ttl, mode=mode)
    raw = native.encode(record)
    with path.open("xb") as stream:
        stream.write(raw)
    try:
        if (native.active_profile(policy, daily=True) != profile
                or native.pair_trial(profile, text, powers, before) != record):
            raise ValueError("pair trial changed")
        yield hashlib.sha256(raw).hexdigest()
    finally:
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError("pair approval was replaced")
        path.unlink()

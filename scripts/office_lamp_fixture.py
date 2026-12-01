"""Exercise the site bridge against its own loopback Yeelight simulator."""

import time
import uuid

from ldm.yeelight import exchange


class LampFixture:
    def __init__(self, gateway):
        self.gateway = gateway
        self.prepared = None
        self.phase = None

    def read(self):
        (node,) = self.gateway.reader().query("gateway_get.node", 101)
        if node["o"] is not True:
            raise ValueError("simulated lamp offline")
        return node["params"]

    def __call__(self, config, *args):
        state = self.read()
        if args == ("prepare", "on"):
            self.prepared = (uuid.uuid4().hex, time.time() + 300, state)
            self.phase = "no_change" if state["p"] else "prepared"
        if self.prepared is None:
            raise ValueError("missing simulated trial")
        trial, expiry, baseline = self.prepared
        wrote = False
        if args != ("prepare", "on"):
            if args == ("apply", "--confirm", trial) and self.phase == "prepared":
                before, after, phase = baseline, True, "applied"
            elif args == ("restore", "--confirm", trial) and self.phase == "applied":
                before, after, phase = {**baseline, "p": True}, False, "restored"
            else:
                raise ValueError("invalid simulated transition")
            if before != state or time.time() >= expiry:
                raise ValueError("invalid simulated trial")
            ack = exchange(
                *self.gateway.address,
                {"id": 2, "method": "gateway_set.prop", "nodes": [{"id": 101, "nt": 2, "set": {"p": after}}]},
            )
            if ack.get("result") != "ok" or self.read() != {**baseline, "p": after}:
                raise ValueError("simulated gateway readback mismatch")
            wrote = True
            self.phase = phase
        return {
            "status": self.phase,
            "trial_id": trial,
            "requested_power": "on",
            "restore_power": "on" if baseline["p"] else "off",
            "confirmation_expires_at_unix": expiry,
            "write_attempts_upper_bound": 2 if self.phase == "restored" else int(wrote),
            "last_write_acknowledged": True if wrote else None,
        }

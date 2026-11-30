"""Exercise the site bridge against its own loopback Yeelight simulator."""

import time
import uuid

from ldm.yeelight import exchange


class LampFixture:
    def __init__(self, gateway):
        self.gateway = gateway
        self.prepared = None

    def read(self):
        (node,) = self.gateway.reader().query("gateway_get.node", 101)
        if node["o"] is not True:
            raise ValueError("simulated lamp offline")
        return node["params"]

    def __call__(self, config, *args):
        state = self.read()
        if args == ("prepare", "on"):
            self.prepared = (uuid.uuid4().hex, time.time() + 300, state)
        if self.prepared is None:
            raise ValueError("missing simulated trial")
        trial, expiry, baseline = self.prepared
        wrote = False
        if args != ("prepare", "on"):
            if (
                args != ("apply", "--confirm", trial)
                or baseline != state
                or state["p"] is not False
                or time.time() >= expiry
            ):
                raise ValueError("invalid simulated trial")
            ack = exchange(
                *self.gateway.address,
                {"id": 2, "method": "gateway_set.prop", "nodes": [{"id": 101, "nt": 2, "set": {"p": True}}]},
            )
            if ack.get("result") != "ok" or self.read() != {**baseline, "p": True}:
                raise ValueError("simulated gateway readback mismatch")
            wrote = True
            self.prepared = None
        return {
            "status": "applied" if wrote else ("no_change" if state["p"] else "prepared"),
            "trial_id": trial,
            "requested_power": "on",
            "restore_power": "on" if baseline["p"] else "off",
            "confirmation_expires_at_unix": expiry,
            "write_attempts_upper_bound": int(wrote),
            "last_write_acknowledged": True if wrote else None,
        }

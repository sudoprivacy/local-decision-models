"""Bounded UDP discovery on connected LANs; no cloud login or device changes."""

import ipaddress
import re
import socket
from dataclasses import dataclass

from .contracts import DomainError
from .lan_interfaces import MAX_INTERFACES, PRIVATE_NETWORKS, LanInterface, lan_interfaces
from .lan_probe import DISCOVERY_PORT, MAX_DATAGRAMS, MAX_GATEWAYS, PROBES, probe_interfaces

__all__ = [
    "DISCOVERY_PORT", "MAX_DATAGRAMS", "MAX_GATEWAYS", "MAX_INTERFACES", "PRIVATE_NETWORKS", "PROBES",
    "Discovery", "Gateway", "LanInterface", "discover_gateways", "lan_interfaces", "parse_discovery", "socket",
]


@dataclass(frozen=True)
class Gateway:
    host: str
    mac: str
    did: str
    pid: str

    @property
    def identity(self) -> str:
        # Discovery identities are hints, never authentication or control grants.
        return self.mac + "/" + self.did


@dataclass
class Discovery:
    gateways: list[Gateway]
    interfaces_checked: int
    interface_failures: int = 0


def parse_discovery(payload: bytes, source: str, interface: LanInterface) -> Gateway | None:
    if len(payload) > 4096:
        return None
    try:
        sender = ipaddress.IPv4Address(source)
        if sender not in interface.network or sender in (
            interface.network.network_address,
            interface.network.broadcast_address,
            ipaddress.IPv4Address(interface.address),
        ):
            return None
        fields = {}
        for line in payload.decode("utf-8").splitlines():
            if not line.strip():
                continue
            key, value = line.split(":", 1)
            key = key.strip().lower()
            if key in fields:
                return None
            fields[key] = value.strip()
        # Use the actual datagram sender, never a different advertised target.
        if ipaddress.IPv4Address(fields["ip"]) != sender:
            return None
        mac = fields["mac"].replace("-", ":").upper()
        if not re.fullmatch(r"(?:[0-9A-F]{2}:){5}[0-9A-F]{2}", mac):
            return None
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", fields["did"]):
            return None
        if not re.fullmatch(r"[0-9]{1,10}", fields["pid"]) or int(fields["pid"]) == 0:
            return None
        return Gateway(str(sender), mac, fields["did"], fields["pid"])
    except (KeyError, ValueError, UnicodeError):
        return None


def discover_gateways(interface: str | None = None, timeout: float = 3.0) -> Discovery:
    if not 0 < timeout <= 5:
        raise DomainError("gateway_invalid_discovery_budget")
    interfaces = lan_interfaces(interface)
    gateways = set()

    def receive(payload, source, lan):
        candidate = parse_discovery(payload, source, lan)
        if candidate is not None:
            gateways.add(candidate)
            if len(gateways) > MAX_GATEWAYS:
                raise DomainError("gateway_discovery_budget_exceeded")

    failures = probe_interfaces(interfaces, timeout, receive)
    return Discovery(sorted(gateways, key=lambda item: (item.identity, item.host)), len(interfaces), failures)

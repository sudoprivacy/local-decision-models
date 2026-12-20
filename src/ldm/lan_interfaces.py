"""Enumerate active IPv4 LAN interfaces for discovery and identity checks."""

import ipaddress
import socket
import sys
from dataclasses import dataclass

import psutil

PRIVATE_NETWORKS = tuple(
    ipaddress.IPv4Network(value) for value in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
MAX_INTERFACES = 16


@dataclass(frozen=True)
class LanInterface:
    address: str
    network: ipaddress.IPv4Network


def portable_ipv4():
    stats = psutil.net_if_stats()
    addresses = []
    for name, rows in psutil.net_if_addrs().items():
        if name in stats and stats[name].isup:
            addresses.extend((row.address, row.netmask) for row in rows
                             if row.family == socket.AF_INET and row.netmask and not row.ptp)
    return addresses


if sys.platform == "win32":
    from .windows_ipv4 import active_ipv4
else:
    active_ipv4 = portable_ipv4


def lan_interfaces(address: str | None = None) -> list[LanInterface]:
    try:
        rows = active_ipv4()
    except OSError:
        from .contracts import DomainError

        raise DomainError("gateway_interface_inspection_failed") from None
    found = {}
    for ip, mask in rows:
        try:
            interface = ipaddress.IPv4Interface((ip, mask))
        except ValueError:
            continue
        if interface.network.prefixlen > 30 or not any(
            interface.network.subnet_of(private) for private in PRIVATE_NETWORKS
        ):
            continue
        if interface.ip in (interface.network.network_address, interface.network.broadcast_address):
            continue
        if address is None or str(interface.ip) == address:
            found[str(interface.ip)] = LanInterface(str(interface.ip), interface.network)
    if not found:
        from .contracts import DomainError

        raise DomainError("gateway_no_active_lan_interface")
    if len(found) > MAX_INTERFACES:
        from .contracts import DomainError

        raise DomainError("gateway_too_many_interfaces_select_one")
    return [found[key] for key in sorted(found)]

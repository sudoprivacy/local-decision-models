"""Bounded, read-only Yeelight Pro LAN protocol client.

Inventory stays local. The research HTTP API does not accept gateway addresses.
The protocol subset follows the owner-supplied Yeelight Pro LAN PDF v2.22.
"""

import ipaddress

from .contracts import DomainError
from .yeelight_room import MAX_RESPONSE_BYTES, inventory_rows, read_room_after_write, request_replies

READS = {
    "gateway_get.topology": "nodes",
    "gateway_get.node": "nodes",
    "gateway_get.room": "rooms",
    "gateway_get.group": "groups",
    "gateway_get.scene": "scenes",
}


def exchange(host: str, port: int, request: dict, timeout: float = 3.0) -> dict:
    """Internal framing shared with the loopback-only mock; no automatic retries."""
    return request_replies(host, port, (request,), timeout, MAX_RESPONSE_BYTES)[0]


class YeelightReader:
    """The live adapter permits inventory reads only, including on loopback."""

    def __init__(self, host: str, port: int = 65443, timeout: float = 3.0):
        try:
            address = ipaddress.IPv4Address(host)
        except ipaddress.AddressValueError:
            raise DomainError("gateway_private_ipv4_required") from None
        if not (address.is_private or address.is_loopback) or address.is_unspecified or address.is_multicast:
            raise DomainError("gateway_private_ipv4_required")
        if not 1 <= port <= 65535 or not 0 < timeout <= 10:
            raise DomainError("gateway_invalid_connection_budget")
        self.host, self.port, self.timeout = str(address), port, timeout

    def read_room_after_write(self) -> tuple[list[dict], list[dict]]:
        return read_room_after_write(self)

    def query(self, method: str, node_id: int = 0) -> list[dict]:
        if method not in READS:
            raise DomainError("gateway_read_only")
        if type(node_id) is not int or node_id < 0:
            raise DomainError("gateway_invalid_node_id")
        request = {"id": 1, "method": method}
        if method != "gateway_get.topology":
            request["params"] = {"id": node_id}
        response = exchange(self.host, self.port, request, self.timeout)
        rows = inventory_rows(response, READS[method])
        if method == "gateway_get.topology" and response.get("method") != "gateway_post.topology":
            raise DomainError("gateway_invalid_topology")
        return rows

    def inventory(self) -> dict[str, list[dict]]:
        return {
            collection: self.query("gateway_get." + resource)
            for resource, collection in (
                ("node", "nodes"),
                ("room", "rooms"),
                ("group", "groups"),
                ("scene", "scenes"),
            )
        }

    def summary(self) -> dict:
        return {
            "mode": "read_only_gateway_inventory",
            "counts": {name: len(rows) for name, rows in self.inventory().items()},
            "physical_commands_sent": 0,
            "device_control_acceptance": False,
        }

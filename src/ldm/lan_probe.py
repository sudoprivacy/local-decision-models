"""The transport phase of a single bounded Yeelight discovery window."""

import selectors
import socket
import time

DISCOVERY_PORT = 1982
PROBES = (b"YEELIGHT_GATEWAY_CONTROL_DISCOVER", b"YEELIGHT_DEVICE_CONTROL_DISCOVER")
MAX_GATEWAYS = 16
MAX_DATAGRAMS = 256


def _failure(code):
    # The first observation can overlap loading the policy validation models.
    from .contracts import DomainError

    return DomainError(code)


def probe_interfaces(interfaces, timeout, receive):
    """Invoke receive for every datagram within the original shared time and size limits."""
    if not 0 < timeout <= 5:
        raise _failure("gateway_invalid_discovery_budget")
    failures, datagrams = 0, 0
    connections = []
    try:
        with selectors.DefaultSelector() as selector:
            for lan in interfaces:
                connection = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                connections.append(connection)
                try:
                    connection.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    connection.bind((lan.address, 0))
                    connection.setblocking(False)
                    for probe in PROBES:
                        connection.sendto(probe, (str(lan.network.broadcast_address), DISCOVERY_PORT))
                    selector.register(connection, selectors.EVENT_READ, lan)
                except OSError:
                    failures += 1
                    connection.close()
            if not selector.get_map():
                raise _failure("gateway_discovery_unavailable")
            started = time.monotonic()
            deadline = started + timeout
            interval, retries_left = timeout / 3, 2
            next_probe = started + interval
            while (remaining := deadline - time.monotonic()) > 0:
                if retries_left and time.monotonic() >= next_probe:
                    # UDP discovery may lose replies. Retry reads only, within
                    # the original total deadline; never retry device writes.
                    for key in list(selector.get_map().values()):
                        try:
                            for probe in PROBES:
                                key.fileobj.sendto(
                                    probe, (str(key.data.network.broadcast_address), DISCOVERY_PORT)
                                )
                        except OSError:
                            failures += 1
                            selector.unregister(key.fileobj)
                    retries_left -= 1
                    next_probe += interval
                wait = min(remaining, max(0, next_probe - time.monotonic())) if retries_left else remaining
                for key, _events in selector.select(wait):
                    try:
                        payload, source = key.fileobj.recvfrom(4097)
                    except BlockingIOError:
                        continue
                    except OSError:
                        failures += 1
                        selector.unregister(key.fileobj)
                        continue
                    datagrams += 1
                    if datagrams > MAX_DATAGRAMS:
                        raise _failure("gateway_discovery_budget_exceeded")
                    receive(payload, source[0], key.data)
                if not selector.get_map():
                    break
    except OSError:
        raise _failure("gateway_discovery_unavailable") from None
    finally:
        for connection in connections:
            connection.close()
    return failures


def first_window():
    """Collect bounded, untrusted replies while the named worker loads its archive."""
    from .lan_interfaces import lan_interfaces

    interfaces = tuple(lan_interfaces())
    packets = []
    failures = probe_interfaces(interfaces, 3.0, lambda *packet: packets.append(packet))
    completed = time.monotonic()
    if failures or interfaces != tuple(lan_interfaces()):
        raise ValueError("Incomplete first discovery or network change")
    return completed, interfaces, packets

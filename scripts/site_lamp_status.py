"""Read one previously identified office lamp on demand through a loopback endpoint."""

import argparse
import hashlib
import hmac
import ipaddress
import json
import re
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ldm.contracts import DomainError
from ldm.home_profile import build_home_profile
from ldm.lan_interfaces import lan_interfaces
from ldm.site_approval import approval_active
from ldm.yeelight import YeelightReader
from ldm.yeelight_discovery import DISCOVERY_PORT, PROBES, discover_gateways, parse_discovery
from ldm.yeelight_room import GatewayReadInterrupted


def select_registered(gateways, identity):
    registered = [gateway for gateway in gateways if gateway.identity == identity]
    if len(registered) != 1 or sum(g.host == registered[0].host for g in gateways) != 1:
        raise ValueError("registered gateway unavailable or ambiguous")
    return registered[0]


def registered_gateway_reader(config):
    discovery = discover_gateways(interface=config.get("interface"))
    if discovery.interface_failures:
        raise ValueError("incomplete office discovery")
    return YeelightReader(select_registered(discovery.gateways, config["gateway_identity"]).host)


def verify_gateway_address(gateway, interface, *, retry_if=None, repeat_directed=False, first_only=False):
    """Confirm the discovery identity at its current address. Never send a device command."""
    matches = [lan for lan in lan_interfaces(interface) if ipaddress.IPv4Address(gateway.host) in lan.network]
    if len(matches) != 1:
        return False
    lan = matches[0]
    if first_only:
        return _address_rounds(gateway, lan, (0.15,))
    if _address_rounds(gateway, lan, (0.15, 0.225, 0.3)):
        return True
    # Only the status process may opt in. Retry a timeout once, never a
    # conflicting identity, a network error, or any device operation.
    if retry_if is None or not retry_if():
        return False
    current = [item for item in lan_interfaces(interface) if ipaddress.IPv4Address(gateway.host) in item.network]
    if current != matches:
        raise ValueError("network interfaces changed before address retry")
    if not repeat_directed:
        return _address_rounds(gateway, lan, (0.12,))

    def remain_on_lan():
        if not retry_if():
            return False
        return [item for item in lan_interfaces(interface)
                if ipaddress.IPv4Address(gateway.host) in item.network] == matches and retry_if()

    # A second directed pair shares the fresh socket and the original 120 ms.
    # Keep listening on it so a delayed reply to the first pair still counts.
    return _address_rounds(gateway, lan, (0.06, 0.12), repeat_if=remain_on_lan)


def _address_rounds(gateway, lan, offsets, *, repeat_if=None):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((lan.address, 0))
        started = time.monotonic()
        # Some gateways miss directed discovery while still answering the protocol's
        # LAN broadcast. Send it after the first miss so a slower broadcast reply
        # has 150 ms to arrive, and retain all three directed rounds.
        for attempt, offset in enumerate(offsets, start=1):
            deadline = started + offset
            if time.monotonic() >= deadline:
                continue
            if attempt == 2 and repeat_if is not None:
                if not repeat_if():
                    raise ValueError("Gateway or registration changed before repeated status probe")
                if time.monotonic() >= deadline:
                    break
            for probe in PROBES:
                sock.sendto(probe, (gateway.host, DISCOVERY_PORT))
            if attempt == 2 and repeat_if is None:
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    for probe in PROBES:
                        sock.sendto(probe, (str(lan.network.broadcast_address), DISCOVERY_PORT))
                except OSError:
                    # Directed replies can still arrive when broadcast is unavailable.
                    pass
            while (remaining := deadline - time.monotonic()) > 0:
                sock.settimeout(remaining)
                try:
                    payload, source = sock.recvfrom(4097)
                except TimeoutError:
                    break
                candidate = parse_discovery(payload, source[0], lan)
                if candidate is None:
                    continue
                if source[0] == gateway.host:
                    if candidate != gateway:
                        raise ValueError("gateway identity changed at its registered address")
                    return True
                if candidate.identity == gateway.identity:
                    raise ValueError("registered gateway identity replied from another address")
    return False


class RegisteredGatewayMonitor:
    """Keep running full discovery windows for one enrolled read service; never store device state."""

    def __init__(self, config, *, track_interfaces=False, first_window=None, retry_status_probe=False,
                 repeat_status_probe=False, room_read_mode="parallel"):
        if room_read_mode not in ("parallel", "ordered-recovery", "ordered"):
            raise ValueError("Unsupported room read mode")
        self.room_read_mode = room_read_mode
        self.recovery_marker = None
        if repeat_status_probe and not retry_status_probe:
            raise ValueError("Repeated status probe requires directed retries")
        self.repeat_status_probe = repeat_status_probe
        self.first_window = first_window
        self.config = config
        self.track_interfaces = track_interfaces
        self.retry_status_probe = retry_status_probe
        self.stopping = threading.Event()
        self.first_scan = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.worker = threading.Thread(target=self.scan, name="office-gateway-discovery", daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stopping.set()
        self.worker.join()

    def monitored_interfaces(self):
        return tuple(lan_interfaces(self.config.get("interface")))

    def prepare_power_reader(self):
        """Start only the identity check. No lamp state or write is requested."""
        if not self.track_interfaces:
            raise ValueError("Power probes require interface tracking")
        with self.lock:
            sample = self.latest
        started = time.monotonic()
        return started, sample, self.reader()

    def consume_power_reader(self, prepared):
        """Check freshness for one reader. Each observation requires its own probe."""
        started, sample, reader = prepared
        interfaces = self.monitored_interfaces() if self.track_interfaces else None
        with self.lock:
            latest = self.latest
            if (latest is None or time.monotonic() - latest[0] > 4 or not approval_active(self.config)
                    or not self.track_interfaces or interfaces != latest[2]
                    or (sample is not None and latest[1:] != sample[1:])):
                raise ValueError("Gateway or enrollment changed after the power probe")
            if (sample is latest and reader.host == latest[1].host
                    and 0 <= time.monotonic() - started <= 0.25):
                return reader
        # A new scan or a slow name lookup requires a fresh identity check.
        return self.reader()

    def _initial_sample(self, window):
        # This input is internal to the reviewed named worker. Its own protocol
        # parser, address selection, network checks and directed probe still apply.
        from ldm import lan_probe
        from ldm import yeelight_discovery as native

        completed, interfaces, packets = window
        if (not self.track_interfaces or self.config.get("interface") is not None
                or not 0 <= time.monotonic() - completed <= 4
                or interfaces != self.monitored_interfaces()
                or [(x.address, x.network) for x in native.lan_interfaces()]
                != [(x.address, x.network) for x in interfaces]
                or native.PROBES != lan_probe.PROBES or native.DISCOVERY_PORT != lan_probe.DISCOVERY_PORT
                or len(packets) > native.MAX_DATAGRAMS):
            raise ValueError("Initial discovery no longer matches the native reader")
        gateways = set()
        for payload, source, lan in packets:
            gateway = native.parse_discovery(payload, source, lan)
            if gateway is not None:
                gateways.add(gateway)
                if len(gateways) > native.MAX_GATEWAYS:
                    raise ValueError("Too many initial gateways")
        target = select_registered(gateways, self.config["gateway_identity"])
        if not approval_active(self.config) or interfaces != self.monitored_interfaces():
            raise ValueError("Registration or network changed")
        return completed, target, interfaces

    def _scan_sample(self):
        window, self.first_window = self.first_window, None
        if window is not None:
            return self._initial_sample(window)
        interfaces = self.monitored_interfaces() if self.track_interfaces else None
        report = discover_gateways(interface=self.config.get("interface"))
        if self.track_interfaces and (len(interfaces) != report.interfaces_checked
                                      or interfaces != self.monitored_interfaces()):
            raise ValueError("network interfaces changed during discovery")
        if report.interface_failures:
            raise ValueError("incomplete office discovery")
        target = select_registered(report.gateways, self.config["gateway_identity"])
        return time.monotonic(), target, interfaces

    def scan(self):
        while not self.stopping.is_set() and approval_active(self.config):
            try:
                sample = self._scan_sample()
            except (ValueError, OSError, DomainError):
                sample = None
            with self.lock:
                self.latest = sample
            self.first_scan.set()
            self.stopping.wait(0.2 if sample else 1)

    def reader(self, *, timings=None, prepare_only=False):
        if prepare_only:
            if not self.first_scan.is_set():
                return None
        else:
            self.first_scan.wait(4)
        with self.lock:
            sample = self.latest
        if sample is None or time.monotonic() - sample[0] > 4 or not approval_active(self.config):
            raise ValueError("no current unambiguous gateway discovery")
        gateway = sample[1]
        if self.track_interfaces and sample[2] != self.monitored_interfaces():
            raise ValueError("network interfaces changed since discovery")
        started = time.perf_counter()
        if prepare_only:
            # Timeout here means no hint. Leave retries, broadcast and full
            # rediscovery to the authenticated read, if it actually arrives.
            verified = verify_gateway_address(gateway, self.config.get("interface"), first_only=True)
            if not verified:
                return None
        elif self.retry_status_probe:
            def still_current():
                with self.lock:
                    latest = self.latest
                return (latest is not None and latest[1:] == sample[1:]
                        and 0 <= time.monotonic() - latest[0] <= 4 and approval_active(self.config))

            options = {"repeat_directed": True} if self.repeat_status_probe else {}
            verified = verify_gateway_address(gateway, self.config.get("interface"), retry_if=still_current, **options)
        else:
            verified = verify_gateway_address(gateway, self.config.get("interface"))
        if timings is not None:
            timings["probe"] = (time.perf_counter() - started) * 1000
        if not verified:
            # Gateways without directed discovery still use the supported full scan.
            if not approval_active(self.config):
                raise ValueError("office read registration expired")
            started = time.perf_counter()
            reader = registered_gateway_reader(self.config)
            if timings is not None:
                timings["discovery"] = (time.perf_counter() - started) * 1000
            return reader
        with self.lock:
            if (self.latest is None or self.latest[1] != gateway
                    or (self.track_interfaces and self.latest[2] != self.monitored_interfaces())
                    or time.monotonic() - self.latest[0] > 4 or not approval_active(self.config)):
                raise ValueError("gateway discovery changed during verification")
        return YeelightReader(gateway.host)

    def gateway_for(self, target):
        if (target["gateway_identity"] != self.config["gateway_identity"]
                or target.get("interface") != self.config.get("interface")):
            return registered_gateway_reader(target)
        return self.reader()

    def prepare_room_reader(self):
        """Verify only the gateway. No topology or device state crosses the claim boundary."""
        started = time.monotonic()
        with self.lock:
            sample = self.latest
        interfaces = self.monitored_interfaces()
        reader = self.reader(prepare_only=True)
        return started, sample, interfaces, reader

    def take_room_reader(self, prepared, timings):
        started, sample, interfaces, reader = prepared
        if self.monitored_interfaces() != interfaces or not approval_active(self.config):
            raise ValueError("Network or registration changed after room probe")
        with self.lock:
            latest = self.latest
            now = time.monotonic()
            if (latest is None or not 0 <= now - latest[0] <= 4
                    or (sample is not None and latest[1:] != sample[1:])):
                raise ValueError("Room gateway changed after probe")
            if (reader is not None and sample is latest and reader.host == latest[1].host
                    and 0 <= now - started <= 0.25):
                return reader
        # A slow consumer or a new scan needs a new directed check. Never use
        # this reservation to extend the normal registration or discovery TTL.
        return self.reader(timings=timings)

    def verified_group_room(self, identity, pool):
        """Only the read-only room pair can overlap the directed identity probe."""
        from ldm.yeelight_room import GroupFinalSession

        def current():
            if (not self.track_interfaces or identity != self.config["gateway_identity"]
                    or not approval_active(self.config)):
                raise ValueError("Group gateway not registered")
            interfaces = self.monitored_interfaces()
            with self.lock:
                latest = self.latest
                if (latest is None or not 0 <= time.monotonic() - latest[0] <= 4
                        or latest[1].identity != identity or latest[2] != interfaces):
                    raise ValueError("Group discovery changed")
                return latest[1:]

        self.first_scan.wait(4)
        target = current()
        candidate = YeelightReader(target[0].host)
        # No credentials or writes on this socket. Do not expose either row
        # collection, even to the field validator, until both paths agree.
        probe = pool.submit(self.reader)
        try:
            with closing(GroupFinalSession(candidate)) as link:
                rows = link.sample(candidate, initial=False)
                observed = time.monotonic()
        finally:
            # Never leave an in-flight probe for the next command to inherit.
            verified = probe.result()
        if current() != target or (verified.host, verified.port) != (candidate.host, candidate.port):
            raise ValueError("Group identity or observation changed")
        # The caller still validates the original sample on a slow probe. It
        # must also refresh it inside the transaction before committing.
        return verified, rows, observed

    def read_named_lamps(self, target):
        return named_lamps(target, reader=self.gateway_for(target))

    def connect_node(self, target):
        # Recheck the current network, gateway identity and live room membership at
        # each existing transaction boundary. Only the full discovery scan is shared.
        return registered_reader(target, reader=self.gateway_for(target))


def registered_reader(config, reader=None):
    node_id = config["node_id"]
    if reader is None:
        reader = registered_gateway_reader(config)
    topology = reader.query("gateway_get.topology")
    entries = [row for row in topology if row.get("nt") == 2 and row.get("id") == node_id]
    if len(entries) != 1 or entries[0].get("roomid") != config["room_id"]:
        raise ValueError("bound lamp changed room or topology is ambiguous")
    return reader


def observe(config, *, reader=None):
    reader = registered_reader(config, reader)
    node_id = config["node_id"]
    nodes = reader.query("gateway_get.node", node_id)
    if len(nodes) != 1 or nodes[0].get("id") != node_id:
        raise ValueError("bound lamp unavailable or ambiguous")
    node = nodes[0]
    if node.get("nt", 2) != 2 or node.get("pt") != config["product_type"] or type(node.get("o")) is not bool:
        raise ValueError("unverified lamp")
    online = node["o"]
    params = node.get("params")
    power = params.get("p") if online and isinstance(params, dict) else None
    return {
        "online": online,
        "power": power if type(power) is bool else None,
        "observed_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
    }


def room_collections(reader):
    # Each query opens its own socket to the same verified gateway. Both
    # collections must succeed before a device or its binding can be returned.
    with ThreadPoolExecutor(max_workers=1) as pool:
        topology = pool.submit(reader.query, "gateway_get.topology")
        try:
            nodes = reader.query("gateway_get.node")
        except GatewayReadInterrupted:
            # A simultaneous refusal or malformed topology must win over a
            # disconnected node socket. Never retry a denied observation.
            topology.result()
            raise
        return topology.result(), nodes


def _ordered_recovery(config, monitor):
    """Check an optional site setting only on interruption, never on a healthy read."""
    if getattr(monitor, "room_read_mode", "parallel") in ("ordered", "ordered-recovery"):
        return True
    path = getattr(monitor, "recovery_marker", None)
    if not isinstance(path, Path):
        return False
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    expected = b"ordered-recovery-v1 " + hashlib.sha256(encoded).hexdigest().encode()
    try:
        if path.is_symlink():
            return False
        with path.open("rb") as stream:
            return stream.read(len(expected) + 1) == expected
    except OSError:
        return False


def model_room_observation(config, monitor, *, include_backlight, reader=None):
    """Discard an interrupted room read. Renew identity and read both halves once more."""
    def observe(source, *, ordered=False):
        if ordered:
            from ldm.yeelight_room import GroupReadbackSession

            # Never retain the stream or one half of a pair between attempts.
            # poll requires two fresh, matching replies and has no split fallback.
            with closing(GroupReadbackSession(source)) as session:
                pair = session.poll(source, 0, source.timeout)
            if time.monotonic() >= deadline:
                raise GatewayReadInterrupted("gateway_timeout")
            return _room_devices(config, *pair, for_model=True, include_backlight=include_backlight)
        return observe_devices(config, for_model=True, include_backlight=include_backlight, reader=source)

    if monitor is None:
        return observe(reader)

    # Only the initial authenticated read can use this path. It has no access to
    # command submission or to the ledger, and never retries a rejected response.
    deadline = time.monotonic() + reader.timeout
    mode = getattr(monitor, "room_read_mode", "parallel")
    first = YeelightReader(reader.host, reader.port, timeout=min(0.35, reader.timeout))
    try:
        result = observe(first, ordered=mode == "ordered")
    except GatewayReadInterrupted:
        if time.monotonic() >= deadline or not approval_active(config):
            raise
        ordered = _ordered_recovery(config, monitor)
        fresh = monitor.reader()
        remaining = deadline - time.monotonic()
        if ((fresh.host, fresh.port) != (reader.host, reader.port)
                or remaining <= 0 or not approval_active(config)):
            raise
        retry = YeelightReader(fresh.host, fresh.port, timeout=min(fresh.timeout, remaining))
        result = observe(retry, ordered=ordered)
    if not approval_active(config):
        raise ValueError("Registration changed during room observation")
    return result


def observe_devices(config, *, for_model=False, include_backlight=False, reader=None):
    if reader is None:
        reader = registered_gateway_reader(config)
    topology, nodes = room_collections(reader)
    return _room_devices(config, topology, nodes, for_model=for_model, include_backlight=include_backlight)


def _room_devices(config, topology, nodes, *, for_model, include_backlight):
    allowed = config["read_nodes"]
    when = datetime.now(UTC).isoformat(timespec="milliseconds")
    # All references are discarded before returning the observation.
    normalized = build_home_profile({"nodes": nodes}, "0" * 32, when)["collections"]["nodes"]
    by_id = {node["id"]: row for node, row in zip(nodes, normalized, strict=True)}
    if len(by_id) != len(nodes):
        raise ValueError("Duplicate node identifier")
    devices = []
    lamp_bindings = {}
    for binding in allowed:
        identifier = binding["node_id"]
        entries = [r for r in topology if r.get("nt") == 2 and r.get("id") == identifier]
        if len(entries) != 1 or entries[0].get("roomid") != binding["room_id"] or identifier not in by_id:
            raise ValueError("Registered device has moved or is missing")
        row = by_id[identifier]
        if row["product_type"] != binding["product_type"]:
            raise ValueError("Registered device changed type")
        device = {
            "label": binding["label"],
            "online": row["online"],
            "state": row["state"] if row["online"] is True else {},
        }
        if for_model:
            if not include_backlight:
                # Keep the deployed room scorer's input stable during rolling updates.
                device["state"].pop("backlight_on", None)
            device["product_type"] = row["product_type"]
            if row["product_type"] == 3 and identifier == config["node_id"]:
                device["demo_lamp"] = True
            name = entries[0].get("n")
            if (isinstance(name, str) and 1 <= len(name) <= 50 and name.isprintable() and name.strip() == name
                    and sum(n.get("n") == name for n in nodes) == 1
                    and sum(t.get("n") == name and t.get("nt") == 2 for t in topology) == 1
                    and any(n["id"] == identifier and n.get("n") == name for n in nodes)):
                device["display_name"] = name
                if row["product_type"] == 3:
                    handle = config.get("additional_lamps", {}).get(str(identifier))
                    lamp_bindings[name] = {
                        "bound": identifier == config["node_id"] or handle is not None,
                        **({"target_handle": handle} if handle is not None else {}),
                    }
        devices.append(device)
    result = {"devices": devices, "observed_at": when}
    if for_model:
        result["lamp_bindings"] = lamp_bindings
        if config.get("additional_lamps"):
            result["absolute_lamp_power"] = True
            result["group_lamp_power"] = True
            result["group_lamp_member_goals"] = True
    return result


def named_lamps(config, *, reader=None):
    """Resolve user-visible names against both live collections and enrolled room/node bindings."""
    if reader is None:
        reader = registered_gateway_reader(config)
    return named_lamp_rows(config, *room_collections(reader))


def named_lamp_rows(config, topology, nodes):
    """Validate names on both complete collections from one live room read."""
    topology = [r for r in topology if r.get("nt") == 2]
    lamps = []
    for target in config["read_nodes"]:
        if target["product_type"] != 3:
            continue
        ident = target["node_id"]
        matches = [r for r in nodes if r.get("id") == ident]
        entries = [r for r in topology if r.get("id") == ident]
        if len(matches) != 1 or len(entries) != 1:
            raise ValueError("Registered lamp is missing or ambiguous")
        node, entry = matches[0], entries[0]
        if node.get("pt") != 3 or node.get("nt", 2) != 2 or entry.get("roomid") != target["room_id"]:
            raise ValueError("Registered lamp has changed type or room")
        name = entry.get("n")
        if (
            not isinstance(name, str) or not 1 <= len(name) <= 50 or name.strip() != name
            or not name.isprintable() or node.get("n") != name
            or sum(r.get("n") == name for r in nodes) != 1
            or sum(r.get("n") == name for r in topology) != 1
        ):
            continue
        online = node.get("o")
        params = node.get("params")
        power = params.get("p") if online is True and isinstance(params, dict) else None
        handle = config.get("additional_lamps", {}).get(str(ident))
        lamps.append({
            "name": name, "bound": ident == config["node_id"] or handle is not None,
            **({"target_handle": handle} if handle is not None else {}),
            "online": online if type(online) is bool else None,
            "power": power if type(power) is bool else None,
        })
    return {"lamps": lamps, "observed_at": datetime.now(UTC).isoformat(timespec="milliseconds")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.connection.settimeout(5)
        # One authenticated preparation and one authenticated read, on this
        # connection only. No shared map, timers or worker left on disconnect.
        prepared = getattr(self, "_room_reader", None)
        self._room_reader = None
        self.close_connection = True
        preparing = self.path == "/prepare-room-identity"
        if self.path not in ("/lamp-status", "/site-observations", "/named-lamps",
                             "/room-observation", "/room-property-observation", "/prepare-room-identity"):
            return self.send_error(404)
        if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), self.server.auth):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (not 0 < size <= 2048 or self.headers.get_content_type() != "application/json"
                    or len(self.headers.get_all("Content-Length", [])) != 1 or "Transfer-Encoding" in self.headers):
                return self.send_error(400)
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict) or set(request) != {"actor", "thread", "request_id"}:
                return self.send_error(400)
            config = self.server.config
            if request["actor"] != config["actor"] or request["thread"] != config["thread"]:
                return self.send_error(403)
            if not approval_active(config):
                return self.send_error(403)
            if self.path != "/lamp-status" and not config.get("read_nodes"):
                return self.send_error(403)
            nonce = request["request_id"]
            if not isinstance(nonce, str) or not re.fullmatch("[0-9a-f]{32}", nonce):
                return self.send_error(400)
        except (ValueError, OSError):
            return self.send_error(400)
        try:
            monitor = getattr(self.server, "gateway_monitor", None)
            timings = {}
            source = {}
            if prepared is not None:
                prior, context, owner, reservation = prepared
                if (self.path != "/room-property-observation" or request != prior or monitor is not owner
                        or json.dumps(config, sort_keys=True) != context):
                    return self.send_error(403)
            if preparing:
                if monitor is None or self.request_version != "HTTP/1.1":
                    return self.send_error(404)
                context = json.dumps(config, sort_keys=True)
                reservation = monitor.prepare_room_reader()
                if not approval_active(config):
                    return self.send_error(403)
                self._room_reader = request, context, monitor, reservation
                self.send_response(204)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Room-Request", nonce)
                self.end_headers()
                return
            if monitor is not None:
                started = time.perf_counter()
                source["reader"] = (monitor.take_room_reader(reservation, timings) if prepared is not None
                                    else monitor.reader(timings=timings))
                timings["resolve"] = (time.perf_counter() - started) * 1000
            reader = {"/lamp-status": observe, "/site-observations": observe_devices, "/named-lamps": named_lamps}
            started = time.perf_counter()
            if self.path in ("/room-observation", "/room-property-observation"):
                observation = model_room_observation(
                    config, monitor, include_backlight=self.path == "/room-property-observation", **source
                )
            else:
                observation = reader[self.path](config, **source)
            timings["observe"] = (time.perf_counter() - started) * 1000
            body = json.dumps({"request_id": nonce, **observation}, allow_nan=False).encode()
        except (OSError, ValueError, DomainError):
            return self.send_error(503)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Server-Timing", ", ".join(f"{name};dur={ms:.2f}" for name, ms in timings.items()))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def status_monitor(config, args):
    """Enable the extra directed query only on the status process, never on an actuator."""
    monitor = RegisteredGatewayMonitor(config, retry_status_probe=args.retry_status_probe,
                                       room_read_mode=args.room_read_mode or "parallel",
                                       repeat_status_probe=args.retry_status_probe and args.repeat_status_probe)
    if args.room_read_mode is None:
        monitor.recovery_marker = args.config.with_name("room-read-recovery.txt")
    return monitor


def status_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18774)
    parser.add_argument("--stop-directory", type=Path)
    parser.add_argument("--retry-status-probe", action=argparse.BooleanOptionalAction, default=True,
                        help="On address timeout, try one fresh directed probe before full discovery.")
    parser.add_argument("--repeat-status-probe", action=argparse.BooleanOptionalAction, default=True,
                        help="Repeat a missed directed retry halfway through its existing time budget.")
    parser.add_argument("--room-read-mode", choices=("parallel", "ordered-recovery", "ordered"),
                        help="Use one socket for both queries on compatible gateways, on recovery only or on every room read.")
    return parser


if __name__ == "__main__":
    parser = status_parser()
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    if (
        not all(isinstance(config.get(k), str) and config[k] for k in ("actor", "thread", "gateway_identity"))
        or type(config.get("node_id")) is not int
        or config["node_id"] <= 0
        or type(config.get("room_id")) is not int
        or config["room_id"] < 0
        or type(config.get("product_type")) is not int
        or config["product_type"] <= 0
        or not approval_active(config)
    ):
        parser.error("incomplete read-only lamp binding")
    key = Path(config["status_key_file"]).read_bytes().strip()
    if len(key) < 32:
        parser.error("a dedicated status credential is required")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.config = config
        server.auth = b"Bearer " + key
        from site_server import serve

        with status_monitor(config, args) as server.gateway_monitor:
            serve(server, args.stop_directory)

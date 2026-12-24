"""Run the native field executor from the office's separately reviewed release."""

import hashlib
import importlib
import io
import json
import os
import socket
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path

# The office gateway can acknowledge a write before its mesh reports the new power.
READBACK_OFFSETS_SECONDS = (
    0.1, 0.25, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0,
    2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 5.0, 6.0,
)


# On one healthy, signed single-lamp stream, check halfway to each of
# these regular slots. No new connection and no read outside this write.
_LATE_CHECK_SLOTS = (2.75, 3.0, 3.25)
# Optional midpoints follow a successful full one-second check. As above,
# these are the regular deadlines. The hint starts 125 ms before each one.
_MIDPOINT_SLOTS = (1.25, 1.5, 1.75, 2.5)


def _sample_offsets(origin, started, finished):
    """Read and write spans share the same rounded clock boundaries."""
    end = round((finished - origin) * 1000)
    return end, end - round((started - origin) * 1000)


class _ExchangeClock:
    """Observe one native exchange on its own thread without touching socket functions.

    The pinned commissioning package uses a single create_connection,
    sendall and receive loop. Other implementations can omit the split.
    Keep timings only for an unambiguous sequence on that exact code path.
    """

    def __init__(self, exchange):
        self.wire = getattr(exchange, "__code__", None)
        self.connect = getattr(socket.create_connection, "__code__", None)
        self.points = []
        self.disabled = False

    def __call__(self, frame, event, arg):
        if self.disabled:
            return
        try:
            self._observe(frame, event, arg)
        except Exception:
            # A restricted frame or interpreter must not interrupt an exchange.
            self.disabled = True

    def _observe(self, frame, event, arg):
        if frame.f_code is self.connect:
            if frame.f_back is not None and frame.f_back.f_code is self.wire and event in ("call", "return"):
                self.points.append((event, time.monotonic()))
        elif frame.f_code is self.wire and event in ("c_call", "c_return"):
            if not isinstance(getattr(arg, "__self__", None), socket.SocketType):
                return
            if arg.__name__ == "sendall":
                self.points.append((event, time.monotonic()))
            elif arg.__name__ == "recv" and event == "c_return" and len(self.points) == 4:
                self.points.append(("first_receive", time.monotonic()))

    def measure(self, exchange, host, port, request, timeout):
        # Leave existing profiling/debugging tools alone. The exchange must
        # run exactly once even when the interpreter disallows measurement.
        if self.wire and self.connect and sys.getprofile() is None and sys.gettrace() is None:
            try:
                sys.setprofile(self)
            except (RuntimeError, PermissionError):
                pass
        try:
            return exchange(host, port, request, timeout)
        finally:
            if sys.getprofile() is self:
                sys.setprofile(None)

    def split(self, origin, started, finished):
        if self.disabled:
            return None
        if [key for key, _ in self.points] != ["call", "return", "c_call", "c_return", "first_receive"]:
            return None
        times = [started, *(at for _, at in self.points), finished]
        if times != sorted(times):
            return None
        # Adjacent boundaries share the same clock and rounding as exchange_ms.
        left, connected, framing, sent, first, rest = [
            _sample_offsets(origin, a, b)[1] for a, b in zip(times, times[1:])
        ]
        return dict(setup=left + framing, connect=connected, send=sent, first_receive=first, finish=rest)


class InitialLampRead:
    """Overlap the first absolute-power observation's two read-only requests."""

    def __init__(self, reader, node_id, pool):
        self.reader = reader
        self.node_id = node_id
        self.node = pool.submit(reader.query, "gateway_get.node", node_id)

    def query(self, method, node_id=None):
        if method == "gateway_get.topology" and node_id is None:
            return self.reader.query(method)
        if method == "gateway_get.node" and node_id == self.node_id:
            return self.node.result()
        raise ValueError("Unexpected read in the native lamp snapshot")


class LampNameMismatch(ValueError):
    """The live gateway did not confirm the signed lamp selection."""


def _lamp_selection(reader, policy, enrollment, evidence, args, active):
    """Validate the resident worker's exact registration, reader and command."""
    handle = args[1] if len(args) == 7 and args[0] == "--target" else None
    command = args[2:] if handle is not None else args
    target = enrollment["target"] if handle is None else enrollment["additional_lamps"][handle]
    advice = evidence["advice"]
    context = advice["receipt_context"]
    scope = hashlib.sha256(json.dumps(context, separators=(",", ":")).encode()).hexdigest()
    if (not active() or not reader.host or reader.host != evidence["host"]
            or policy.gateway_identity != target["gateway_identity"] or policy.node_id != target["node_id"]
            or policy.room_id != target["room_id"] or target["product_type"] != 3
            or (handle is None and not isinstance(context, str))
            or (handle is not None and not (isinstance(context, list) and len(context) == 2 and context[1] == handle))
            or command[0] != "set-power" or command[1] == command[2] or command[4] != scope
            or advice["power_before"] is not (command[1] == "on")
            or advice["model_action"] != "turn_" + command[2]):
        raise LampNameMismatch("Registration or decision differs from the lamp selection")
    return target, advice, context


class SignedLampBaseline:
    """An authenticated input to the reservation, never a replacement for the last live check."""

    def __init__(self, field, enrollment, evidence, args, active):
        self.field = field
        self.enrollment, self.evidence, self.args, self.active = enrollment, evidence, args, active
        self._checked = None
        self.claim_connection = None

    def initial(self, reader, policy):
        from compare_lamp_baseline import read_baseline

        _, advice, context = _lamp_selection(reader, policy, self.enrollment, self.evidence, self.args, self.active)
        return read_baseline(self.field, self.enrollment["web_score_key_file"], context, advice, self.evidence["baseline"])

    def final(self, reader, policy, native):
        from absolute_lamp import FinalObservationRejected
        from compare_lamp_baseline import final_read

        try:
            target, advice, context = _lamp_selection(reader, policy, self.enrollment, self.evidence, self.args, self.active)
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise FinalObservationRejected("Lamp identity changed") from error
        self._checked = None
        state, nodes = final_read(reader, policy, native, target=target, advice=advice,
                                  key_file=self.enrollment["web_score_key_file"], context=context,
                                  active=self.active, signed=self.evidence["baseline"], with_nodes=True,
                                  claim=self.claim_connection)
        self._checked = reader, (reader.host, reader.port), policy, state, nodes
        return state

    def consume_checked_nodes(self, reader, policy, before):
        checked, self._checked = self._checked, None
        if checked is None:
            return None
        original, endpoint, target, state, nodes = checked
        if (original is reader and endpoint == (reader.host, reader.port)
                and target == policy and state == before):
            return nodes
        return None


class NamedLampRead:
    """One in-lock room observation for name resolution and native baseline validation."""

    def __init__(self, reader, policy, *, enrollment, evidence, args, active):
        from lamp_score_receipt import verify_named
        from site_lamp_status import named_lamp_rows, room_collections

        target, advice, context = _lamp_selection(reader, policy, enrollment, evidence, args, active)
        self.topology, nodes = room_collections(reader)
        rows = named_lamp_rows({**target, "read_nodes": [target]}, self.topology, nodes)["lamps"]
        if len(rows) != 1 or rows[0]["online"] is not True or rows[0]["bound"] is not True or not active():
            raise LampNameMismatch("No unique online lamp under the active registration")
        # Verify again AFTER both network reads, using the original key and expiry.
        try:
            verify_named(enrollment["web_score_key_file"], advice, context, rows[0]["name"])
        except (ValueError, TypeError) as error:
            raise LampNameMismatch("Signed lamp differs from current observation") from error
        self.node_id = policy.node_id
        self.nodes = [row for row in nodes if row.get("id") == self.node_id]

    def query(self, method, node_id=None):
        # Expose only the native snapshot's two lookups. No cross-turn cache.
        if method == "gateway_get.topology" and node_id is None:
            return self.topology
        if method == "gateway_get.node" and node_id == self.node_id:
            return self.nodes
        raise ValueError("Unexpected named lamp query")


def checked_group_selection(enrollment, frame, active):
    """Bind the signed group and the selected policies to the same live pair of collections."""
    from site_lamp_status import named_lamp_rows
    from site_lamp_turn import signed_group_plan

    selection, check_names, _, _, args = signed_group_plan(enrollment, frame["checked_group"], active)
    if hashlib.sha256(json.dumps(args).encode()).hexdigest() != frame["group_digest"]:
        raise LampNameMismatch("Command differs from the signed group")

    def check_policies(policies):
        targets = selection["read_nodes"]
        if len(targets) != len(policies) or any(
            p.gateway_identity != t["gateway_identity"] or p.node_id != t["node_id"] or p.room_id != t["room_id"]
            for p, t in zip(policies, targets)
        ):
            raise LampNameMismatch("Group policies differ from enrollment")

    def check(sample, policies):
        check_policies(policies)
        try:
            check_names(named_lamp_rows(selection, sample.topology, sample.nodes)["lamps"])
        except (PermissionError, ValueError) as error:
            raise LampNameMismatch("Live group differs from signed selection") from error

    if "group_baseline" not in frame["checked_group"]:
        return args, check, None

    def baseline(field, policies):
        from lamp_score_receipt import request_digest, verify_group_baseline

        check_policies(policies)
        request = frame["checked_group"]
        context = request_digest(*(request[k] for k in ("actor", "thread", "message", "text")))
        advice = request["advice"]
        states = verify_group_baseline(enrollment["web_score_key_file"], context, advice, request["group_baseline"])
        return [field.LampState(p=m["before"], l=s["brightness"], ct=s["kelvin"])
                for m, s in zip(advice["members"], states, strict=True)]

    return args, check, baseline


def registration_scope(enrollment):
    # Never accept this identity from the model, employee message, or wire arguments.
    if (enrollment.get("grant_mode") != "repeatable"
            or not all(isinstance(enrollment.get(k), str) and enrollment[k]
                       for k in ("actor", "thread", "grant"))):
        return None
    return hashlib.sha256(json.dumps(enrollment, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ordered_check_enabled(registration, scope):
    """Local performance setting for one tested enrollment. Removing it takes effect next turn."""
    if scope is None:
        return False
    expected = ("ordered-v1 " + scope).encode("ascii")
    try:
        with registration.with_name("lamp-transport.txt").open("rb") as stream:
            return stream.read(len(expected) + 1) == expected
    except OSError:
        return False


def joint_enabled(registration, scope):
    if not ordered_check_enabled(registration, scope):
        return False
    expected = ("udp-joint-v1 " + scope).encode("ascii")
    try:
        with registration.with_name("lamp-identity.txt").open("rb") as stream:
            return stream.read(len(expected) + 1) == expected
    except OSError:
        return False


def baseline_enabled(registration, scope):
    if not joint_enabled(registration, scope):
        return False
    expected = ("baseline-v1 " + scope).encode("ascii")
    try:
        with registration.with_name("lamp-baseline.txt").open("rb") as stream:
            return stream.read(len(expected) + 1) == expected
    except OSError:
        return False


def _instant_primary(registration, scope, now):
    """Three-minute, enrollment-bound trial. Only the native primary lamp may use it."""
    if not scope:
        return False
    prefix = ("instant-primary-v1 " + scope + " ").encode("ascii")
    try:
        with registration.with_name("lamp-transition.txt").open("rb") as stream:
            raw = stream.read(len(prefix) + 11)
    except OSError:
        return False
    start = raw[len(prefix):]
    return (raw.startswith(prefix) and len(start) == 10 and start.isdigit()
            and 0 <= now - int(start) < 180)


def readback_midpoints_enabled(registration, scope):
    """Extra reads in this enrollment only. No changes to the command or its deadline."""
    if not scope:
        return False
    expected = ("midpoints-v2 " + scope).encode("ascii")
    try:
        with registration.with_name("lamp-readback.txt").open("rb") as stream:
            return stream.read(len(expected) + 1) == expected
    except OSError:
        return False


def group_overlap_enabled(registration, scope):
    """Local scheduling preference only. current_group checks all baseline requirements."""
    if not scope:
        return False
    expected = ("group-overlap-v1 " + scope).encode("ascii")
    try:
        with registration.with_name("lamp-group-overlap.txt").open("rb") as stream:
            return stream.read(len(expected) + 1) == expected
    except OSError:
        return False


def probe_during_names(registration, scope):
    if not ordered_check_enabled(registration, scope):
        return False
    expected = ("udp-names-v1 " + scope).encode("ascii")
    try:
        with registration.with_name("lamp-identity.txt").open("rb") as stream:
            return stream.read(len(expected) + 1) == expected
    except OSError:
        return False


def run(field, args, *, overlap_initial_read=False, group_enrolled=None, after_ack_reader=None, late_scope=None,
        on_power_ack=None, final_check=None, final_monitor=None, reserve_stream=None, final_seed=None,
        check_name=None, baseline=None, check_group=None, group_cadence=None, ordered_group=False,
        group_baseline=None, on_group_partial=None, joint_room=None, on_power_sample=None,
        transition_registration=None, readback_registration=None):
    if baseline is not None:
        if (check_name is None or final_monitor is None or final_check is None or group_enrolled is None
                or args[-5:-4] != ["set-power"] or args[-4] == args[-3]):
            raise ValueError("Incomplete baseline verification path")
        final_check, reserve_stream = baseline.final, None
    if args[:1] == ["set-group-power"]:
        from group_lamp_power import GroupReservationBlocked, set_group_power

        try:
            if len(args) != 3 or group_enrolled is None:
                raise ValueError("The registered field service is required")
            deadline = int(args[2])
            receipt = set_group_power(field, sys.stdin.readline().rstrip("\r\n"), json.loads(args[1]),
                                      READBACK_OFFSETS_SECONDS, lambda: time.time() <= deadline and group_enrolled(),
                                      late_scope=late_scope, on_power_ack=on_power_ack, check_group=check_group,
                                      cadence=group_cadence, ordered_group=ordered_group, baseline=group_baseline,
                                      on_partial=on_group_partial, joint_room=joint_room)
        except LampNameMismatch:
            print(json.dumps({"error_code": "lamp_name_mismatch"}))
            return 1
        except GroupReservationBlocked as blocked:
            print(json.dumps({"group": blocked.group, "blocked_member": blocked.member,
                              "status": "previous_power_unresolved", "executed": False}))
            return 0
        except (ValueError, field.DomainError, OSError, sqlite3.Error):
            print(json.dumps({"error_code": "lamp_group_unresolved"}))
            return 1
        print(json.dumps(receipt))
        return 0

    command = args[2:] if args[:1] == ["--target"] else args
    absolute = command[:1] == ["set-power"]
    if absolute and (len(command) != 5 or any(v not in ("on", "off") for v in command[1:3])
                     or not hasattr(field, "_selected_policy") or not hasattr(field, "_trial_store")):
        print(json.dumps({"error_code": "lamp_absolute_request_invalid"}))
        return 1
    if len(args) in (2, 4) and args[-2] == "historical-status" and (len(args) == 2 or args[0] == "--target"):
        directory = field._policy_directory()
        target = args[1] if len(args) == 4 else None
        policy = field._selected_policy(directory, sys.stdin.readline().strip(), target)
        path = directory / "state" / "trials.sqlite"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT t.* FROM trials t JOIN lamp_bindings b ON b.binding=t.binding "
                             "WHERE t.id=? AND b.physical=?", (args[-1], policy.physical_key())).fetchone()
        print(json.dumps(field._receipt_row(row)))
        return 0
    if command[:1] == ["prepare"] and hasattr(field, "_selected_policy") and hasattr(field, "_prepare"):
        from functools import partial

        from absolute_lamp import prepare_after_absolute_off

        original = field._prepare
        field._prepare = partial(prepare_after_absolute_off, original)
        try:
            return field.main(args)
        finally:
            field._prepare = original
    if not absolute and not (len(args) >= 3 and args[-3] in ("apply", "restore") and args[-2] == "--confirm"):
        return field.main(args)

    read_state, exchange = field._state, field.exchange
    samples = []
    start = time.monotonic()
    before = None
    pending = None

    def record(started, *, wire=None, **row):
        # Absolute power has at most two pre-write reads. Native code can also do
        # three final checks after the wrapper exhausts its polling schedule.
        late = len(_LATE_CHECK_SLOTS) if absolute and baseline is not None else 0
        if late and readback_registration is not None:
            late += len(_MIDPOINT_SLOTS)
        if len(samples) < 7 + int(absolute) + len(READBACK_OFFSETS_SECONDS) + late:
            finished = time.monotonic()
            elapsed, duration = _sample_offsets(start, started, finished)
            if wire is not None and (spans := wire.split(start, started, finished)) is not None:
                row["transport_ms"] = spans
            row["elapsed_ms"] = elapsed
            if row["event"] == "signed_baseline":
                row["verify_ms"] = duration
            else:
                row["read_ms" if row["event"] == "read" else "exchange_ms"] = duration
            row["at"] = datetime.now(UTC).isoformat(timespec="milliseconds")
            samples.append(row)

    check_pending = False
    prepared_check = verified_reader = None
    poll_options = {}

    missed = False

    def missed_probe(started):
        nonlocal missed
        missed = True
        # A timeout is neither an old state nor a new state. Keep its cost
        # separate from explicit observations, without consuming a sample slot.
        for row in reversed(samples):
            if row["event"] == "write_reply":
                row.setdefault("missed_probe_ms", []).append(round((time.monotonic() - started) * 1000))
                break

    def read(reader, policy, *, initial=False, after_ack=False, next_poll=None, probe=False, full_slot=False,
             late_slot=None):
        nonlocal check_pending
        started = time.monotonic()
        detail = {} if late_slot is None else {"late_slot_ms": late_slot}
        sample = None
        session = poll_options.get("session")
        probing = probe and session is not None and session.can_probe
        if probing:
            from ldm.yeelight_room import GatewayReadInterrupted

            # No topology from a previous poll is ever served to the validator.
            # An identical target only means "keep waiting".
            limit = 0.060 if next_poll is None else min(0.060, next_poll - started - 0.075)
            if limit < 0.010:
                return None
            try:
                unchanged = session.unchanged(reader, policy.node_id, limit)
            except GatewayReadInterrupted:
                # A fresh connection, a paired retry and two separate queries
                # here can swallow multiple polls. A timeout closes the
                # session, so the next read must establish a fresh pair.
                missed_probe(started)
                return None
            cost = round((time.monotonic() - started) * 1000)
            if unchanged:
                record(started, event="read", power=before.power, brightness_percent=before.brightness,
                       color_temperature_kelvin=before.color_temperature, readback_ms={"unchanged_ms": cost},
                       **({"prewrite_reference": True} if next_poll is None else detail))
                return None
            # A change, even in just a secondary field, requires a new pair.
            detail["probe_ms"] = cost
        # The native executor reads again in order immediately before sending.
        if next_poll is not None:
            options = {**poll_options, "full_slot": True} if full_slot else poll_options
            sample = after_ack_reader.try_before(reader, policy.node_id, next_poll, **options)
            if sample is None:
                if full_slot:
                    session.close()  # Next slot must request a new full pair.
                if probing or full_slot:
                    missed_probe(started)
                return None
            value = read_state(sample, policy)
        elif check_pending and not after_ack:
            check_pending = False
            if final_monitor is not None and reader is not verified_reader:
                raise ValueError("Missing independent gateway check")
            value = (prepared_check or final_check)(reader, policy, read_state)
            detail['ordered_stream'] = True
            if prepared_check is not None:
                detail["preconnected"] = prepared_check.used_stream
            elif baseline is not None and baseline.claim_connection is not None:
                detail["preconnected"] = baseline.claim_connection.used_stream
        elif initial and baseline is not None:
            value = baseline.initial(reader, policy)
            record(started, event="signed_baseline", power=value.power)
            return value
        elif initial and check_name is not None:
            value = read_state(check_name(reader, policy), policy)
            detail["joint_name"] = True
        elif initial and overlap_initial_read and command[1] != command[2]:
            with ThreadPoolExecutor(max_workers=1) as pool:
                value = read_state(InitialLampRead(reader, policy.node_id, pool), policy)
        elif after_ack and after_ack_reader is not None:
            sample = after_ack_reader(reader, policy.node_id, **poll_options)
            value = read_state(sample, policy)
        else:
            value = read_state(reader, policy)
        if session is not None and sample is not None and value == before and session.stream is not None:
            session.remember_unchanged(sample.nodes)
        timing = getattr(sample, "timing", None)
        if timing:
            detail["readback_ms"] = timing
        record(started, event="read", power=value.power, brightness_percent=value.brightness,
               color_temperature_kelvin=value.color_temperature, **detail)
        return value

    def snapshot(reader, policy):
        nonlocal before, check_pending, prepared_check
        changing = command[1] != command[2]
        if changing and final_monitor is not None and policy.gateway_identity == final_monitor.config["gateway_identity"]:
            if not group_enrolled():
                raise ValueError("Registration changed before the final probe")
            # The initial reader has already been verified. Start a separate
            # identity probe, never a speculative read of the final lamp state.
            warm = reserve_stream is not None and final_check is not None
            pool = resources.enter_context(ThreadPoolExecutor(max_workers=2 if warm else 1))
            # Require the same initial reader, e.g. a prior settlement must not
            # consume the first probe and leave this one for a different read.
            if final_seed is not None and final_seed[0] is reader:
                probe = final_seed[1]
            else:
                if final_seed is not None:
                    final_seed[1].result()  # A rejected probe must not turn into a retry.
                probe = pool.submit(final_monitor.prepare_power_reader)
            if warm:
                prepared_check = resources.enter_context(reserve_stream(reader, pool))
            original = field._reader

            def consume(selected):
                nonlocal verified_reader
                field._reader = original
                try:
                    if selected != policy or not group_enrolled():
                        raise ValueError("Registration changed during the final probe")
                    # Revalidate identity, network and the original 250 ms deadline.
                    # This is only a reader. The final state is always queried live.
                    result = final_monitor.consume_power_reader(probe.result())
                    if not group_enrolled():
                        raise ValueError("Registration changed after the final probe")
                except (ValueError, OSError, field.DomainError) as error:
                    if baseline is None:
                        raise
                    from absolute_lamp import FinalObservationRejected

                    raise FinalObservationRejected("Final identity probe failed before dispatch") from error
                verified_reader = result
                return result

            resources.callback(setattr, field, "_reader", original)
            field._reader = consume
        if baseline is not None and (not changing or final_monitor.config["gateway_identity"] != policy.gateway_identity):
            raise ValueError("Baseline requires independent gateway verification")
        before = read(reader, policy, initial=True)
        if changing and final_seed is not None:
            # Surface any failure before the native executor reserves the write.
            final_seed[1].result()
            if baseline is not None and final_seed[0] is reader:
                # The signed initial read opened no TCP sockets. Overlap one
                # handshake with the ledger commit, never an actual query.
                from ldm.yeelight_room import reserve_lamp_connection

                baseline.claim_connection = resources.enter_context(reserve_lamp_connection(reader, pool))
        check_pending = changing and final_check is not None
        return before

    def read_after_ack(reader, policy):
        acknowledged = pending is not None and pending[0] == policy.node_id
        value = poll_lamp(reader, policy)
        # Only wake a second, independent reader. Native confirmation and
        # both ledgers still determine whether the scene can finish.
        if (on_power_sample is not None and acknowledged and absolute and baseline is not None
                and before is not None and command[1] != command[2] and value is not None
                and value.power is (command[2] == "on") and value.power is not before.power
                and value.brightness == before.brightness and value.color_temperature == before.color_temperature):
            try:
                on_power_sample()
            except (OSError, ValueError):
                pass
        return value

    def poll_lamp(reader, policy):
        nonlocal before, pending
        acknowledged = pending is not None and pending[0] == policy.node_id
        # The opted-in office mesh echoed the previous state on both early
        # polls. Keep the ACK notification immediate, then use the original
        # 250 ms slot for the first live check. Never move later slots or the
        # deadline, including when emitting progress itself took time.
        delayed = acknowledged and absolute and check_name is not None
        first_probe = False
        if delayed and baseline is not None and after_ack_reader is not None:
            from ldm.yeelight_room import LampReadbackSession

            # The native pre-write check and write have completed. The scope
            # closes the read-only socket before the next worker request.
            nodes = baseline.consume_checked_nodes(reader, policy, before)
            if not getattr(reader, "_try_ordered_room_reads", True):
                nodes = None
            session = LampReadbackSession(reader, policy.node_id, verified_nodes=nodes)
            resources.callback(session.close)
            poll_options["session"] = session
            first_probe = session.can_probe
        if delayed:
            remaining = pending[1] + 0.25 - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
        # A changed first probe goes straight to the normal full read.
        # A timeout drops the reference. A negative hint is never a result.
        value = read(reader, policy, after_ack=acknowledged, probe=first_probe)
        if pending is None:
            before = value
            return value

        node, acknowledged_at = pending
        pending = None
        # Preserve the native full-state comparison, including real changes to
        # brightness or temperature. Extend reads only while the old state persists.
        if policy.node_id == node:
            midpoint_stream = None
            unchanged_at_two = False
            late_stream = None
            for offset in READBACK_OFFSETS_SECONDS:
                if delayed and offset <= 0.25:
                    continue
                if value is not None and value != before:
                    break
                # A slow read can cover several scheduled checks. Skip missed slots.
                due = acknowledged_at + offset
                remaining = due - time.monotonic()
                if remaining <= 0:
                    continue
                # Limit the optional reads to the time left before the next full pair.
                session = poll_options.get("session")
                lead = None
                if (absolute and offset == 1.0 and getattr(reader, "_try_ordered_room_reads", True)
                        and hasattr(after_ack_reader, "try_before")):
                    lead = 0.25
                elif (offset in _MIDPOINT_SLOTS and midpoint_stream is not None and not missed
                      and session.stream is midpoint_stream and session.can_probe
                      and (offset < 2 or unchanged_at_two)):
                    # Only fill gaps on the original healthy stream. The last
                    # gap also needs the full two-second check on this stream.
                    lead = 0.125
                elif offset == 2.0 and session is not None and session.can_probe:
                    # Reinvest one saved request just before the two-second check.
                    lead = 0.125
                elif offset == 2.25 and unchanged_at_two and not missed:
                    # The 2s full pair was still unchanged. Try one node hint
                    # on that healthy socket only. A hint cannot confirm power:
                    # a change still needs a new pair within the remaining time.
                    lead = 0.125
                elif (offset in _LATE_CHECK_SLOTS and late_stream is not None and not missed
                      and session.stream is late_stream and session.can_probe):
                    # Keep all regular slots. Only borrow idle time after a
                    # verified unchanged pair at 2.5 s, on that same stream.
                    lead = 0.125
                if lead is not None and remaining > lead:
                    time.sleep(remaining - lead)
                    tagged = offset in _MIDPOINT_SLOTS or offset in _LATE_CHECK_SLOTS
                    late_slot = round((offset - lead) * 1000) if tagged else None
                    extra = read(reader, policy, next_poll=due, probe=True, late_slot=late_slot)
                    if extra is not None and extra != before:
                        return extra
                    if (offset == 2.25 or tagged) and extra is not None:
                        # The hint changed, but its independent pair disagreed.
                        # Do not keep probing this stream on the regular slot.
                        session.close()
                    remaining = due - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
                # Keep whole-second checks complete. An interrupted probe closes
                # the stream, forcing the next read to take both replies.
                intermediate = offset % 0.5 == 0.25 or offset in (0.5, 1.5)
                probe = intermediate and session is not None and session.can_probe
                # Do not stack the split-read fallback on top of a timed-out
                # full pair. Only a signed, previously working stream gets
                # this path, and at most once can it fail per command.
                bounded = (offset in (1.0, 2.0) and not missed and session is not None
                           and session.can_probe and session.stream is not None
                           and getattr(reader, "_try_ordered_room_reads", True))
                observed = read(reader, policy, after_ack=True, probe=probe, full_slot=bounded,
                                next_poll=due + 0.25 if probe or bounded else None)
                if observed is not None:
                    value = observed
                    if (offset == 1.0 and bounded and baseline is not None and absolute
                            and not missed and observed == before and session.can_probe
                            and session.stream is not None and readback_registration is not None
                            and readback_midpoints_enabled(readback_registration, late_scope)):
                        midpoint_stream = session.stream
                    if offset == 2.0 and session is not None:
                        unchanged_at_two = observed == before and session.can_probe and session.stream is not None
                    if (offset == 2.5 and unchanged_at_two and not missed and observed == before
                            and session is not None and session.can_probe):
                        late_stream = session.stream
        # If scheduling skipped every complete check, do not return a hint.
        if value is None:
            return read(reader, policy, after_ack=True)
        return value

    def send(host, port, request, timeout):
        nonlocal pending
        if request.get("method") != "gateway_set.prop":
            return exchange(host, port, request, timeout)
        # The pinned executor has already reserved and verified this exact write.
        # Only the fade of its one primary lamp can change. Never rewrite a
        # group, another target, a recovery, or a request with other properties.
        instant = False
        if (transition_registration is not None and baseline is not None and absolute
                and args[:1] == ["set-power"] and before is not None and command[1] != command[2]):
            expected = {"id": baseline.enrollment["target"]["node_id"], "nt": 2,
                        "set": {"p": command[2] == "on"}}
            if (request == {"id": 2, "method": "gateway_set.prop", "nodes": [expected]}
                    and request["nodes"][0]["set"]["p"] is expected["set"]["p"]
                    and _instant_primary(transition_registration, late_scope, time.time())):
                request = {**request, "nodes": [{**expected, "duration": 0}]}
                instant = True
        wire = _ExchangeClock(exchange)
        started = time.monotonic()
        reply = wire.measure(exchange, host, port, request, timeout)
        ack = isinstance(reply, dict) and reply.get("result") == "ok"
        record(started, event="write_reply", ack=ack, wire=wire, **({"transition_ms": 0} if instant else {}))
        nodes = request.get("nodes", [])
        if ack and len(nodes) == 1 and before is not None:
            node = nodes[0]
            target_power = node.get("set", {}).get("p")
            if node.get("nt") == 2 and type(target_power) is bool and target_power != before.power:
                pending = node["id"], time.monotonic()
                if (absolute and on_power_ack is not None and target_power is (command[2] == "on")
                        and command[1] != command[2]):
                    try:
                        on_power_ack()
                    except (OSError, ValueError):
                        # Losing the observer must not interrupt native readback or the ledger.
                        pass
        return reply

    # One CLI process handles one confirmed operation. Native code owns authorization,
    # reservation, the write itself, readback comparison and the durable receipt.
    field._state, field.exchange = read_after_ack, send
    try:
        if absolute:
            from absolute_lamp import set_power

            try:
                with ExitStack() as resources:
                    receipt = set_power(field, sys.stdin.readline().rstrip("\r\n"),
                                        args[1] if args[:1] == ["--target"] else None,
                                        command[3], command[4], command[1] == "on", command[2] == "on",
                                        late_scope=late_scope, enrolled=group_enrolled, initial_read=snapshot,
                                        check_name=check_name)
            except LampNameMismatch:
                print(json.dumps({"error_code": "lamp_name_mismatch"}))
                return 1
            except (ValueError, field.DomainError, OSError, sqlite3.Error):
                print(json.dumps({"error_code": "lamp_absolute_request_unresolved"}))
                return 1
            print(json.dumps(receipt))
            return 0 if receipt["status"] in ("applied", "no_change") else 2
        return field.main(args)
    finally:
        field._state, field.exchange = read_state, exchange
        if samples:
            try:
                print("LDM_LAMP_TRACE " + json.dumps(samples, separators=(",", ":")), file=sys.stderr)
            except OSError:
                pass


def _preload_group_modules():
    """Prepare code only. Never prepare a score, a credential or a device observation."""
    # The turn module also registers the source checkout's plugin directory.
    for module in ("site_lamp_turn", "lamp_score_receipt", "group_lamp_power"):
        importlib.import_module(module)


def load_resident(expected, registration):
    """Run the full initial observation alongside imports, only for the pinned named CLI."""
    from site_field_process import NAMED_LAMP_RELEASE

    import ldm

    if expected != NAMED_LAMP_RELEASE:
        return importlib.import_module("ldm.lamp_control"), None
    ldm.__path__.append(str(Path(__file__).resolve().parents[1] / "src" / "ldm"))
    from ldm.site_approval import approval_active

    enrollment = json.loads(registration.read_bytes())
    if not approval_active(enrollment):
        raise ValueError("Expired employee registration")
    from ldm.lan_probe import first_window

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(first_window)
        field = importlib.import_module("ldm.lamp_control")
        # Import the monitor during discovery too. Only serve() may start it.
        import site_lamp_status  # noqa: F401

        if registration_scope(enrollment) is not None and enrollment.get("web_score_key_file"):
            _preload_group_modules()
        try:
            window = pending.result()
        except (ValueError, OSError, field.DomainError):
            # A failed warm-up contributes no evidence. Require a new complete window.
            window = None
    if not approval_active(enrollment) or json.loads(registration.read_bytes()) != enrollment:
        raise ValueError("Registration changed during startup")
    return field, (enrollment, window)


def serve(field, archive, expected, registration):
    initial = None
    if field is None:
        field, initial = load_resident(expected, registration)
    # The archived native package takes precedence. Add installed companion
    # modules only for names absent from the reviewed field release.
    import ldm
    if initial is None:
        ldm.__path__.append(str(Path(__file__).resolve().parents[1] / "src" / "ldm"))
    from site_field_process import NAMED_LAMP_RELEASE
    from site_lamp_status import RegisteredGatewayMonitor, approval_active

    named = expected == NAMED_LAMP_RELEASE
    group_cadence = None
    # Server options only. Some gateways close after a single reply.
    final_check = None
    overlap_probe = named and os.environ.get("LDM_LAMP_OVERLAP_FINAL_PROBE") == "1"
    if named:
        from ldm.yeelight_room import LampReadback

        if os.environ.get("LDM_LAMP_SINGLE_STREAM_CHECK") == "1":
            from ldm.yeelight_room import final_lamp_state

            final_check = final_lamp_state

    enrollment = json.loads(registration.read_bytes())
    late_scope = registration_scope(enrollment) if named else None
    config = enrollment
    # The reviewed native reader discovers on *all* interfaces, even if the
    # web's separate room-read monitor is configured for just one interface.
    config = {**config, "interface": None, "gateway_identity": config["target"]["gateway_identity"]}
    original_reader = field._reader
    options = {}
    if initial is not None:
        original, window = initial
        if not named or original != enrollment or not approval_active(enrollment):
            raise ValueError("Invalid initial discovery scope")
        options["first_window"] = window
        del window, initial
    with (RegisteredGatewayMonitor(config, track_interfaces=True, **options) as monitor,
          ThreadPoolExecutor(max_workers=1) as identity_pool):
        options.clear()
        pending_probe = prepared = None
        outstanding = None

        def verify_identity():
            if not approval_active(enrollment) or json.loads(registration.read_bytes()) != enrollment:
                raise ValueError("Enrollment changed")
            return monitor.prepare_power_reader()

        def reader(policy):
            nonlocal prepared
            initial, prepared = prepared, None
            if policy.gateway_identity != config["gateway_identity"]:
                return original_reader(policy)
            try:
                if initial is not None:
                    return monitor.consume_power_reader(initial)
                return monitor.reader()
            except (ValueError, OSError) as error:
                raise field.DomainError("lamp_gateway_identity_unverified") from error

        field._reader = reader
        try:
            incoming = sys.stdin
            while line := incoming.buffer.readline(8193):
                if len(line) > 8192 or not line.endswith(b"\n"):
                    return 1
                request = json.loads(line)
                if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
                    return 1
                previous, pending_probe, prepared = pending_probe, None, None
                final_seed = None
                if named and set(request) in ({"prepare_gateway"}, {"prepare_gateway", "alongside_names"}):
                    marker = request["prepare_gateway"]
                    if not isinstance(marker, str) or len(marker) != 32:
                        return 1
                    try:
                        # Drain an abandoned probe before accepting another hint.
                        # Never queue more than one or pass its result to a later turn.
                        if outstanding is not None:
                            if wait((outstanding,), timeout=6).not_done:
                                raise ValueError("Unclaimed identity probe timed out")
                            outstanding = None
                        if not approval_active(enrollment) or json.loads(registration.read_bytes()) != enrollment:
                            raise ValueError("Enrollment changed")
                        # Chain at most two independent probes. Out-of-order or
                        # superseded hints can only start a fresh initial check.
                        pair = (previous is not None and previous[2] is None
                                and request.get("alongside_names") == previous[0]
                                and marker != previous[0] and probe_during_names(registration, late_scope))
                        # A marker acknowledges scheduling, never a successful check.
                        if pair:
                            outstanding = identity_pool.submit(verify_identity)
                            pending_probe = marker, previous[1], outstanding
                        else:
                            first = monitor.prepare_power_reader()
                            # The merged read no longer has a preceding name lookup
                            # to hide this independent probe. Prepare identity only.
                            if "alongside_names" not in request and joint_enabled(registration, late_scope):
                                outstanding = identity_pool.submit(verify_identity)
                            pending_probe = marker, first, outstanding
                    except (ValueError, OSError, field.DomainError):
                        print(json.dumps([1, "", ""]), flush=True)
                    else:
                        print(json.dumps([0, marker, ""]), flush=True)
                    continue
                def active():
                    return approval_active(enrollment) and json.loads(registration.read_bytes()) == enrollment

                check_group = group_baseline = joint_room = None
                enrolled = active
                report_sample = "observe_sample" in request
                if report_sample and ("observe_power" not in request or request.pop("observe_sample") is not True
                                      or not isinstance(request.get("checked_lamp"), dict)
                                      or "baseline" not in request["checked_lamp"]):
                    return 1
                report_partial = "observe_partial" in request
                if report_partial and ("checked_group" not in request or "observe_power" not in request
                                       or request.pop("observe_partial") is not True):
                    return 1
                if "checked_group" in request or "group_digest" in request:
                    if (not named or late_scope is None
                            or set(request) - {"observe_power"} != {"checked_group", "group_digest", "token"}):
                        return 1
                    try:
                        def current_group():
                            return active() and ("group_baseline" not in request["checked_group"] or (
                                "observe_power" in request and ordered_check_enabled(registration, late_scope)
                                and baseline_enabled(registration, late_scope)))

                        request["args"], check_group, group_baseline = checked_group_selection(
                            enrollment, request, current_group)
                        if group_baseline is not None and group_overlap_enabled(registration, late_scope):
                            # authorize() checks this before reserving and again
                            # before commit. Live names still use current_group.
                            def enrolled():
                                return active() and group_overlap_enabled(registration, late_scope)

                            def joint_room(identity):
                                return monitor.verified_group_room(identity, identity_pool)

                        if group_cadence is None:
                            from group_lamp_power import GroupPollCadence

                            group_cadence = GroupPollCadence()
                    except (ValueError, KeyError, OSError, TypeError):
                        print(json.dumps([1, '{"error_code":"lamp_name_mismatch"}', ""]), flush=True)
                        continue
                checked = "checked_args" in request or "checked_lamp" in request
                if checked:
                    keys = {"checked_args", "checked_lamp", "token", "gateway_probe"}
                    if (not named or set(request) - {"observe_power"} != keys or late_scope is None
                            or not previous or request["gateway_probe"] != previous[0]
                            or not joint_enabled(registration, late_scope)):
                        print(json.dumps([1, "", ""]), flush=True)
                        continue
                    evidence = request["checked_lamp"]
                    if (not isinstance(evidence, dict) or set(evidence) - {"baseline"} != {"host", "advice"}
                            or ("baseline" in evidence and not baseline_enabled(registration, late_scope))):
                        print(json.dumps([1, "", ""]), flush=True)
                        continue
                    args = request.pop("checked_args")
                    if (not isinstance(args, list) or len(args) not in (5, 7)
                            or len(args) == 7 and (args[0] != "--target" or not isinstance(args[1], str))
                            or args[-5] != "set-power" or args[-4] == args[-3]):
                        return 1
                    request["args"] = args
                # Only the immediately following matching command may consume
                # the probes. Each pre-write check uses a distinct reader.
                if (previous and request.get("gateway_probe") == previous[0]
                        and request["args"][-5:-4] == ["set-power"]):
                    prepared = previous[1]
                    if previous[2] is not None and (checked or probe_during_names(registration, late_scope)):
                        final_seed = prepared[2], previous[2]
                out, trace = io.StringIO(), io.StringIO()
                if not approval_active(config):
                    code = 1
                    out.write('{"error_code":"lamp_approval_expired"}')
                else:
                    try:
                        sys.stdin = io.StringIO(request["token"] + "\n")
                        pipe = sys.stdout

                        def emit_ack():
                            print(json.dumps({"power_ack": request["observe_power"]}), file=pipe, flush=True)

                        def emit_sample():
                            print(json.dumps({"power_sample": request["observe_power"]}), file=pipe, flush=True)

                        def emit_partial():
                            print(json.dumps({"group_partial": request["observe_power"]}), file=pipe, flush=True)

                        with redirect_stdout(out), redirect_stderr(trace):
                            check, probe = final_check, monitor if overlap_probe else None
                            if (named and request["args"][-5:-4] == ["set-power"]
                                    and ordered_check_enabled(registration, late_scope)):
                                # Leave both TCP slots for the initial reads. The gateway can
                                # close a fourth socket when a notification listener is active.
                                from ldm.yeelight_room import final_lamp_state

                                check, probe = final_lamp_state, monitor
                            def check_name(reader, policy):
                                return NamedLampRead(reader, policy, enrollment=enrollment, args=request["args"],
                                                     evidence=request["checked_lamp"], active=active)

                            baseline = None
                            if checked and "baseline" in evidence:
                                def registered():
                                    return active() and baseline_enabled(registration, late_scope)

                                baseline = SignedLampBaseline(field, enrollment, evidence, request["args"], registered)
                            code = run(field, request["args"], overlap_initial_read=named, baseline=baseline,
                                       check_name=check_name if checked else None,
                                       check_group=check_group, group_cadence=group_cadence, joint_room=joint_room,
                                       group_baseline=group_baseline, on_group_partial=emit_partial if report_partial else None,
                                       ordered_group=(check_group is not None
                                                      and ordered_check_enabled(registration, late_scope)),
                                       group_enrolled=(baseline.active if baseline else enrolled) if named else None,
                                       final_check=check, final_monitor=probe, final_seed=final_seed,
                                       after_ack_reader=LampReadback if named else None,
                                       late_scope=late_scope,
                                       transition_registration=registration if baseline else None,
                                       readback_registration=registration if baseline else None,
                                       on_power_sample=emit_sample if report_sample else None,
                                       on_power_ack=emit_ack if named and "observe_power" in request else None)
                    finally:
                        sys.stdin = incoming
                print(json.dumps([code, out.getvalue(), trace.getvalue()]), flush=True)
        finally:
            field._reader = original_reader
    return 0


if __name__ == "__main__":
    archive, expected, *arguments = sys.argv[1:]
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != expected:
        raise SystemExit("Field executor digest mismatch")
    if arguments[:1] == ["--serve"]:
        from site_field_process import SUPPORTED_FIELD_RELEASES
        if expected not in SUPPORTED_FIELD_RELEASES:
            raise SystemExit("Unsupported resident field release")
    sys.path.insert(0, archive)
    if len(arguments) == 2 and arguments[0] == "--serve":
        raise SystemExit(serve(None, Path(archive), expected, Path(arguments[1])))
    field = importlib.import_module("ldm.lamp_control")
    raise SystemExit(run(field, arguments))

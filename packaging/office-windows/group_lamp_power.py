"""One gateway packet for a confirmed set of commissioned lamps, with per-lamp evidence."""

import hashlib
import json
import re
import time
from contextlib import ExitStack, closing, nullcontext

from absolute_lamp import PriorPowerPending, power_tables, previous_trial, reserve_power

from ldm.yeelight import YeelightReader
from ldm.yeelight_room import (
    GatewayReadInterrupted,
    GroupFinalSession,
    GroupPreflightSession,
    GroupReadbackSession,
    read_room_after_write,
)


class GroupReservationBlocked(ValueError):
    """An earlier trial stopped reservation, before this packet could be sent."""

    def __init__(self, group, member):
        super().__init__("Prior lamp operation unresolved")
        self.group = group
        self.member = member


class GroupPollCadence:
    """Short-lived timing history for the resident worker, never a device-state cache."""

    def __init__(self, *, recover_stream=False):
        self.last = None
        self.slow = 0
        self.recover_stream = recover_stream

    def schedule(self, key, offsets, acknowledged):
        if not acknowledged or key != self.last:
            self.slow = 0
        self.last = key
        # Keep the original absolute deadlines. Learn only from completed
        # observations on the same gateway and exact set of physical lamps.
        if self.slow >= 2 and 0.25 in offsets:
            return tuple(t for t in offsets if t >= 0.25)
        return (0, *offsets)

    def observe(self, timing):
        if "all_members_ms" in timing and timing.get("first_changed_member_ms", 0) >= 500:
            self.slow = min(2, self.slow + 1)
        else:
            self.slow = 0


class _ScheduledGroupReadback(GroupReadbackSession):
    """Recover an established post-ACK stream inside one observation slot."""

    def __init__(self, reader, timing):
        super().__init__(reader)
        self.timing = timing
        self.future_slots = ()
        self.established = False

    def read(self, reader):
        # Keep ordinary compatibility handling on the first observation, at the
        # last slot, and on readers that did not support ordered requests.
        if not self.established or not self.future_slots or not getattr(reader, "_try_ordered_room_reads", True):
            rows = read_room_after_write(reader, session=self)
            self.established = self.stream is not None
            return rows
        reused = self.stream is not None
        try:
            # Preserve the normal first attempt, including late but valid replies.
            return self.poll(reader, 0, 0.25)
        except GatewayReadInterrupted:
            # poll closed the old stream. Discard both halves, even if the
            # topology arrived. No command or state from another turn is reused.
            self.timing["stream_interruptions"] = self.timing.get("stream_interruptions", 0) + 1
            now = time.monotonic()
            following = next((slot for slot in self.future_slots if slot > now), now)
            left = min(0.25, following - now - 0.025)
            if not reused or left < 0.025:
                raise
            self.timing["stream_reconnects"] = self.timing.get("stream_reconnects", 0) + 1
            rows = self.poll(reader, 0, left)
            self.timing["stream_recovered"] = self.timing.get("stream_recovered", 0) + 1
            return rows


class RoomSample:
    """Present one pair of gateway replies to the installed field validator."""

    def __init__(self, reader, *, initial, after_write=False, session=None):
        if not after_write and session is not None:
            self.topology, self.nodes = session.sample(reader, initial=initial)
        elif initial:
            from site_lamp_status import room_collections

            self.topology, self.nodes = room_collections(reader)
        elif after_write and isinstance(session, _ScheduledGroupReadback):
            self.topology, self.nodes = session.read(reader)
        elif after_write and isinstance(reader, YeelightReader):
            self.topology, self.nodes = read_room_after_write(reader, session=session)
        else:
            self.topology = reader.query("gateway_get.topology")
            self.nodes = reader.query("gateway_get.node")

    def query(self, method, node_id=None):
        if method == "gateway_get.topology" and node_id is None:
            return self.topology
        if method == "gateway_get.node" and type(node_id) is int:
            return [row for row in self.nodes if row.get("id") == node_id]
        raise ValueError("Unexpected observation")


def _members(request):
    if not isinstance(request, dict) or set(request) not in ({"group", "goal", "members"}, {"group", "members"}):
        raise ValueError("Invalid group request")
    members = request["members"]
    uniform = "goal" in request
    if (not isinstance(request["group"], str) or not re.fullmatch("[0-9a-f]{64}", request["group"])
            or (uniform and type(request["goal"]) is not bool)
            or not isinstance(members, list) or not 2 <= len(members) <= 13):
        raise ValueError("Invalid group bounds")
    fields = {"target", "message", "context", "before"}
    if not uniform:
        fields.add("goal")
    for item in members:
        if (not isinstance(item, dict) or set(item) != fields
                or (not uniform and type(item["goal"]) is not bool)
                or type(item["before"]) is not bool
                or not all(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key)
                           for key in (item["message"], item["context"]))
                or (item["target"] is not None and
                    (not isinstance(item["target"], str) or not re.fullmatch("[0-9a-f]{64}", item["target"])))):
            raise ValueError("Invalid group member")
    if any(len({item[key] for item in members}) != len(members) for key in ("target", "message")):
        raise ValueError("Repeated group member")
    if uniform:
        return [dict(member, goal=request["goal"]) for member in members]
    if len({m["goal"] for m in members}) != 2:
        raise ValueError("Expected different member power goals")
    return members


def _observe(field, reader, policies, *, initial=False, after_write=False, check_group=None, session=None):
    sample = RoomSample(reader, initial=initial, after_write=after_write, session=session)
    if check_group is not None:
        check_group(sample, policies)
    states = []
    for policy in policies:
        try:
            states.append(field._state(sample, policy))
        except field.DomainError:
            states.append(None)
    return states


def set_group_power(field, token, request, offsets, enrollment_active, *, late_scope=None, on_power_ack=None,
                    check_group=None, cadence=None, ordered_group=False, baseline=None, on_partial=None):
    entered = time.monotonic()
    members = _members(request)
    group = request["group"]
    directory = field._policy_directory()

    def authorize():
        if not enrollment_active():
            raise ValueError("Group enrollment changed")
        return [field._selected_policy(directory, token, item["target"]) for item in members]

    with field._trial_store(directory) as db, ExitStack() as preflight:
        policies = authorize()
        if (len({(p.gateway_identity, p.room_id) for p in policies}) != 1
                or len({p.physical_key() for p in policies}) != len(policies)):
            raise ValueError("Group must address distinct lamps in one room")
        fingerprint = hashlib.sha256(json.dumps(
            [request, [p.binding() for p in policies]], sort_keys=True, separators=(",", ":")
        ).encode()).hexdigest()
        power_tables(db)
        db.execute("CREATE TABLE IF NOT EXISTS lamp_power_groups "
                   "(message TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, receipt TEXT)")
        stored = db.execute("SELECT fingerprint,receipt FROM lamp_power_groups WHERE message=?", (group,)).fetchone()
        if stored:
            if fingerprint != stored["fingerprint"]:
                raise ValueError("Group belongs to another decision")
            if check_group is not None:
                # Replay still requires current identity, not the old pre-write power.
                check_group(RoomSample(field._reader(policies[0]), initial=True), policies)
            if stored["receipt"]:
                return json.loads(stored["receipt"])
            return {"status": "pending_reconciliation", "group": group, "members": []}

        reader = field._reader(policies[0])
        checked = check_group is not None and isinstance(reader, YeelightReader)
        link = None
        if baseline is not None and not (checked and ordered_group and on_power_ack is not None and late_scope):
            raise ValueError("Signed group requires checked resident transport")
        if checked and ordered_group:
            session = GroupFinalSession if baseline is not None else GroupPreflightSession
            link = preflight.enter_context(closing(session(reader)))
        reading = time.monotonic()
        if baseline is None:
            initial = _observe(field, reader, policies, initial=True, check_group=check_group, session=link)
        else:
            initial = baseline(field, policies)
            if len(initial) != len(policies):
                raise ValueError("Incomplete signed group")

        sampled = time.monotonic()
        if any(state is None or state.power is not member["before"] for state, member in zip(initial, members)):
            raise ValueError("Member state changed after scoring")
        with db:
            # All reservations, including every superseded trial, commit before the first byte.
            db.execute("INSERT INTO lamp_power_groups VALUES (?,?,NULL)", (group, fingerprint))
            trials = []
            nodes = []
            for index, (member, policy, state) in enumerate(zip(members, policies, initial)):
                goal = member["goal"]
                try:
                    previous = previous_trial(field, db, policy, late_scope=late_scope, before=state.power,
                                              authorize=lambda i=index: authorize()[i])
                except PriorPowerPending as exc:
                    # Leave the transaction by exception so earlier reservations roll back.
                    raise GroupReservationBlocked(group, member["message"]) from exc
                trial = reserve_power(field, db, policy, member["message"], member["context"], state, goal, previous)
                trials.append(trial)
                if trial[0] is not None:
                    nodes.append({"id": policy.node_id, "nt": 2, "set": {"p": goal}})
                    db.execute("UPDATE trials SET phase='applying', attempts=1 WHERE id=?", (trial[0],))
            checking = time.monotonic()
            final_check = _observe(field, reader, policies, check_group=check_group, session=link)
            # Close even on a no-op. An interrupted second sample or close
            # rolls back the reservations before the write can be attempted.
            preflight.close()
            checked_at = time.monotonic()
            if final_check != initial or authorize() != policies:
                raise ValueError("Group changed before dispatch")

        ack = None
        final = initial
        # These durations stay in the native transaction receipt. A transport
        # reply and the observation of a matching member have separate clocks.
        timing = {}
        if nodes:
            if check_group is not None:
                timing["shared_names_and_initial_ms"] = round((sampled - entered) * 1000)
            if link is not None:
                first_key = "signed_initial_ms" if baseline is not None else "ordered_initial_ms"
                timing[first_key] = round((sampled - reading) * 1000)
                timing["ordered_final_ms"] = round((checked_at - checking) * 1000)
            sending = time.monotonic()
            timing["before_send_ms"] = round((sending - entered) * 1000)
            try:
                reply = field.exchange(reader.host, reader.port,
                                       {"id": 2, "method": "gateway_set.prop", "nodes": nodes}, reader.timeout)
                ack = reply.get("result") == "ok"
            except (field.DomainError, OSError):
                ack = False
            returned = time.monotonic()
            timing["packet_roundtrip_ms"] = round((returned - sending) * 1000)
            # This is one packet-level progress event. Even a disconnected
            # observer must not interrupt reconciliation of individual members.
            if ack and on_power_ack is not None:
                try:
                    on_power_ack()
                except Exception:
                    pass
            timing["observation_attempts"] = 0
            expected = [state.model_copy(update={"power": m["goal"]}) for state, m in zip(initial, members)]
            # An ambiguous ACK may follow a successful write. Only observations may repeat.
            started = time.monotonic()
            schedule = (0, *offsets)
            if cadence is not None and checked:
                schedule = cadence.schedule(frozenset(p.physical_key() for p in policies), offsets, ack)
            timing["first_scheduled_poll_ms"] = round(schedule[0] * 1000)
            # Only adjacent, coherent reads can delimit a polling gap. Times
            # start at the packet reply, including any wait to show progress.
            previous_read = None
            # Keep a stream only for this acknowledged packet. A missing ACK
            # always gets an immediate, independent read and never a resend.
            if checked and ack and getattr(cadence, "recover_stream", False) is True:
                context = closing(_ScheduledGroupReadback(reader, timing))
            else:
                context = closing(GroupReadbackSession(reader)) if checked and ack else nullcontext()
            with context as session:
                for index, delay in enumerate(schedule):
                    if delay:
                        remaining = started + delay - time.monotonic()
                        if remaining <= 0 and timing["observation_attempts"]:
                            timing["skipped_poll_slots"] = timing.get("skipped_poll_slots", 0) + 1
                            continue
                        if remaining > 0:
                            time.sleep(remaining)
                    if isinstance(session, _ScheduledGroupReadback):
                        session.future_slots = tuple(started + t for t in schedule[index + 1:])
                    try:
                        timing["observation_attempts"] += 1
                        poll_start_ms = round((time.monotonic() - returned) * 1000)
                        final = _observe(field, reader, policies, after_write=True, session=session)
                    except (GatewayReadInterrupted, field.DomainError, OSError):
                        final = [None] * len(members)
                    observed_ms = round((time.monotonic() - returned) * 1000)
                    coherent = all(now in (old, goal) for old, goal, now in zip(initial, expected, final, strict=True))
                    if not coherent:
                        timing["inconclusive_reads"] = timing.get("inconclusive_reads", 0) + 1
                    if "first_changed_member_ms" not in timing and any(
                        before != target and after == target for before, target, after in zip(initial, expected, final)
                    ):
                        timing["first_changed_member_ms"] = observed_ms
                        timing["first_changed_member_start_ms"] = poll_start_ms
                        if coherent and previous_read is not None:
                            timing["last_unchanged_start_ms"], timing["last_unchanged_end_ms"] = previous_read
                    # One coherent live sample, never a union of different polls.
                    # Only report changed lights and only while all rows match
                    # either their exact starting state or their requested state.
                    if (ack and on_partial is not None and final != expected and coherent
                            and any(now != old for old, now in zip(initial, final, strict=True))):
                        timing["partial_observed_ms"] = observed_ms
                        try:
                            on_partial()
                        except Exception:
                            # Progress delivery cannot change the final reconciliation.
                            pass
                        on_partial = None
                    if final == expected:
                        timing["all_members_ms"] = observed_ms
                        timing["all_members_start_ms"] = poll_start_ms
                        if previous_read is not None:
                            timing["last_incomplete_start_ms"], timing["last_incomplete_end_ms"] = previous_read
                        break
                    previous_read = (poll_start_ms, observed_ms) if coherent else None
            if cadence is not None and checked and ack:
                cadence.observe(timing)

        results = []
        complete = True
        with db:
            for member, before, after, (trial, prior, receipt) in zip(members, initial, final, trials):
                matched = after == before.model_copy(update={"power": member["goal"]})
                if trial is not None:
                    verified = ack is True and matched
                    db.execute("UPDATE trials SET phase=?,ack=?,error=? WHERE id=?",
                               ("applied" if verified else "manual_recovery", ack,
                                None if verified else ("lamp_readback_mismatch" if ack else "lamp_write_unacknowledged"), trial))
                    receipt = field._receipt(db, trial)
                    if prior:
                        receipt["superseded_trial"] = prior
                    db.execute("UPDATE absolute_power_messages SET receipt=? WHERE message=?",
                               (json.dumps(receipt), member["message"]))
                else:
                    verified = matched
                complete = complete and verified
                results.append({"message": member["message"], "readback_matched": matched, "field": receipt})
            result = {"status": "verified" if complete else "requires_review", "group": group,
                      "packet_acknowledged": ack, "members": results, "timing": timing}
            packet = json.dumps(result)
            db.execute("UPDATE lamp_power_groups SET receipt=? WHERE message=?", (packet, group))
            if late_scope and not complete and ack is True:
                from reconcile_late_group import remember_pending

                remember_pending(db, result, late_scope, packet)
        return result

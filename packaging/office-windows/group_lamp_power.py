"""One gateway packet for a confirmed set of commissioned lamps, with per-lamp evidence."""

import hashlib
import json
import re
import time
from contextlib import ExitStack, closing, nullcontext

from absolute_lamp import PriorPowerPending, power_tables, previous_trial, reserve_power

from ldm.contracts import DomainError
from ldm.yeelight import YeelightReader
from ldm.yeelight_room import (
    GatewayReadInterrupted,
    GroupFinalSession,
    GroupHintSession,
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

    def __init__(self, *, group_hints=False):
        self.group_hints = group_hints
        self.last = None
        self.slow = 0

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


class RoomSample:
    """Present one pair of gateway replies to the installed field validator."""

    def __init__(self, reader, *, initial, after_write=False, session=None, window=None):
        if window is not None:
            if initial or not after_write or not isinstance(session, GroupHintSession):
                raise ValueError("Expected a bounded group readback")
            self.topology, self.nodes = session.poll(reader, 0, window)
        elif not after_write and session is not None:
            self.topology, self.nodes = session.sample(reader, initial=initial)
        elif initial:
            from site_lamp_status import room_collections

            self.topology, self.nodes = room_collections(reader)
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


def _observe(field, reader, policies, *, initial=False, after_write=False, check_group=None, session=None,
             window=None):
    sample = RoomSample(reader, initial=initial, after_write=after_write, session=session, window=window)
    if check_group is not None:
        check_group(sample, policies)
    states = []
    for policy in policies:
        try:
            states.append(field._state(sample, policy))
        except field.DomainError:
            states.append(None)
    if isinstance(session, GroupHintSession) and session.stream is not None and None not in states:
        session.remember(sample.nodes)
    return states


def _poll_slots(schedule, enabled):
    """Keep every normal deadline. Only split interior slots between full checks."""
    for i, delay in enumerate(schedule):
        end = schedule[i + 1] if enabled and i + 1 < len(schedule) else None
        split = (delay == 0.5 and end == 1.0 or
                 delay >= 1.25 and delay % 1.0 != 0 and end == delay + 0.25)
        yield delay, False, end if split else None
        if split:
            yield (delay + end) / 2, True, end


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
            # Keep a stream only for this acknowledged packet. A missing ACK
            # always gets an immediate, independent read and never a resend.
            hints = (checked and ack and getattr(cadence, "group_hints", False) is True
                     and schedule[0] == 0.25 and len(offsets) + 1 - len(schedule) >= 2)
            if hints:
                context = closing(GroupHintSession(reader, [p.node_id for p in policies]))
            else:
                context = closing(GroupReadbackSession(reader)) if checked and ack else nullcontext()
            # Two omitted pairs pay for surprises. A normal probe costs one
            # less query if unchanged, one more if changed. An extra costs up
            # to three. Never borrow from a future mandatory full check.
            credit = 4
            partial = False
            extra_used = 0
            with context as session:
                for delay, extra, end in _poll_slots(schedule, hints):
                    probe = (end is not None and credit >= (3 if extra else 1)
                             and session.can_probe and getattr(reader, "_try_ordered_room_reads", True))
                    # Recheck in the longest initial gap, then only while
                    # waiting on remaining members. Each extra hint must be
                    # funded by a previously omitted topology request.
                    if extra and (not probe or credit <= 4 or extra_used >= 2 or (delay != .75 and not partial)):
                        continue
                    if delay:
                        remaining = started + delay - time.monotonic()
                        if remaining <= 0 and timing["observation_attempts"]:
                            continue
                        if remaining > 0:
                            time.sleep(remaining)
                    try:
                        window = None
                        if probe:
                            limit = min(0.060, started + end - time.monotonic() - 0.075)
                            if limit < 0.010 and extra:
                                continue
                            if limit >= 0.010:
                                timing["node_probes"] = timing.get("node_probes", 0) + 1
                                credit -= 1
                                if extra:
                                    extra_used += 1
                                try:
                                    same = session.unchanged(reader, limit)
                                except GatewayReadInterrupted:
                                    timing["probe_interruptions"] = timing.get("probe_interruptions", 0) + 1
                                    if extra:
                                        continue
                                    # The transport closed. Keep this scheduled full check.
                                    same = False
                                if same:
                                    if not extra:
                                        credit += 2
                                        # A hint can never be the final per-member receipt.
                                        final = [None] * len(members)
                                    continue
                            if extra:
                                window = min(0.050, started + end - time.monotonic() - 0.075)
                                if window < 0.010:
                                    continue
                                credit -= 2
                                timing["midpoint_pairs"] = timing.get("midpoint_pairs", 0) + 1
                        timing["observation_attempts"] += 1
                        final = _observe(field, reader, policies, after_write=True, session=session, window=window)
                    except (DomainError, field.DomainError, OSError):
                        if extra:
                            continue
                        final = [None] * len(members)
                    observed_ms = round((time.monotonic() - returned) * 1000)
                    if "first_changed_member_ms" not in timing and any(
                        before != target and after == target for before, target, after in zip(initial, expected, final)
                    ):
                        timing["first_changed_member_ms"] = observed_ms
                    # One coherent live sample, never a union of different polls.
                    # Only report changed lights and only while all rows match
                    # either their exact starting state or their requested state.
                    partial = (ack and (hints or on_partial is not None) and final != expected
                               and all(now in (old, goal) for old, goal, now in zip(initial, expected, final, strict=True))
                               and any(now != old for old, now in zip(initial, final, strict=True)))
                    if partial and on_partial is not None:
                        timing["partial_observed_ms"] = observed_ms
                        try:
                            on_partial()
                        except Exception:
                            # Progress delivery cannot change the final reconciliation.
                            pass
                        on_partial = None
                    if final == expected:
                        timing["all_members_ms"] = observed_ms
                        break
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

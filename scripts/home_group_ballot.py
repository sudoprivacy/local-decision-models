"""Ask for a power goal and an exact registered group in one independent model batch."""

from home_room_selection import room_power_groups


def group_ballot(text, snapshot):
    """Build all alternatives from the inventory without matching any part of the request."""
    lamps = [r for r in snapshot["devices"] if r["product_type"] == 3]
    labels = [r["label"] for r in lamps]
    names = [r.get("display_name") or r["label"] for r in lamps]
    if not 2 <= len(lamps) <= 13 or len(set(labels)) != len(lamps) or len(set(names)) != len(lamps):
        return None
    lookup = dict(zip(labels, names, strict=True))
    choices = {}
    seen = set()
    for group, rows in room_power_groups({"devices": lamps}).items():
        members = tuple(r["label"] for r in rows)
        selected = frozenset(members)
        if len(members) < 2 or selected in seen:
            continue
        seen.add(selected)
        inside = "、".join(lookup[k] for k in members)
        outside = "、".join(lookup[k] for k in labels if k not in selected)
        if not outside:
            title = f"房间内所有灯都操作（{inside}），没有例外。"
        elif group.startswith("灯具保留："):
            title = f"除了{outside}以外的所有灯（{inside}）。"
        else:
            title = f"只操作{group}（{inside}），{outside}保持原状。"
        choices[(group, members)] = title
    if not choices or len(choices) >= 16:
        return None
    choices[None] = "没有符合的范围，或只操作单灯。"
    state = {"用户原话": text, "本房间的灯": names}
    directions = {
        "turn_on": "立即打开两盏或更多灯，未选中的灯保持不动。",
        "turn_off": "立即关闭两盏或更多灯，未选中的灯保持不动。",
        None: "其他要求，包括不操作、查询、禁止、预约、不同动作或单灯操作。",
    }
    return [
        (state, "原话现在要求对多盏灯统一执行什么开关动作？注意区分不让开灯与要求关灯。", directions),
        (state, "这次开关动作的准确范围是哪一组？保持原状的灯不计入。", choices),
    ]


def _votes(text, snapshot, batch):
    questions = group_ballot(text, snapshot)
    if questions is None:
        return None, None, 0
    answers, elapsed = batch(questions)
    direction, scope = answers
    if direction not in questions[0][2] or scope not in questions[1][2]:
        raise ValueError("Unknown group power answer")
    return direction, scope, elapsed


def score_ballot(text, snapshot, batch):
    """Measure the two raw choices in isolation. No execution authority is implied."""
    direction, scope, elapsed = _votes(text, snapshot, batch)
    if direction is None or scope is None:
        return None, elapsed
    group, labels = scope
    return {"target": "group", "action": direction, "group": group, "members": list(labels)}, elapsed


def member_positions(text, frame, review):
    """Validate a live reply, then separate the ordered predictions from its observation."""
    from home_resident_group_review import SCHEMA

    other = review(text, frame)
    if (other.get("schema") != SCHEMA or other.get("model") != "home-decision-9b"
            or other.get("executed") is not False or other.get("mode") != "advice"
            or other.get("observed_at") != frame["observed_at"]
            or type(other.get("inference_ms")) is not int or other["inference_ms"] < 0):
        raise ValueError("Mismatched independent room score")
    labels = [row["label"] for row in frame["lamps"]]
    goals = other.get("goals")
    if other.get("scope") != "immediate" or not isinstance(goals, dict) or set(goals) != set(labels):
        return (), other["inference_ms"]
    return tuple(goals[label] for label in labels), other["inference_ms"]


def mixed_vote(text, names, batch):
    """Ask for both sets independently of the trained position predictions."""
    import re
    from home_lamp_catalog_power import directional_sets

    result = directional_sets(text, names, batch)
    if result is not None:
        goals, cost = result
        states = {"turn_on": "on", "turn_off": "off", "preserve": "keep"}
        return tuple(states.get(x) for x in goals), cost

    # All pair combinations cannot fit the scoring head. Offer individuals and
    # complete families instead. Never change questions after a disagreement.
    groups = {(n,): n for n in names}
    families = {}
    for name in names:
        family = re.sub(r"[\s_-]*[0-9]+$", "", name).strip()
        if family:
            families.setdefault(family, []).append(name)
    for family, ids in families.items():
        if 1 < len(ids) < len(names):
            groups[tuple(ids)] = family + "全部（" + "、".join(ids) + "）"
    if len(groups) > 15:
        return (), 0
    state = {"用户原话": text, "房间登记灯具": names}
    specs = [
        (state, f"原话要把哪一盏或哪一类灯{goal}？只选明确要求现在{goal}的，不要选择要求{other}或不动的灯。",
         {(): f"没有明确要求现在{goal}的灯。", **groups})
        for goal, other in (("打开", "关闭"), ("关闭", "打开"))
    ]
    votes, cost = batch(specs)
    on, off = votes
    if on not in groups or off not in groups or set(on) & set(off):
        return (), cost
    return tuple("on" if n in on else "off" if n in off else "keep" for n in names), cost


def mixed_proposal(text, lamps, positions, batch):
    """Prevent a conflicting mixed plan from falling through to a partial single-lamp operation."""
    from home_lamp_relation import subset_key

    hold = {"target": "clarify", "action": "clarify"}
    if any(r.get("online") is not True for r in lamps) or not set(positions) <= {"on", "off", "keep"}:
        return hold, 0
    inventory = {r["label"]: r.get("display_name") or r["label"] for r in lamps}
    votes, cost = mixed_vote(text, list(inventory.values()), batch)
    if votes != positions:
        return hold, cost
    goals = dict(zip(inventory, positions, strict=True))
    members = [label for label, vote in goals.items() if vote != "keep"]
    group = "全部灯具" if len(members) == len(lamps) else subset_key(inventory, set(members))
    return {"target": "group", "action": "set_member_power", "group": group,
            "members": members, "goals": goals}, cost


class GroupPowerReview:
    """One employee turn. Both the group ballot and any later group must agree with the same lamp goals."""

    def __init__(self, text, snapshot, review, reuse_positions=None):
        self.text = text
        self.snapshot = snapshot
        self.review = review
        self.reuse = reuse_positions
        self.lamps = [r for r in snapshot["devices"] if r["product_type"] == 3]
        self.frame = {"observed_at": snapshot["observed_at"], "lamps": [
            {"label": r["label"], "name": r.get("display_name") or r["label"]} for r in self.lamps
        ]}
        self._positions = None
        self._scope_selected = False

    def can_recover_uniform_group(self):
        """A catalog proposal must still be able to match every independent lamp goal."""
        if self._positions is None:
            return True  # Lazy evidence is checked by check_fallback once there is a proposal.
        active = [goal for goal in self._positions if goal != "keep"]
        return len(active) >= 2 and set(active) in ({"on"}, {"off"})

    def fallback_conflict(self, plan, batch):
        """Keep the lamp-read veto even when the uniform ballot was deferred."""
        if self._positions is None:
            return None, 0
        group = sum(v in ("on", "off") for v in self._positions) > 1
        lamp = any(r["label"] == plan.get("target") for r in self.lamps)
        if lamp and plan["action"] == "read":
            cost = 0
            if not group and self._scope_selected is None:
                _, scope, cost = _votes(self.text, self.snapshot, batch)
                self._scope_selected = scope is not None
            return ("clarify" if group or self._scope_selected else None), cost
        if not group:
            return None, 0
        if (lamp and plan["action"] == "keep") or (
            plan["action"] == "unsupported" and (lamp or plan.get("target") in (None, "unsupported"))
        ):
            return "review_sets", 0
        if lamp and plan["action"] in ("turn_on", "turn_off"):
            return "clarify", 0
        return None, 0

    def positions(self):
        from home_resident_group_review import validate_inventory

        if self._positions is not None:
            return self._positions, 0
        validate_inventory(self.frame)

        def predict():
            return member_positions(self.text, self.frame, self.review)

        self._positions, cost = (predict() if self.reuse is None
                                 else self.reuse(self.text, self.frame["lamps"], predict))
        return self._positions, cost

    def check_fallback(self, plan):
        """The general room scorer may propose another group after the first ballot declined."""
        if plan.get("target") != "group" or plan["action"] not in ("turn_on", "turn_off"):
            return plan
        elapsed = plan["inference_ms"]
        members = plan.get("members")
        online = {r["label"] for r in self.lamps if r.get("online") is True}
        if (2 <= len(self.lamps) <= 13 and isinstance(members, list) and 2 <= len(members) <= len(self.lamps)
                and all(isinstance(v, str) for v in members) and len(set(members)) == len(members)
                and set(members) <= online):
            positions, cost = self.positions()
            elapsed += cost
            power = "on" if plan["action"] == "turn_on" else "off"
            required = tuple(power if r["label"] in members else "keep" for r in self.lamps)
            if positions == required:
                return {**plan, "inference_ms": elapsed}
        return {"target": "clarify", "action": "clarify", "inference_ms": elapsed}

    def propose(self, batch, *, mixed_power=False, defer_uniform_ballot=False):
        from home_lamp_catalog_power import directional_sets

        lamps = self.lamps
        if not 2 <= len(lamps) <= 13:
            return None, 0
        deferred = mixed_power and defer_uniform_ballot
        elapsed = 0
        if not deferred:
            direction, scope, elapsed = _votes(self.text, self.snapshot, batch)
            self._scope_selected = scope is not None
        if mixed_power:
            positions, cost = self.positions()
            elapsed += cost
            if "on" in positions and "off" in positions:
                proposal, cost = mixed_proposal(self.text, lamps, positions, batch)
                return proposal, elapsed + cost
            if deferred:
                # Every uniform choice covers at least two lamps. A shorter
                # selection can never pass the exact position comparison.
                # Only a later lamp read can still need the scope vote.
                if sum(v in ("on", "off") for v in positions) < 2:
                    self._scope_selected = None
                    return None, elapsed
                direction, scope, cost = _votes(self.text, self.snapshot, batch)
                self._scope_selected = scope is not None
                elapsed += cost
        if scope is None:
            return None, elapsed
        group, labels = scope
        if any(r.get("online") is not True for r in lamps if r["label"] in labels):
            return None, elapsed
        if direction is None:
            # The scope alone cannot justify an action. Ask for both explicit power sets.
            names = [e["name"] for e in self.frame["lamps"]]
            demo = [n for n, r in zip(names, lamps, strict=True) if r.get("demo_lamp")]
            result = directional_sets(self.text, names, batch, demo_name=demo[0] if len(demo) == 1 else None)
            if result is None:
                return None, elapsed
            votes, cost = result
            elapsed += cost
            goals = {r["label"]: v for r, v in zip(lamps, votes, strict=True) if v != "preserve"}
            if set(goals) != set(labels) or len(set(goals.values())) != 1:
                return None, elapsed
            direction = next(iter(goals.values()))
            if direction not in {"turn_on", "turn_off"}:
                return None, elapsed

        if not mixed_power:
            positions, cost = self.positions()
            elapsed += cost
        power = "on" if direction == "turn_on" else "off"
        required = tuple(power if r["label"] in labels else "keep" for r in lamps)
        if positions != required:
            return None, elapsed
        return {"target": "group", "action": direction, "group": group, "members": list(labels)}, elapsed


def checked_group(text, snapshot, batch, review, *, reuse_positions=None, mixed_power=False):
    """Run only the registered group ballot, without the general room fallback."""
    return GroupPowerReview(text, snapshot, review, reuse_positions).propose(batch, mixed_power=mixed_power)

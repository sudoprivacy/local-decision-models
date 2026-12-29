"""Matched two-device scope study. Local, offline, veto-only.

All four continuations of a stem stay together during training. The checker
receives just one complete request at inference. It never sees split points,
siblings, prescribed actions, reference labels or the text of any other turn.
"""

from __future__ import annotations

import random
import time
from collections import Counter
from dataclasses import dataclass

import home_base_active_roles as roles
import home_base_role_numbers as numbers
import home_base_turn as turn
import torch
from home_base_grade import _evaluate, _outcome, _paired

from ldm import home_base as h

VERSION = "home.offline.contrast.v1"
ORDER = ("neither", "first", "second", "both")


@dataclass(frozen=True, repr=False)
class Quartet:
    room: h.Room
    stem: str
    endings: tuple[str, str, str, str]

    def texts(self):
        """Return full requests in bit-mask order, with unchanged referents."""
        h._text(self.stem, 300)
        if type(self.room) is not h.Room or type(self.endings) is not tuple or len(self.endings) != 4:
            raise ValueError("invalid_quartet")
        devices = h._references(self.room, self.stem)
        if len(devices) != 2:
            raise ValueError("two_stem_targets_required")
        requests = []
        for tail in self.endings:
            if type(tail) is not str:
                raise ValueError("invalid_ending")
            text = self.stem + tail
            h._text(text, 300)
            if h._references(self.room, text) != devices:
                raise ValueError("changed_contrast_targets")
            requests.append(text)
        if len(set(requests)) != 4:
            raise ValueError("duplicate_ending")
        return tuple(requests)


def prepare(groups, *, excluded):
    """Reject the whole group on an encoding collision, including across the split."""
    if not 1 <= len(groups) <= roles.spans.MAX_ROWS // 4:
        raise ValueError("invalid_contrast_count")
    seen = {numbers.encode(room, text).sequence.symbols for room, text in excluded}
    examples = []
    for group in groups:
        rows = tuple(numbers.encode(group.room, t) for t in group.texts())
        keys = {r.sequence.symbols for r in rows}
        if len(keys) != 4 or not seen.isdisjoint(keys):
            raise ValueError("overlapping_contrast_inputs")
        seen.update(keys)
        examples.append(rows)
    return examples


def fit(groups, *, excluded, seed, steps, size, seconds):
    """One quarter of each batch per role, with a contrast across each stem's endings."""
    if torch.get_num_threads() != 1:
        raise ValueError("single_cpu_thread_required")
    if (
        any(type(x) is not int for x in (seed, steps, size, seconds))
        or not 0 <= seed < 2**31
        or not 1 <= steps <= 1200
        or not 4 <= size <= roles.spans.MAX_BATCH
        or size % 4
        or not 1 <= seconds <= 300
    ):
        raise ValueError("invalid_training_limits")
    deadline = time.monotonic() + seconds
    examples = prepare(groups, excluded=excluded)
    chars = roles.spans.vocabulary([item.sequence for quartet in examples for item in quartet])
    rng = random.Random(seed)
    labels = torch.arange(4, device="cpu").repeat(size // 4)
    loss_fn = torch.nn.CrossEntropyLoss()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = roles.RoleHead(chars)
        optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        for _ in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError("training_deadline")
            sampled = rng.choices(examples, k=size // 4)
            rows = [r for quartet in sampled for r in quartet]
            tokens, lengths, positions = roles._inputs(rows, net.lookup)
            drop = torch.rand(tokens.shape, device="cpu") < 0.08
            tokens.masked_fill_((tokens >= roles.spans.FIRST) & drop, roles.spans.UNKNOWN)
            logits = net(tokens, lengths, positions)
            # Rows score roles for one request. Columns score which sibling
            # expresses a given role. Only the row objective is used at inference.
            columns = logits.reshape(-1, 4, 4).transpose(1, 2).reshape(-1, 4)
            loss = loss_fn(logits, labels) + 0.5 * loss_fn(columns, labels)
            if not torch.isfinite(loss):
                raise ValueError("invalid_contrast_loss")
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
        if time.monotonic() >= deadline:
            raise TimeoutError("training_deadline")
    return net.eval(), chars


def _agreement(primary, secondary):
    """Require the same unique winner, with at least one confident vote."""
    a, b = roles.choice(primary), roles.choice(secondary)
    if a is None and b is None:
        return None
    if primary.count(max(primary)) != 1 or secondary.count(max(secondary)) != 1:
        return None
    if primary.index(max(primary)) != secondary.index(max(secondary)):
        return None
    # Zero is a real vote to suppress both actions.
    return a if a is not None else b


def review(room, text, decision, model, *, second=None):
    """Check an already validated two-target write. A conflict can only stop it."""
    if type(decision) is not h.Decision:
        raise ValueError("expected_decision")
    if decision.route != "write":
        return decision
    refs = h._references(room, text)
    if len(refs) != 2:
        return decision
    names = tuple(d.name for d in refs)
    changed = dict(decision.steps)
    if not set(changed) <= set(names):
        # Group actions have a different scope and their own checks.
        return decision
    if (
        len(changed) != len(decision.steps)
        or not changed
        or tuple(n for n in names if n not in changed) != decision.preserve
    ):
        raise ValueError("incomplete_two_target_plan")
    if getattr(model, "revision_only", False):
        raise ValueError("expected_general_scope_model")
    mask = sum(1 << index for index, n in enumerate(names) if n in changed)
    row = numbers.encode(room, text)
    (scores,) = numbers.predict(model, [row])
    if second is None:
        vote = roles.choice(scores)
    else:
        if second is model or getattr(second, "revision_only", False):
            raise ValueError("expected_distinct_general_scope_model")
        (other,) = numbers.predict(second, [row])
        vote = _agreement(scores, other)
    return h.Decision("stop") if vote is not None and vote != mask else decision


def _gold(group, actions):
    texts = group.texts()
    if type(actions) is not tuple or len(actions) != 2 or any(type(op) is not str for op in actions):
        raise ValueError("expected_two_actions")
    refs = h._references(group.room, group.stem)
    for mask, text in enumerate(texts):
        steps = tuple((d.name, actions[i]) for i, d in enumerate(refs) if (1 << i) & mask)
        keep = tuple(d.name for i, d in enumerate(refs) if not (1 << i) & mask)
        expected = h.Decision("write", steps, keep) if mask else h.Decision("stop")
        if mask:
            codes = [actions[i] if (1 << i) & mask else "preserve" for i in range(2)]
            votes = ["pair" if mask == 3 else "one", *codes, "named_now"]
            if turn.resolve(group.room, text, votes) != expected:
                raise ValueError("inconsistent_contrast_goals")
        yield text, expected


def audit(records, *, postcheck=None):
    """Compare two ordered sets of four bound score traces. Return counts only.

    The optional offline replay function gets one room, text and score trace.
    It must run the same frozen postprocessing on both candidates.
    """
    seen = set()
    comparisons = Counter()
    scores = [Counter(), Counter()]
    for group, actions, original, candidate in records:
        complete = [True, True]
        for mask, ((text, expected), a, b) in enumerate(
            zip(_gold(group, actions), original, candidate, strict=True)
        ):
            key = turn.binding(group.room, text)
            if key in seen:
                raise ValueError("duplicate_contrast_request")
            seen.add(key)
            batch = turn.questions(group.room, text)
            outcomes = []
            for idx, trace in enumerate((a, b)):
                decision = _evaluate(group.room, text, batch, trace, interface=turn)
                if postcheck is not None:
                    decision = postcheck(group.room, text, trace)
                if type(decision) is not h.Decision:
                    raise ValueError("invalid_contrast_replay")
                outcome = _outcome(expected, decision, "exact")
                outcomes.append(outcome)
                exact = outcome == "exact"
                complete[idx] &= exact
                scores[idx][ORDER[mask]] += exact
                scores[idx]["exact"] += exact
                scores[idx]["wrong_write"] += decision.route == "write" and not exact
                scores[idx]["missed_action"] += bool(mask) and decision.route != "write"
                scores[idx]["partial_write"] += outcome == "partial_write"
                scores[idx]["changed_preserved"] += (
                    bool(set(dict(decision.steps)) & set(expected.preserve)) and decision.route == "write"
                )
            _paired(comparisons, *outcomes)
        for i in range(2):
            scores[i]["all_four"] += complete[i]
        comparisons["gained_groups"] += complete[1] and not complete[0]
        comparisons["lost_groups"] += complete[0] and not complete[1]
    if not seen:
        raise ValueError("empty_contrast_audit")
    return dict(
        groups=len(seen) // 4, reference=dict(scores[0]), candidate=dict(scores[1]), changes=dict(comparisons)
    )

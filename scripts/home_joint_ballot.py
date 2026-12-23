"""Share feed-forward work among independently masked 9B votes.

The UnixStreamServer runs one request at a time. Swift builds each attention
mask and scores each head independently. Only one lane executes decoder
code at a time, and all lanes use the same CUDA stream. Never use a partial
result or let a worker survive the lifetime of the model modifications.
"""

import hashlib
import json
import threading
import time
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from queue import Empty, SimpleQueue

_exclusive = threading.Lock()


def _purpose_key(text, state, question, options):
    # Option order is part of the forward pass. Do not keep the utterance in the slot.
    encoded = json.dumps([text, state, question, list(options.items())], ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode()).digest()


class PurposeBallot:
    """One text-only forward for the next authenticated post of this exact turn.

    Never carry over the room, history, target, decision, or any write authority.
    The normal room scorer must ask for this precise question before using it.
    """

    def __init__(self, turn):
        self.turn = turn
        self.deadline = 0
        self.prepared = None
        self.staged = None
        self.matched = False

    def stage(self, slot):
        # Only a completed first pass can follow this one-shot ballot. Keep
        # neither the module nor the original prompts alive through the slot.
        if slot.candidate is not None and slot.eligible and slot.seen == slot.expected:
            self.staged = (weakref.ref(slot.store), slot.store.signature, slot.key, slot.candidate)

    def finish(self, advice):
        staged, self.staged = self.staged, None
        if (not staged or not self.matched or time.monotonic() >= self.deadline
                or advice.get("target") != "group" or advice.get("action") not in ("turn_on", "turn_off")
                or advice.get("executed") is not False or len(advice.get("members") or ()) < 2):
            return
        ref, signature, key, candidate = staged
        store = ref()
        if store is not None and store.signature == signature:
            store.insert(key, candidate)

    def run(self, scorer, rows, score):
        from home_lamp_layer_review import capture_review
        from home_lamp_object_guard import capture_lamp_object
        from home_power_veto import capture_one
        from home_room_request_purpose import purpose_question

        start = time.monotonic()
        paired = getattr(scorer.room_adapters, "paired_prefill", False)
        expected = "purpose" if paired else "scene_intent"
        if len(rows) != 1 or self.prepared is not None or scorer.room_adapters.active != expected:
            raise RuntimeError("expected one initial scene ballot")
        text = rows[0][0]["用户原话"]
        state, q, opts = purpose_question(text)
        specs = [(state, {"question": q, "options": list(opts.values())})]
        features, layers, mentions = [], [], []
        model, tokenizer = scorer.engine.model, scorer.utterance_tokenizer
        try:
            scorer.room_adapters.select("purpose")
            with ExitStack() as stack:
                stack.enter_context(capture_one(features, text, tokenizer))
                stack.enter_context(capture_review(model, layers, features, text, tokenizer, paired=True))
                stack.enter_context(capture_lamp_object(text, tokenizer, mentions))
                extra = {}
                if getattr(getattr(scorer, "args", None), "stage_group_purpose", False):
                    extra["stage"] = self.stage
                choice, scenes, _ = _score_roles(scorer.engine, scorer.room_adapters, specs, rows, score,
                                                  ("purpose", "scene_intent"), **extra)
        finally:
            if not paired:
                scorer.room_adapters.select("scene_intent")
        if len(features) != 1 or len(layers) != 3 or len(mentions) != 1 or mentions[0][0] != text:
            raise RuntimeError("incomplete purpose attribution")
        self.prepared = (weakref.ref(model), _purpose_key(text, state, q, opts), features, layers,
                         mentions[0][1:], choice[0])
        self.deadline = time.monotonic() + 2
        return scenes, (time.monotonic() - start) * 1000

    def consume(self, scorer, text, spec, features, review, mentions):
        from home_target_score import option_probabilities

        pending, self.prepared = self.prepared, None
        if pending is None or time.monotonic() >= self.deadline or review is None:
            return None
        model, key, captured, layers, mention, response = pending
        if (scorer.engine is None or model() is not scorer.engine.model or key != _purpose_key(text, *spec)
                or features or review.layers or mentions):
            return None
        scorer.room_adapters.select("purpose")
        features.extend(captured)
        review.layers.extend(layers)
        mentions.append((text, *mention))
        # Keep ties and validation at the original decision point. The scene paid for the forward.
        action = scorer.winning_action(option_probabilities(response), list(spec[2]), 0)
        self.matched = True
        return action, 0


class NamedBallot:
    """One optional second score, scoped to this invocation of the named selector."""

    def __init__(self, text, opening):
        from home_room_brightness import power_on_questions
        from home_room_selection import lamp_direction_question

        self.specs = (lamp_direction_question(text),)
        if opening:
            self.specs += tuple(power_on_questions(text))
        self.responses = None

    def run(self, scorer, rows, score):
        if len(rows) != 2:
            return score(scorer.engine, rows)
        if self.responses is not None:
            raise RuntimeError("duplicate scope vote")
        other = [(state, {"question": q, "options": list(options.values())})
                 for state, q, options in self.specs]
        first, self.responses, cost = score_pair(scorer.engine, scorer.room_adapters, rows, other, score)
        return first, cost

    def consume(self, scorer, specs):
        from home_target_score import option_probabilities

        responses, self.responses = self.responses, None
        if responses is None:
            return None
        if (len(specs) != len(self.specs) or
                any((a, q, tuple(opts.items())) != (b, r, tuple(other.items()))
                    for (a, q, opts), (b, r, other) in zip(specs, self.specs, strict=True))):
            raise ValueError("direction ballot changed")
        # Already-scored rows need no adapter switch. Each later forward
        # selects its own role before it can access model weights.
        if not getattr(scorer.room_adapters, "paired_prefill", False):
            scorer.room_adapters.select("default")
        return (option_probabilities(r) for r in responses), 0


# Only the shape of the last series of forwards survives the call. Never
# remember whether the check passed or which devices or actions were selected.
_WITH_CHECK = object()


class GroupSchedule:
    """Remember which forwards ran together, never their outputs or a device state.

    By default new text or inventory takes the serial route. The only persistent
    state is a bounded in-process set of digests with family and final-review scheduling hints.
    A miss or an evicted hint merely changes how the next call is scheduled.
    """

    @staticmethod
    def _digest(text, snapshot):
        devices = [(d["product_type"], d["label"], d.get("display_name"), d.get("demo_lamp"))
                   for d in snapshot["devices"]]
        return hashlib.sha256(json.dumps([text, devices], ensure_ascii=False).encode()).digest()

    def __init__(self, scorer, text, snapshot):
        self.digest = self._digest(text, snapshot)
        self.history = vars(scorer).setdefault("_group_schedules", {})
        self.repeat = self.digest in self.history
        hint = self.history.pop(self.digest, False)
        self.repeat_family = bool(hint)
        self.allow_check = getattr(getattr(scorer, "args", None), "joint_group_check", False) is True
        self.repeat_check = self.allow_check and hint is _WITH_CHECK
        self.stage_first = (self.allow_check and not self.repeat
                            and getattr(scorer.args, "joint_staged_family", False) is True)
        self.allow_whole = self.stage_first and getattr(scorer.args, "joint_whole_review", False) is True
        self.prepared_whole = None
        self.scored_whole = False
        self.early_class = None
        self.staged = False
        self.used_check = False
        self.pending_check = None
        self.requested = self.used_members = self.used_family = False
        self.text, self.snapshot = text, snapshot
        self.pending = None

    def finish(self):
        if self.requested and self.used_members:
            if len(self.history) >= 32:
                del self.history[next(iter(self.history))]
            self.history[self.digest] = _WITH_CHECK if self.used_check else self.used_family

    def _family(self):
        from home_room_selection import family_review_questions, room_power_groups

        return family_review_questions(self.text, room_power_groups(self.snapshot))[1]

    def _candidate_check(self):
        from home_room_selection import family_review_questions, power_group_check, room_power_groups

        groups = room_power_groups(self.snapshot)
        candidate, questions = family_review_questions(self.text, groups)
        if questions is not None:
            return power_group_check(self.text, self.snapshot, groups, candidate, True)
        return None

    def _whole(self, projection):
        from home_lamp_relation import subset_key
        from home_named_lamp_power import interpret
        from home_room_selection import power_group_check, room_power_groups

        groups = room_power_groups(self.snapshot)
        lamps = groups.get("全部灯具", ())
        if len(lamps) != 4 or len({r["label"] for r in lamps}) != 4:
            return None
        if projection in ("room/on", "room/off"):
            return power_group_check(self.text, self.snapshot, groups, "全部灯具", True)
        if projection not in ("rest/on", "rest/off"):
            return None
        catalog = {r["label"]: r.get("display_name", r["label"]) for r in lamps}
        try:
            hint = interpret(self.text, list(catalog.values()), projection)
        except ValueError:
            return None
        if hint is None:
            return None
        chosen = [lamps[i] for i in range(len(lamps)) if i in hint[1]]
        labels = {r["label"] for r in chosen}
        selected = next((name for name, rows in groups.items()
                         if {row["label"] for row in rows} == labels), None)
        if selected is None:
            selected = subset_key(catalog, labels)
            groups[selected] = chosen
        return power_group_check(self.text, self.snapshot, groups, selected, True)

    def prepare_whole(self, scorer, specs, projection):
        # Wait for both the group and class votes. The ordinary selector
        # reaches these member questions only when it actually chose lamps.
        if (not self.allow_whole or not self.requested or not self.used_members or self.staged
                or self.scored_whole or len(specs) != 2
                or self._digest(self.text, self.snapshot) != self.digest):
            return None
        check = self._whole(projection)
        if check is None:
            return None
        self.scored_whole = True
        ballot = _WholeReview(check)
        votes, cost = scorer.option_votes(specs, "member", ballot=ballot)
        self.prepared_whole = _purpose_key(self.text, *check), ballot
        return votes, cost

    def scope(self, scorer, spec, projection=None):
        if self.prepared_whole is not None:
            key, ballot = self.prepared_whole
            self.prepared_whole = None
            if (key == _purpose_key(self.text, *spec)
                    and self._digest(self.text, self.snapshot) == self.digest):
                current = self._whole(projection)
                if current is not None and key == _purpose_key(self.text, *current):
                    return ballot.verdict(scorer), 0
        if self.allow_check and self.used_members and self.used_family and not self.used_check:
            held, self.pending_check = self.pending_check, None
            expected = self._candidate_check()
            key = _purpose_key(self.text, *spec)
            if (expected is not None and key == _purpose_key(self.text, *expected)
                    and self._digest(self.text, self.snapshot) == self.digest):
                self.used_check = True
                if held is not None and held[0] == key:
                    return held[1], 0
        if (not (self.repeat_family or self.stage_first) or self.pending is not None
                or self.early_class is not None or self.requested):
            return None
        from home_room_selection import group_scope_question

        if not any(GroupBallot._key((spec,)) == GroupBallot._key((group_scope_question(self.text, p),))
                   for p in (True, False)):
            return None
        extra = self._family()
        if extra is None:
            return None
        if self.stage_first:
            from home_room_selection import group_device_class_question, lamp_direction_question

            # Keep class and direction in their original two-row lane. Do not
            # speculate about members before the selector requests them.
            pair = (group_device_class_question(self.text), lamp_direction_question(self.text))
            votes, cost = scorer.option_votes((spec, *pair), "default", ballot=self)
            votes = iter(votes)
            self.early_class = GroupBallot._key(pair), votes
            return votes, cost
        check = self._candidate_check() if self.repeat_check else None
        questions = (spec, *extra) if check is None else (spec, *extra, check)
        votes, cost = scorer.option_votes(questions, "default", ballot=self)
        votes = iter(votes)
        self.pending = GroupBallot._key(extra), self._family_votes(votes, check)
        return votes, cost

    def take_class(self, specs):
        held, self.early_class = self.early_class, None
        if (held is not None and held[0] == GroupBallot._key(specs)
                and self._digest(self.text, self.snapshot) == self.digest):
            self.staged = True
            return held[1], 0
        return None

    def _family_votes(self, votes, check):
        # Neither an unused check nor an unused direction should break a tie
        # in the selector. Only ask for the winning option at consumption.
        key = _purpose_key(self.text, *check) if check is not None else None

        def family_votes():
            yield next(votes)
            second = next(votes)
            if key is not None:
                self.pending_check = key, votes
            yield second

        return family_votes()

    def run(self, scorer, rows, score):
        # Preserve each lane's original padding, mask and readout dimensions.
        # Joining all three rows into one batch changes the option scores.
        if len(rows) == 4 and self.repeat_check:
            return _score_checked_scope(scorer, rows, score)
        if len(rows) != 3:
            raise ValueError("expected one scope and two family rows")
        if self.staged and self.used_family:
            # Compute the optional final check on the single-row lane but
            # return it last, so its winner is not read unless requested.
            last, pair, cost = _score_roles(scorer.engine, scorer.room_adapters, rows[2:], rows[:2],
                                            score, ("default", "default"))
            return [*pair, *last], cost
        first, other, cost = _score_roles(scorer.engine, scorer.room_adapters, rows[:1], rows[1:],
                                          score, ("default", "default"))
        return [*first, *other], cost

    def family(self, specs, scorer=None):
        if not self.used_members or self.used_family:
            return None
        questions = self._family()
        if questions is None or GroupBallot._key(specs) != GroupBallot._key(questions):
            return None
        self.used_family = True
        if self.staged and scorer is not None and self._digest(self.text, self.snapshot) == self.digest:
            check = self._candidate_check()
            if check is not None:
                votes, cost = scorer.option_votes((*specs, check), "default", ballot=self)
                return self._family_votes(iter(votes), check), cost
        if self.pending is not None:
            (key, votes), self.pending = self.pending, None
            if key == GroupBallot._key(specs):
                return votes, 0
        return None


class _WholeReview:
    """The selector may never need the second member vote. Keep the final head independent."""

    def __init__(self, check):
        self.check = check
        self.response = None

    def run(self, scorer, rows, score):
        if len(rows) != 2 or self.response is not None:
            raise ValueError("expected a single two-row member vote")
        state, question, options = self.check
        full = [(state, {"question": question, "options": list(options.values())})]
        pair, final, cost = _score_roles(scorer.engine, scorer.room_adapters, rows, full,
                                         score, ("member", "default"))
        self.response, = final
        return pair, cost

    def verdict(self, scorer):
        from home_target_score import option_probabilities

        response, self.response = self.response, None
        if response is None:
            raise ValueError("missing or spent whole-room check")
        yield scorer.winning_action(option_probabilities(response), list(self.check[2]), 0)


class GroupBallot:
    """Score the two lamp membership rows alongside the group class and direction.

    This object lives in one selection only. The class still decides whether
    membership is read at all. Neither head can bypass the final scope review.
    """

    @staticmethod
    def _key(specs):
        return tuple((state, q, tuple(options.items())) for state, q, options in specs)

    @classmethod
    def prepare(cls, text, devices, first, second):
        from home_lamp_relation import relation_questions
        from home_room_selection import (
            group_device_class_question,
            lamp_direction_question,
            lamp_relation_inputs,
        )

        # The same callback is used for the independent family review.
        if cls._key((first, second)) != cls._key((group_device_class_question(text), lamp_direction_question(text))):
            return None
        lamps = [d for d in devices if d["product_type"] == 3]
        names = [d.get("display_name", d["label"]) for d in lamps]
        if len(names) != 4 or len(set(names)) != 4 or len({d["label"] for d in lamps}) != 4:
            return None
        bound = [name for name, d in zip(names, lamps, strict=True) if d.get("demo_lamp") is True]
        display, refs = lamp_relation_inputs(names, bound[0] if len(bound) == 1 else None)
        if refs is None:
            return None
        return cls((first, second), relation_questions(text, display, refs))

    def __init__(self, specs, questions):
        from copy import deepcopy

        self.specs = specs
        self.questions = questions
        self.key = deepcopy(self._key(questions))
        self.responses = self.pending = None

    def run(self, scorer, rows, score):
        if len(rows) != 2 or self.responses is not None:
            raise ValueError("expected one full lamp group ballot")
        other = [(state, {"question": q, "options": list(opts.values())}) for state, q, opts in self.specs]
        first, self.responses, cost = _score_roles(
            scorer.engine, scorer.room_adapters, rows, other, score, ("member", "default"), scheduled_repeat=True)
        return first, cost

    def score(self, scorer):
        from home_target_score import option_probabilities

        self.pending, cost = scorer.option_votes(self.questions, "member", ballot=self)
        votes = (scorer.winning_action(option_probabilities(r), list(spec[2]), 0)
                 for r, spec in zip(self.responses, self.specs, strict=True))
        return votes, cost

    def consume(self, questions):
        pending, self.pending = self.pending, None
        if pending is None or self._key(questions) != self.key:
            raise ValueError("group member ballot changed or already consumed")
        return pending, 0


_pointwise = weakref.WeakKeyDictionary()


def install_pointwise(bindings):
    """Pin known local forwards without accepting foreign overrides during scoring."""
    if any("forward" in vars(m) or m in _pointwise for m, _ in bindings):
        raise RuntimeError("layer already overridden")
    for module, forward in bindings:
        _pointwise[module] = weakref.ref(forward)
        module.forward = forward


@contextmanager
def _forward(module, replacement):
    previous = vars(module).get("forward")
    known = _pointwise.get(module) if _pointwise else None
    if (known is None and "forward" in vars(module)) or (
            known is not None and (previous is None or known() is not previous)):
        raise RuntimeError("layer already overridden")
    module.forward = replacement
    try:
        yield
    finally:
        if known is None:
            del module.forward
        else:
            module.forward = previous


def enable_gdn_inputs(adapters, *, paired=False):
    """Check the exact decoder that normalizes and masks both projection inputs."""
    import torch
    from compare_room_prefix import _SOURCE
    from transformers.models.qwen3_5 import modeling_qwen3_5 as module

    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != _SOURCE:
        raise ValueError("Unverified Qwen3.5 input projection path")
    blocks = adapters.model.get_base_model().model.language_model.layers
    linear = [b for b in blocks if hasattr(b, "linear_attn")]
    if len(blocks) != 32 or len(linear) != 24:
        raise ValueError("Unexpected GDN layer layout")
    for block in linear:
        if (type(block) is not module.Qwen3_5DecoderLayer
                or type(block.linear_attn) is not module.Qwen3_5GatedDeltaNet):
            raise ValueError("Unexpected GDN implementation")
        _gdn_bases(torch, block.linear_attn)
        if paired:
            _dense_base(torch, block.linear_attn.out_proj)
    if paired:
        for block in blocks:
            if hasattr(block, "linear_attn"):
                continue
            if (type(block) is not module.Qwen3_5DecoderLayer
                    or type(block.self_attn) is not module.Qwen3_5Attention):
                raise ValueError("Unexpected self attention implementation")
            _attention_bases(torch, block.self_attn)
    adapters.paired_prefill = paired
    adapters.gdn_mask = module.apply_mask_to_padding_states


def _dense_base(torch, projection):
    base = projection.get_base_layer() if hasattr(projection, "get_base_layer") else projection
    if (type(base) is not torch.nn.Linear or base.training or "forward" in vars(base)
            or base._forward_hooks or base._forward_pre_hooks):
        raise RuntimeError("Expected an unmodified dense GDN base")
    return base


def _gdn_bases(torch, attention):
    return [_dense_base(torch, p) for p in (attention.in_proj_qkv, attention.in_proj_z)]


def _attention_bases(torch, attention):
    return [_dense_base(torch, p) for p in (attention.q_proj, attention.k_proj, attention.v_proj)]


@contextmanager
def _gdn_inputs(torch, block, left, right, mask, checks, *, member_inputs=False, reuse_mask=False):
    if reuse_mask and (mask is None or not hasattr(block, "linear_attn")):
        raise RuntimeError("Missing GDN mask preparation")
    if mask is None or not (hasattr(block, "linear_attn") or member_inputs):
        yield
        return
    norm = block.input_layernorm
    if hasattr(block, "linear_attn"):
        bases = _gdn_bases(torch, block.linear_attn)
    else:
        bases = _attention_bases(torch, block.self_attn)

        def mask(x, _):
            return x
    lanes = (left, right)
    raw = [lane[0] for lane in lanes]
    normalized = [norm(x) for x in raw]
    inputs = [mask(x, lane[1].get("attention_mask")) for x, lane in zip(normalized, lanes, strict=True)]
    flat = [x.flatten(0, 1) for x in inputs]
    joined = torch.cat(flat)
    pending = []
    seen = [None, None]

    def consume(expected, outputs):
        calls = list(enumerate(zip(expected, outputs, strict=True)))
        pending.append(calls)

        def forward(x):
            if not calls:
                raise RuntimeError("Duplicate GDN input")
            index, (ref, out) = calls.pop(0)
            if x.shape != ref.shape or x.dtype != ref.dtype or x.device != ref.device:
                raise RuntimeError("Invalid GDN input layout")
            last = seen[index]
            if x is not ref and not (last is not None and x is last[0] and ref is last[1]):
                # Verify masked copies on-device. Check the combined result
                # once per pair rather than synchronizing after every layer.
                checks.append(torch.eq(x, ref).all())
                seen[index] = x, ref
            return out
        return forward

    with ExitStack() as stack:
        # For the direct GDN call we supply exactly the masked tensor used by
        # its two base projections to every adapter and remaining projection.
        stack.enter_context(_forward(norm, consume(raw, inputs if reuse_mask else normalized)))
        for base in bases:
            pair = base(joined).split([x.size(0) for x in flat], 0)
            outputs = [y.view(*x.shape[:2], -1) for x, y in zip(inputs, pair, strict=True)]
            stack.enter_context(_forward(base, consume(inputs, outputs)))
        yield
        if any(pending):
            raise RuntimeError("Incomplete GDN projections")


def _verify_inputs(torch, checks):
    if checks and not torch.stack(checks).all().item():
        raise RuntimeError("GDN input changed during paired scoring")


def _direct_prefill(block, paired):
    """Only the source-checked GB10 profile may skip the decoder's dummy residuals."""
    if not paired or not _pointwise or block.mlp not in _pointwise:
        return False
    for module in (block.input_layernorm, block.post_attention_layernorm, block.mlp):
        known = _pointwise.get(module)
        if known is None or known() is None or vars(module).get("forward") is not known():
            raise RuntimeError("Unexpected paired prefill override")
    return True


def _attention_only(block, lane):
    """Match the pinned decoder up to the first residual addition."""
    x, kw = lane
    states = block.input_layernorm(x)
    if hasattr(block, "linear_attn"):
        # _gdn_inputs has already applied the original padding mask. In the
        # pinned implementation it is used only at entry to linear_attn.
        return block.linear_attn(hidden_states=states, cache_params=kw.get("past_key_values"), attention_mask=None)
    result, _ = block.self_attn(hidden_states=states, **kw)
    return result


def _gdn_pair(torch, block, original, adapted, left, right, roles, *, direct=False):
    """Keep the native attention paths and share only the dense output product.

    The pinned decoder adds attention to its input, then adds the MLP of
    the normalized residual. Hold each attention result at out_proj, then
    reconstruct those two additions after applying the original adapters.
    """
    projection = block.linear_attn.out_proj
    base = _dense_base(torch, projection)
    captured = []

    def hold(x):
        captured.append(x)
        return x.new_zeros((*x.shape[:-1], base.out_features))

    def other(fn):
        if any(module.active_adapters != [roles[0]] for module in adapted):
            raise RuntimeError("Unexpected adapter before GDN projection")
        saved = [module._active_adapter for module in adapted]
        try:
            for module in adapted:
                module._active_adapter = [roles[1]]
            return fn()
        finally:
            for module, active in zip(adapted, saved, strict=True):
                module._active_adapter = active

    if direct:
        # out_proj is the last operation. Return its input for the real
        # paired projection below without constructing a zero output.
        with _forward(projection, lambda x: x):
            captured = [_attention_only(block, left), other(lambda: _attention_only(block, right))]
    else:
        with (_forward(projection, hold), _forward(block.mlp, torch.zeros_like),
              _forward(block.post_attention_layernorm, lambda x: x)):
            original(left[0], **left[1])
            other(lambda: original(right[0], **right[1]))
    if len(captured) != 2 or any(x.ndim != 3 or x.shape[:2] != lane[0].shape[:2]
                                for x, lane in zip(captured, (left, right), strict=True)):
        raise RuntimeError("Invalid GDN output layout")
    flat = [x.flatten(0, 1) for x in captured]
    sizes = [x.size(0) for x in flat]
    pair = base(torch.cat(flat)).split(sizes, 0)
    outputs = [y.view(*x.shape[:2], -1) for x, y in zip(captured, pair, strict=True)]
    if projection is not base:
        # Re-enter each PEFT wrapper once with its own original features.
        calls = list(zip(captured, outputs, strict=True))

        def consume(x):
            if not calls or calls[0][0] is not x:
                raise RuntimeError("Unexpected adapted GDN output input")
            return calls.pop(0)[1]

        with _forward(base, consume):
            outputs = [projection(captured[0]), other(lambda: projection(captured[1]))]
        if calls:
            raise RuntimeError("Missing GDN output projection")
    if any(out.shape != lane[0].shape for lane, out in zip((left, right), outputs, strict=True)):
        raise RuntimeError("Invalid GDN residual layout")
    a, b = left[0] + outputs[0], right[0] + outputs[1]
    features = [block.post_attention_layernorm(x).flatten(0, 1) for x in (a, b)]
    x, y = block.mlp(torch.cat(features).unsqueeze(0)).split(sizes, 1)
    return a + x.view_as(a), b + y.view_as(b)


def _combine(torch, block, original, adapted, left, right, roles, *, gdn_mask=None, checks=None,
             paired_prefill=False):
    direct = _direct_prefill(block, paired_prefill)
    if (paired_prefill and hasattr(block, "linear_attn")
            and (roles == ("purpose", "scene_intent") or right[0].size(0) == 3)):
        with _gdn_inputs(torch, block, left, right, gdn_mask, checks, reuse_mask=direct):
            return _gdn_pair(torch, block, original, adapted, left, right, roles, direct=direct)
    # The pinned Qwen block adds its MLP output exactly once to the residual.
    # Keep the original two attention paths, including their separate adapters.
    features = []

    def capture(hidden):
        features.append(hidden)
        return torch.zeros_like(hidden)

    # The single-row scene/purpose pair must retain its original matmul shapes.
    members = (paired_prefill and roles == ("member", "default")
               and left[0].size(0) == 2 and right[0].size(0) == 3)

    def residual(lane):
        if not direct:
            return original(lane[0], **lane[1])
        value = lane[0] + _attention_only(block, lane)
        features.append(block.post_attention_layernorm(value))
        return value

    use_mask = direct and hasattr(block, "linear_attn")
    with (_gdn_inputs(torch, block, left, right, gdn_mask, checks, member_inputs=members, reuse_mask=use_mask),
          nullcontext() if direct else _forward(block.mlp, capture)):
        if any(module.active_adapters != [roles[0]] for module in adapted):
            raise RuntimeError("unexpected adapter")
        a = residual(left)
        saved = [module._active_adapter for module in adapted]
        try:
            for module in adapted:
                module._active_adapter = [roles[1]]
            b = residual(right)
        finally:
            for module, active in zip(adapted, saved, strict=True):
                module._active_adapter = active
    if len(features) != 2 or not torch.is_tensor(a) or not torch.is_tensor(b):
        raise RuntimeError("unexpected residual layout")
    if any(x.ndim != 3 or x.shape != y.shape for x, y in zip(features, (a, b), strict=True)):
        raise RuntimeError("unexpected feed-forward layout")
    flat = [x.flatten(0, 1) for x in features]
    x, y = block.mlp(torch.cat(flat).unsqueeze(0)).split([v.size(0) for v in flat], 1)
    return a + x.view_as(a), b + y.view_as(b)


def _interleave(torch, blocks, roles, left, right, *, timeout, names=("member", "default"),
                gdn_mask=None, paired_prefill=False, reuse=None):
    """The calling thread owns the first head. Release it only after restoring that head."""
    # Each channel has one producer and one consumer. The next layer waits
    # for its reply, so we need neither capacity tracking nor task accounting.
    submit, ready = SimpleQueue(), SimpleQueue()
    owner = threading.current_thread()
    stream = torch.cuda.current_stream()
    stopped = threading.Event()
    result = []
    errors = []
    checks = []
    completed = 0

    def wait(channel):
        try:
            item = channel.get(timeout=timeout)
        except Empty:
            raise TimeoutError("joint scoring rendezvous expired") from None
        if item is None or stopped.is_set():
            if errors:
                raise RuntimeError("direction scoring failed") from errors[0]
            raise RuntimeError("joint scoring interrupted")
        return item

    def work():
        try:
            with torch.cuda.stream(stream):
                result.append(right())
        except BaseException as exc:
            errors.append(exc)
        finally:
            ready.put(None)

    worker = threading.Thread(target=work, name="lamp-direction")
    positions = [0, 0]

    def layer(index, block):
        original = block.forward

        @wraps(original)
        def run(x, **kw):
            nonlocal completed
            if torch.is_grad_enabled() or torch.cuda.current_stream() != stream or stopped.is_set():
                raise RuntimeError("expected inference on the request stream")
            current = threading.current_thread()
            if current is not owner and current is not worker:
                raise RuntimeError("foreign model call")
            slot = int(current is worker)
            if positions[slot] != index:
                raise RuntimeError("mismatched layer order" if slot else "unexpected member layer")
            positions[slot] += 1
            if reuse is not None and reuse.passthrough(index):
                return x
            if current is owner:
                submit.put((index, x, kw))
                if index == 0:
                    worker.start()
                hidden = wait(ready)
                if index + 1 == len(blocks):
                    worker.join(timeout)
                    if worker.is_alive():
                        raise TimeoutError("direction scoring did not finish")
                    if errors or len(result) != 1:
                        raise RuntimeError("missing direction readout")
                return hidden
            expected, hidden, params = wait(submit)
            if index != expected:
                raise RuntimeError("mismatched layer order")
            both = reuse.previous(index, ((hidden, params), (x, kw))) if reuse is not None else None
            if both is None:
                both = _combine(torch, block, original, roles[index], (hidden, params), (x, kw), names,
                                gdn_mask=gdn_mask, checks=checks, paired_prefill=paired_prefill)
                if reuse is not None:
                    reuse.capture(index, both)
            a, b = both
            completed = index + 1
            ready.put(a)
            return b

        return run

    with ExitStack() as stack:
        for index, block in enumerate(blocks):
            stack.enter_context(_forward(block, layer(index, block)))
        try:
            first = left()
        finally:
            stopped.set()
            submit.put(None)
            # Do not restore shared modules while the other lane is in flight.
            if worker.ident is not None:
                worker.join()
        if errors or completed != len(blocks) or len(result) != 1:
            raise RuntimeError("incomplete joint scoring")
        _verify_inputs(torch, checks)
        return first, result[0]


def score_pair(engine, adapters, member_rows, direction_rows, score):
    if len(member_rows) != 2 or len(direction_rows) not in (1, 3):
        raise ValueError("expected one named lamp ballot")
    return _score_roles(engine, adapters, member_rows, direction_rows, score, ("member", "default"))


@contextmanager
def _second_readout(torch, adapters, first, second):
    """The first lane is parked inside the decoder until the worker restores its head."""
    # Swift keeps the original head in a closure. Copy every parameter and
    # calibration buffer in place, just as RoomAdapters.select does. No need
    # to walk PEFT twice since _combine already switches every adapted layer.
    destinations = adapters.destinations
    if (not destinations or adapters.active != first
            or any(adapters.values[name].keys() != destinations.keys() for name in (first, second))):
        raise RuntimeError("incomplete joint scoring head")

    def load(name):
        with torch.no_grad():
            for key, tensor in destinations.items():
                tensor.copy_(adapters.values[name][key])

    try:
        load(second)
        yield
    finally:
        try:
            load(first)
        except BaseException:
            # A subsequent select must reload the head even for the same role.
            adapters.active = None
            raise


def _adapter_check():
    """Avoid AttributeError on plain torch modules. Never cache a module's adapter state."""
    from torch.nn import Module

    ordinary = {}

    def has_adapter(module):
        cls = type(module)
        simple = ordinary.get(cls)
        if simple is None:
            # PEFT wrappers may forward missing attributes to the base layer.
            # Descriptors and custom lookup must still run on every visit.
            simple = (type(cls) is type and cls.__getattribute__ is object.__getattribute__
                      and getattr(cls, "__getattr__", None) is Module.__getattr__
                      and not any("lora_A" in parent.__dict__ for parent in cls.__mro__))
            ordinary[cls] = simple
        if not simple:
            return hasattr(module, "lora_A")
        values = module.__dict__
        return ("lora_A" in values or "lora_A" in values["_modules"]
                or "lora_A" in values["_parameters"] or "lora_A" in values["_buffers"])

    return has_adapter


def _paired_layers(model, blocks, first_role, second_role, *, observed=None):
    """Validate all adapters on each call without scanning every layer twice."""
    has_adapter = _adapter_check()
    roles = []
    inspected = set()
    for block in blocks:
        members = set()
        adapted = []
        for _, module in block.named_modules(memo=members):
            if observed is not None:
                observed.append(module)
            if has_adapter(module):
                adapted.append(module)
        if (not adapted or any(first_role not in m.lora_A or second_role not in m.lora_A for m in adapted)
                or any(has_adapter(m) for m in block.mlp.modules())):
            raise RuntimeError("incompatible layer adapters")
        roles.append(adapted)
        inspected.update(members)
    # Traverse the model outside the decoder. Still visit each block root
    # to ensure the exact blocks we inspected are attached to this model.
    missing = set(blocks)
    inspected.difference_update(missing)
    for _, module in model.named_modules(memo=inspected):
        if module in missing:
            missing.remove(module)
        elif has_adapter(module):
            raise RuntimeError("adapter outside paired decoder blocks")
    if missing:
        raise RuntimeError("detached paired decoder blocks")
    return roles


class LayerReuse:
    """Per resident, immutable office checkpoint. No raw text, token IDs or scores in the table."""

    capacity = 12
    budget = 96 * 1024 * 1024
    max_entry = 24 * 1024 * 1024

    def __init__(self, model, *, staged=False, compact=False, one_hour=False, eight_hours=False, on_repeat=False,
                 sixteen_entries=False):
        if type(sixteen_entries) is not bool or (sixteen_entries and not compact):
            raise ValueError("Sixteen activation entries require compact checkpoints")
        if sixteen_entries:
            # Several small title and group passes can exhaust the entry
            # count well below the byte limit. Only lift the count limit.
            self.capacity = 16
        if type(eight_hours) is not bool or (eight_hours and (not compact or one_hour)):
            raise ValueError("Eight-hour reuse requires compact checkpoints and a single retention period")
        if (compact or one_hour) and not staged:
            raise ValueError("Compact or extended reuse requires staged layers")
        # Only the purpose branch collects attribution at blocks 16 and 24.
        # All readout heads, attribution and the final block always run.
        self.checkpoints = (14, 22, 30) if staged else (14,)
        self.compact = compact
        # Expiry is measured from insertion. Exact hits never renew the window.
        self.lifetime = 8 * 3600 if eight_hours else (3600 if one_hour else 60)
        self.owner = weakref.ref(model)
        self.entries = {}
        # One optional scene-step checkpoint may use spare bytes. Never
        # displace a regular entry or borrow from the next regular insert.
        self.steps = {}
        # A single exact sensor-detail checkpoint has the lowest priority.
        # It can use spare bytes but never evict a title, scene or group.
        self.sensor = {}
        self.signature = None
        self.recent = {} if on_repeat else None

    def collect(self, names, batches, *, scheduled_repeat=False):
        """A hint can only enable the full capture checks, never supply a result."""
        # The group scheduler already observed this request and roster. Its
        # second pass uses different lanes, so a digest of those batches
        # alone would delay capture until the third request. This hint
        # cannot bypass begin(), observation or the full activation key.
        if self.recent is None or scheduled_repeat:
            return True
        now = time.monotonic()
        self.expire(now)
        while self.recent and now - next(iter(self.recent.values())) >= self.lifetime:
            del self.recent[next(iter(self.recent))]
        key = hashlib.sha256(json.dumps(
            [names, batches], ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()).digest()
        if key in self.recent:
            return True
        if len(self.recent) >= min(96, 8 * self.capacity):
            del self.recent[next(iter(self.recent))]
        self.recent[key] = now
        return False

    def expire(self, now):
        if self.sensor and now - next(iter(self.sensor.values()))[0] >= self.lifetime:
            self.sensor.clear()
        if self.steps and now - next(iter(self.steps.values()))[0] >= self.lifetime:
            self.steps.clear()
        while self.entries and now - next(iter(self.entries.values()))[0] >= self.lifetime:
            del self.entries[next(iter(self.entries))]

    def begin(self, model, blocks, names, batches, observed):
        if self.owner() is not model or model.training or len(blocks) != 32:
            raise RuntimeError("Intermediate reuse requires the original frozen decoder")
        self.expire(time.monotonic())
        # The resident never trains or swaps checkpoint files in place. Also
        # invalidate on a replaced block, adapter or tracked in-place update.
        early = blocks[:self.checkpoints[-1] + 1]
        # Use the already inspected, ordered modules. Recursive parameter and
        # buffer lookups here would walk the same large PEFT tree twice more.
        # Also track embeddings/rotary inputs upstream of the first block.
        language = model.get_base_model().model.language_model
        for name in ("embed_tokens", "rotary_emb"):
            upstream = getattr(language, name, None)
            if upstream is not None:
                observed.extend(upstream.modules())
        signature = (tuple(map(id, observed)), tuple(
            (id(module), key, id(x), None if x.is_inference() else x._version, x.device, x.dtype)
            for module in observed for source in (module._parameters, module._buffers) if source
            for key, x in source.items() if x is not None
        ))
        if signature != self.signature:
            self.entries.clear()
            self.steps.clear()
            self.sensor.clear()
            self.signature = signature
        checkpoints = self.checkpoints
        # Never jump past an observed layer. The attribution hook needs the
        # actual output of that layer, not just a matching final prediction.
        watched = {i for i, b in enumerate(early) if b._forward_hooks or b._forward_pre_hooks}
        if self.compact and not watched and (len(names) == 1 or names in (("member", "default"), ("default",) * 3)):
            checkpoints = (30,)
        slot = _LayerPass(self, model, names, batches, checkpoints)
        if any(i - 1 not in checkpoints for i in watched):
            slot.eligible = False
        return slot

    def insert_sensor(self, key, outputs):
        size = sum(x.numel() * x.element_size() for x in outputs)
        used = sum(e[1] for e in self.entries.values()) + sum(e[1] for e in self.steps.values())
        if size > self.max_entry or used + size > self.budget:
            return
        self.sensor.clear()
        self.sensor[key] = (time.monotonic(), size, outputs)

    def _trim_sensor(self):
        if self.sensor and sum(e[1] for table in (self.entries, self.steps, self.sensor)
                               for e in table.values()) > self.budget:
            self.sensor.clear()

    def insert_steps(self, key, outputs):
        size = sum(x.numel() * x.element_size() for x in outputs)
        if size > self.max_entry or size + sum(e[1] for e in self.entries.values()) > self.budget:
            return
        self.steps.clear()
        self.steps[key] = (time.monotonic(), size, outputs)
        self._trim_sensor()

    def insert(self, key, outputs):
        size = sum(x.numel() * x.element_size() for x in outputs)
        if size > min(self.budget, self.max_entry):
            return
        self.entries.pop(key, None)
        while self.entries and (len(self.entries) >= self.capacity or
                                size + sum(entry[1] for entry in self.entries.values()) > self.budget):
            del self.entries[next(iter(self.entries))]
        if self.steps and (size + next(iter(self.steps.values()))[1]
                           + sum(e[1] for e in self.entries.values()) > self.budget):
            self.steps.clear()
        self.entries[key] = (time.monotonic(), size, outputs)
        self._trim_sensor()


class _LayerPass:
    """A joint call has to present all lanes, in order, before the first block."""

    def __init__(self, store, model, names, batches, checkpoints):
        self.store = store
        self.target = model.get_base_model().model
        self.digest = hashlib.sha256(json.dumps(
            [names, batches, checkpoints], ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode())
        self.expected = len(names)
        self.seen = 0
        self.eligible = True
        self.key = self.found = self.candidate = None
        self.table = store.entries
        self.insert = store.insert
        self.checkpoints = checkpoints
        self.fragments = []

    def observe(self, module, args, inputs):
        import torch

        # Match actual tokenized inputs as well as the ordered scoring rows.
        # Non-text features, recurrence and unrecognized kwargs use all 32 layers.
        allowed = {"input_ids", "position_ids", "attention_mask", "return_dict", "use_cache"}
        self.seen += 1
        if (args or self.seen > self.expected or torch.is_grad_enabled() or inputs.get("use_cache")
                or not torch.is_tensor(inputs.get("input_ids"))
                or any(k not in allowed and v is not None for k, v in inputs.items())):
            self.eligible = False
            return
        for k in ("input_ids", "position_ids", "attention_mask"):
            value = inputs.get(k)
            if value is None:
                self.digest.update(b"none")
            elif (torch.is_tensor(value) and value.ndim in (2, 3)
                  and value.dtype in (torch.long, torch.int, torch.bool) and value.numel() <= 65536):
                self.digest.update(str((value.shape, value.dtype, value.device)).encode())
                self.digest.update(value.detach().contiguous().cpu().numpy().tobytes())
            else:
                self.eligible = False
                return

    def passthrough(self, index):
        """Only identity blocks between validated restores are independent of all other lanes."""
        # Block zero validates every lane together. Always rendezvous again
        # when cloning saved inputs, computing attribution or scoring a head.
        return (self.found is not None and 0 < index < self.checkpoints[-1]
                and index not in self.checkpoints and index - 1 not in self.checkpoints)

    def previous(self, index, lanes):
        if index == 0 and self.eligible and self.seen == self.expected:
            self.key = self.digest.digest()
            entries = self.table
            entry = entries.get(self.key)
            if entry is not None:
                # Validate every lane before skipping even the first block.
                saved = entry[2]
                if (len(lanes) != self.expected or len(saved) != self.expected * len(self.checkpoints)
                        or any((h.shape, h.dtype, h.device) != (x.shape, x.dtype, x.device)
                               for h, (x, _) in zip(saved, tuple(lanes) * len(self.checkpoints), strict=True))):
                    del entries[self.key]
                else:
                    self.found = entry[2]
        if self.found is None or index > self.checkpoints[-1] or index - 1 in self.checkpoints:
            return None
        if index not in self.checkpoints:
            return tuple(x for x, _ in lanes)
        if len(self.found) != self.expected * len(self.checkpoints) or len(lanes) != self.expected:
            raise RuntimeError("Incomplete activation checkpoint")
        offset = self.checkpoints.index(index) * self.expected
        restored = self.found[offset:offset + self.expected]
        for (x, _), h in zip(lanes, restored, strict=True):
            if (x.shape, x.dtype, x.device) != (h.shape, h.dtype, h.device):
                raise RuntimeError("Unexpected activation layout")
        return tuple(h.clone() for h in restored)

    def capture(self, index, outputs):
        if index not in self.checkpoints or self.key is None or self.found is not None or not self.eligible:
            return
        size = sum(x.numel() * x.element_size() for x in outputs)
        if (len(outputs) != self.expected
                or len(self.fragments) != self.checkpoints.index(index) * self.expected
                or size * len(self.checkpoints) > min(self.store.max_entry, self.store.budget)):
            self.eligible = False
            self.fragments.clear()
            return
        self.fragments.extend(x.detach().clone() for x in outputs)
        if index == self.checkpoints[-1]:
            self.candidate = tuple(self.fragments)

    def commit(self):
        if self.candidate is not None and self.eligible and self.seen == self.expected:
            self.insert(self.key, self.candidate)


@contextmanager
def _layer_pass(adapters, blocks, roles, batches, observed, *, stage=None):
    store = getattr(adapters, "layer_reuse", None)
    if store is None or observed is None:
        yield None
        return
    slot = store.begin(adapters.model, blocks, roles, batches, observed)
    handle = slot.target.register_forward_pre_hook(slot.observe, with_kwargs=True)
    try:
        yield slot
    finally:
        handle.remove()
    # The enclosing call validates both ordered readouts and every mask
    # before committing anything. An exception discards this candidate.
    if stage is None:
        slot.commit()
    else:
        stage(slot)


def score_title_rows(engine, adapters, rows, score, name, *, scene_steps=False):
    """One frozen decoder pass for an exact registered title. Always run the final block and head."""
    if (name not in ("scene_intent", "default", "purpose") or len(rows) not in (1, 2)
            or (scene_steps and name != "default")):
        raise ValueError("unexpected scene title inputs")
    return _score_exact_rows(engine, adapters, rows, score, name, "steps" if scene_steps else "title")


def score_sensor_row(engine, adapters, row, score):
    """Match a single detail vote, including the freshly selected device state."""
    return _score_exact_rows(engine, adapters, [row], score, "default", "sensor")


def _score_exact_rows(engine, adapters, rows, score, name, slot):
    import torch

    if not _exclusive.acquire(blocking=False):
        raise RuntimeError("concurrent exact row scoring")
    try:
        started = time.perf_counter()
        model = engine.model
        blocks = tuple(model.get_base_model().model.language_model.layers)
        if (model.training or len(blocks) != 32 or adapters.model is not model or adapters.active != name
                or model.active_adapters != [name] or engine.template.truncation_strategy != "raise"
                or not adapters.layer_reuse.compact):
            raise RuntimeError("incompatible exact row model or template")
        observed = []
        roles = _paired_layers(model, blocks, name, name, observed=observed)
        if any(module.active_adapters != [name] for layer in roles for module in layer):
            raise RuntimeError("inconsistent exact row adapters")
        # A listener can depend on any intermediate value. Let it see the original pass.
        if any(m._forward_hooks or m._forward_pre_hooks for m in observed):
            return score(engine, rows)
        owner = threading.current_thread()
        step = 0

        def wrap(i, original):
            @wraps(original)
            def run(x, **kw):
                nonlocal step
                if threading.current_thread() is not owner or torch.is_grad_enabled() or i != step:
                    raise RuntimeError("unexpected exact row decoder order")
                step += 1
                previous = reuse.previous(i, ((x, kw),))
                if previous is not None:
                    return previous[0]
                output = original(x, **kw)
                reuse.capture(i, (output,))
                return output
            return run

        with _layer_pass(adapters, blocks, (name,), (rows,), observed) as reuse:
            if slot == "steps":
                reuse.table, reuse.insert = reuse.store.steps, reuse.store.insert_steps
            elif slot == "sensor":
                reuse.table, reuse.insert = reuse.store.sensor, reuse.store.insert_sensor
            with ExitStack() as stack:
                for i, block in enumerate(blocks):
                    stack.enter_context(_forward(block, wrap(i, block.forward)))
                answers, _ = score(engine, rows)
            if (step != len(blocks) or len(answers) != len(rows) or adapters.active != name
                    or model.active_adapters != [name]):
                raise RuntimeError("incomplete exact row decoder readout")
        return answers, (time.perf_counter() - started) * 1000
    finally:
        _exclusive.release()


def _score_roles(engine, adapters, first_rows, other_rows, score, names, *, scheduled_repeat=False,
                 stage=None):
    import torch

    first_role, second_role = names
    if not _exclusive.acquire(blocking=False):
        raise RuntimeError("concurrent joint scoring")
    try:
        start = time.perf_counter()
        model = engine.model
        blocks = tuple(model.get_base_model().model.language_model.layers)
        if (model.training or len(blocks) != 32 or adapters.model is not model or adapters.active != first_role
                or model.active_adapters != [first_role] or engine.template.truncation_strategy != "raise"):
            raise RuntimeError("incompatible model or template")
        store = getattr(adapters, "layer_reuse", None)
        batches = (first_rows, other_rows)
        capture = store is not None and store.collect(names, batches, scheduled_repeat=scheduled_repeat)
        # A later, matched room request decides whether this first encounter
        # was a group operation. Existing repeats keep normal cache admission.
        if stage is not None and names != ("purpose", "scene_intent"):
            raise ValueError("only a paired purpose ballot can defer capture")
        if capture or store is None:
            stage = None
        observed = [] if capture or stage is not None else None
        roles = _paired_layers(model, blocks, first_role, second_role, observed=observed)

        def direction():
            with _second_readout(torch, adapters, first_role, second_role):
                return score(engine, other_rows)[0]

        with _layer_pass(adapters, blocks, names, batches, observed, stage=stage) as reuse:
            first, second = _interleave(
                torch, blocks, roles, lambda: score(engine, first_rows)[0], direction, timeout=6, names=names,
                gdn_mask=getattr(adapters, "gdn_mask", None),
                paired_prefill=getattr(adapters, "paired_prefill", False), reuse=reuse,
            )
            if (adapters.active != first_role or model.active_adapters != [first_role]
                    or len(first) != len(first_rows) or len(second) != len(other_rows)):
                raise RuntimeError("invalid joint readout")
        return first, second, (time.perf_counter() - start) * 1000
    finally:
        _exclusive.release()


def _check_block(torch, block, roles, lanes, mask, checks):
    """Share the unadapted MLP across three independently padded default forwards."""
    if (not _direct_prefill(block, True) or mask is None
            or any(module.active_adapters != ["default"] for module in roles)):
        raise RuntimeError("unexpected family-check decoder")
    # The original scope/family pair keeps its exact input-projection shapes.
    # The independent last check must still apply its own padding mask.
    linear = hasattr(block, "linear_attn")
    with _gdn_inputs(torch, block, lanes[0], lanes[1], mask, checks, reuse_mask=linear):
        residuals = [x + _attention_only(block, (x, kw)) for x, kw in lanes[:2]]
    third, kw = lanes[2]
    if linear:
        attention = block.linear_attn(hidden_states=block.input_layernorm(third),
                                      cache_params=kw.get("past_key_values"),
                                      attention_mask=kw.get("attention_mask"))
    else:
        attention = _attention_only(block, lanes[2])
    residuals.append(third + attention)
    features = [block.post_attention_layernorm(x).flatten(0, 1) for x in residuals]
    sizes = [x.size(0) for x in features]
    pieces = block.mlp(torch.cat(features).unsqueeze(0)).split(sizes, 1)
    return [x + out.view_as(x) for x, out in zip(residuals, pieces, strict=True)]


def _interleave_check(torch, blocks, roles, mask, calls, *, timeout, reuse=None):
    """Park each Swift caller at its next block. Only one caller runs at a time."""
    stream = torch.cuda.current_stream()
    owner = threading.current_thread()
    requests = [SimpleQueue(), SimpleQueue()]
    replies = [SimpleQueue(), SimpleQueue()]
    parked = [None, None]
    positions = [0, 0, 0]
    results = [None, None]
    errors = []
    checks = []
    completed = 0

    def wait(channel):
        try:
            item = channel.get(timeout=timeout)
        except Empty:
            raise TimeoutError("family check rendezvous expired") from None
        if item is None:
            if errors:
                raise RuntimeError("family check scoring failed") from errors[0]
            raise RuntimeError("family check interrupted")
        return item

    def work(slot):
        try:
            with torch.cuda.stream(stream):
                results[slot] = calls[slot + 1]()
        except BaseException as exc:
            errors.append(exc)
        finally:
            requests[slot].put(None)

    workers = [threading.Thread(target=work, args=(i,), name=name)
               for i, name in enumerate(("lamp-family", "lamp-check"))]

    def layer(index, block):
        @wraps(block.forward)
        def run(x, **kw):
            nonlocal completed
            thread = threading.current_thread()
            if torch.is_grad_enabled() or torch.cuda.current_stream() != stream:
                raise RuntimeError("expected inference on the request stream")
            if thread is not owner and thread not in workers:
                raise RuntimeError("unexpected family check layer")
            slot = 2 if thread is owner else workers.index(thread)
            if positions[slot] != index:
                raise RuntimeError("unexpected family check layer")
            positions[slot] += 1
            if reuse is not None and reuse.passthrough(index):
                return x
            if thread is not owner:
                requests[slot].put((index, x, kw))
                return wait(replies[slot])
            lanes = [(x, kw)]
            for slot, worker in enumerate(workers):
                if index == 0:
                    worker.start()
                else:
                    replies[slot].put(parked[slot])
                number, hidden, params = wait(requests[slot])
                if number != index:
                    raise RuntimeError("family check layer order changed")
                lanes.append((hidden, params))
            hidden = reuse.previous(index, lanes) if reuse is not None else None
            if hidden is None:
                hidden = _check_block(torch, block, roles[index], lanes, mask, checks)
                if reuse is not None:
                    reuse.capture(index, hidden)
            scoped, parked[0], parked[1] = hidden
            completed = index + 1
            if completed == len(blocks):
                # Each readout runs while the other two callers are parked.
                for slot in (1, 0):
                    replies[slot].put(parked[slot])
                    workers[slot].join(timeout)
                    if workers[slot].is_alive():
                        raise TimeoutError("family check readout expired")
                    if errors:
                        raise RuntimeError("family check readout failed") from errors[0]
            return scoped

        return run

    with ExitStack() as stack:
        for index, block in enumerate(blocks):
            stack.enter_context(_forward(block, layer(index, block)))
        try:
            first = calls[0]()
        finally:
            for reply in replies:
                reply.put(None)
            for worker in workers:
                if worker.ident is not None:
                    worker.join()
        if errors or completed != len(blocks) or any(r is None for r in results):
            raise RuntimeError("incomplete family check")
        _verify_inputs(torch, checks)
        return first, *results


def _score_checked_scope(scorer, rows, score):
    import torch

    if not _exclusive.acquire(blocking=False):
        raise RuntimeError("concurrent joint scoring")
    try:
        started = time.perf_counter()
        engine, adapters = scorer.engine, scorer.room_adapters
        model = engine.model
        blocks = tuple(model.get_base_model().model.language_model.layers)
        if (len(rows) != 4 or model.training or len(blocks) != 32 or adapters.model is not model
                or adapters.active != "default" or model.active_adapters != ["default"]
                or not adapters.paired_prefill or engine.template.truncation_strategy != "raise"):
            raise RuntimeError("incompatible family check model or template")
        store = getattr(adapters, "layer_reuse", None)
        names = ("default",) * 3
        batches = (rows[:1], rows[1:3], rows[3:])
        # This three-lane pass is only selected on a repeated full-group review.
        capture = store is not None and store.collect(names, batches, scheduled_repeat=True)
        observed = [] if capture else None
        roles = _paired_layers(model, blocks, "default", "default", observed=observed)
        calls = [lambda batch=batch: score(engine, batch)[0] for batch in (rows[:1], rows[1:3], rows[3:])]
        with _layer_pass(adapters, blocks, names, batches, observed) as reuse:
            scores = _interleave_check(torch, blocks, roles, adapters.gdn_mask, calls, timeout=6, reuse=reuse)
            if (adapters.active != "default" or model.active_adapters != ["default"]
                    or [len(s) for s in scores] != [1, 2, 1]):
                raise RuntimeError("invalid family check readout")
        return [item for batch in scores for item in batch], (time.perf_counter() - started) * 1000
    finally:
        _exclusive.release()

"""Request-local comparison of two lamp task projections. No dispatch or enrollment."""

from home_named_lamp_power import compare_with_fallback


def load_bundle(paths, digests, reserved):
    """Bind the scope head and one complete set of task views per layer."""
    from home_action_completeness import load_task_views
    from home_named_lamp_power import load_named

    if (len(paths or ()) != 10 or len(digests or ()) != 10 or len(set(digests)) != 10
            or not set(digests).isdisjoint(reserved)):
        raise ValueError("Expected ten distinct named lamp projections")
    scope = load_named(paths[0], digests[0])
    early, middle, final = (load_task_views(paths[i:i + 3], digests[i:i + 3]) for i in (1, 4, 7))
    return scope, final, (early, middle)


def load_attribution(paths, digests, reserved):
    """Pin the speech context and corresponding task views in the same feature order."""
    from home_action_completeness import load_task_views

    if (len(paths or ()) != 18 or len(digests or ()) != 18 or len(set(digests)) != 18
            or not set(digests).isdisjoint(reserved)):
        raise ValueError("Expected eighteen distinct attribution projections")
    groups = tuple(load_task_views(paths[i:i+3], digests[i:i+3]) for i in range(0, 18, 3))
    return groups[:3], groups[3:]


def attribution_context(layers, classifiers):
    """Vote on the context of the request, never on whether an action is allowed."""
    from home_power_speech_probe import flags_reported, margins

    if len(layers) != 3 or len(classifiers) != 3:
        raise ValueError("Incomplete attribution layers")
    votes = [flags_reported(margins(x, model)) for x, model in zip(layers, classifiers, strict=True)]
    return sum(votes) >= 2


class NamedLampReview:
    """Use the paired projection only for the exact corroborated request and plan."""

    def __init__(self, text, room, heads, paired, layer_tasks=None, attribution=None, *, original_tasks=None):
        self.text = text
        self.room = room
        self.heads = heads
        self.paired = paired
        self.original_tasks = original_tasks
        if layer_tasks is not None and (not isinstance(layer_tasks, tuple) or len(layer_tasks) != 2
                                        or any(model is None for model in layer_tasks)):
            raise ValueError("Expected task projections for layers 16 and 24")
        if attribution is not None and (layer_tasks is None or len(attribution) != 2
                                        or any(len(group) != 3 for group in attribution)):
            raise ValueError("Attribution requires all task layers")
        self.attribution = attribution
        self.attributed = False
        self.layer_tasks = layer_tasks
        self.layers = []
        self.expected = None
        self.used = False
        self.vote = None
        self.agreed = False
        self.applied = False

    def _role_supported(self):
        """Keep the full selector unless both task reviews support a single step."""
        from home_action_completeness import reject_one_step

        if self.original_tasks is None or self.layer_tasks is None or len(self.layers) != 3:
            return False
        return not any(reject_one_step(self.layers[-1], views) for views in (self.original_tasks, self.paired))

    def select(self, original, text, room, choose, **options):
        from home_lamp_layer_review import review_layers

        if self.used or room is not self.room or text != self.text:
            raise ValueError("Expected one selection for this observation")
        self.used = True
        self.vote = review_layers(self.layers, self.heads)
        if self.attribution is not None:
            classifiers, tasks = self.attribution
            self.attributed = attribution_context(self.layers, classifiers)
            if self.attributed:
                self.layer_tasks = tasks[:2]
                self.paired = tasks[2]
        fallback = False

        def prior():
            nonlocal fallback
            fallback = True
            return original(text, room, choose, **options)

        plan = compare_with_fallback(text, room, options.get("panel_purpose"), self.vote,
                                     options.get("member_batch"), prior, role_review=self._role_supported)
        if not fallback:
            self.expected = (plan["target"], plan["action"], room["observed_at"])
            self.agreed = True
        return plan

    def task_views(self, advice, original):
        expected, self.expected = self.expected, None
        if (expected is not None and advice.get("mode") == "advice" and advice.get("executed") is False
                and not advice.get("members") and not advice.get("room_contact")
                and (advice.get("target"), advice.get("action"), advice.get("observed_at")) == expected):
            self.applied = True
            return self.paired
        return original

    def check_support(self, advice):
        """Earlier layers can withhold a named proposal, including one from the default route."""
        if (self.layer_tasks is None or advice.get("action") not in ("turn_on", "turn_off")
                or advice.get("members") or advice.get("target") in ("group", None)):
            return advice
        from home_action_completeness import review_lamp_advice
        from home_lamp_name_context import selected_name

        if (not self.used or advice.get("observed_at") != self.room["observed_at"]
                or len(self.layers) != 3 or advice.get("executed") is not False
                or advice.get("mode") != "advice"):
            raise ValueError("Expected a proposal with matching layer captures")
        if not selected_name(self.text, advice["target"], self.room["devices"]):
            return advice
        for rep, task in zip(self.layers[:2], self.layer_tasks, strict=True):
            checked = review_lamp_advice(advice, [rep], task)
            if checked["action"] == "clarify":
                return checked
        return advice

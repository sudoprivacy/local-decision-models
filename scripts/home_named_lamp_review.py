"""Request-local comparison of two lamp task projections. No dispatch or enrollment."""

from home_named_lamp_power import compare_with_fallback


class NamedLampReview:
    """Use the paired projection only for the exact corroborated request and plan."""

    def __init__(self, text, room, heads, paired):
        self.text = text
        self.room = room
        self.heads = heads
        self.paired = paired
        self.layers = []
        self.expected = None
        self.used = False
        self.vote = None
        self.agreed = False
        self.applied = False

    def select(self, original, text, room, choose, **options):
        from home_lamp_layer_review import review_layers

        if self.used or room is not self.room or text != self.text:
            raise ValueError("Expected one selection for this observation")
        self.used = True
        self.vote = review_layers(self.layers, self.heads)
        fallback = False

        def prior():
            nonlocal fallback
            fallback = True
            return original(text, room, choose, **options)

        plan = compare_with_fallback(text, room, options.get("panel_purpose"), self.vote,
                                     options.get("member_batch"), prior)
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

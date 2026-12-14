"""Record a local provider's consumed model decisions without forcing speculative votes.

Use only on a fresh, private diagnostic provider class before it handles its
first request. Keys, state, user text and candidate probabilities are omitted.
A selected device label is still private, so the destination must stay outside Git.
"""

from functools import wraps


def instrument(provider_class, record):
    choose = provider_class.choose
    option_votes = provider_class.option_votes

    @wraps(choose)
    def traced_choice(self, state, question, actions, **kwargs):
        answer, elapsed = choose(self, state, question, actions, **kwargs)
        record(question["question"], "purpose" if kwargs.get("purpose") else "default", answer)
        return answer, elapsed

    @wraps(option_votes)
    def traced_batch(self, specs, role):
        specs = tuple(specs)
        values, elapsed = option_votes(self, specs, role)

        def consumed():
            for (_, question, _), value in zip(specs, values, strict=True):
                record(question, role, value)
                yield value

        return consumed(), elapsed

    provider_class.choose = traced_choice
    provider_class.option_votes = traced_batch

"""Two separately fitted vetoes for a mixed-device contact in the local lab."""

import home_base_effect_pair as effects
from home_base_prepare import encoded, sha
from home_base_room_service import session_key

VERSION = "home.mixed.direction.review.v1"


def bind(kit, checkpoints):
    """Bind both restored artifacts and their order to the input review kit."""
    if type(checkpoints) is not tuple or len(checkpoints) != 2:
        raise ValueError("direction_models_required")
    # Check the frozen parent identity. The original reviewers are still used
    # by the parent. These two independent checks are an extra veto only.
    session_key(kit, kit)
    effects.build(checkpoints)
    first, second = (effects._restore(spec) for spec in checkpoints)
    pin = sha(encoded([VERSION, kit, [(item.design, item.digest) for item in checkpoints]]))

    def vote(room, text):
        row = effects.guard.spans.encode(room, text)
        return first.predict([row])[0], second.predict([row])[0]

    return pin, vote

"""Serve the separately trained lamp reviewer on a serial room engine's frozen backbone."""
from contextlib import contextmanager
from copy import copy

from home_resident_group_review import validate_inventory, validate_result


ROLE = "lamp_review"


@contextmanager
def reviewing(adapters):
    """The caller must own the serial engine. Never share the primary decision head."""
    active = adapters.active
    model = adapters.model
    if active is None or model.active_adapters != [active] or active == ROLE:
        raise ValueError("Expected one active room adapter")
    adapters.active = None
    try:
        model.set_adapter(ROLE)
        if model.active_adapters != [ROLE]:
            raise ValueError("Failed to select the independent review adapter")
        yield
    finally:
        adapters.select(active)
        if model.active_adapters != [active]:
            adapters.active = None
            raise ValueError("Failed to restore the original room adapter")


def shared_review(engine, adapters, manifest, weights, expected):
    """Each review encodes the original words with both orders and a distinct LoRA."""
    from safetensors.torch import load_file
    from family_context import with_family_context
    from home_joint_choice_readout import enable_joint_choice_readout
    from home_joint_swift_plugin import JointEngine, JointHead
    from home_trained_group_review import checked_checkpoint
    from score_power_polarity import score_polarity_group

    adapter = checked_checkpoint(manifest, weights, expected)
    model = engine.model
    if adapters is None or model is not adapters.model or ROLE in model.peft_config:
        raise ValueError("A separate review role requires the original room model")
    readout = load_file(str(weights), device="cuda")
    reviewer = copy(engine)
    reviewer.template = JointEngine._get_template(reviewer, engine.processor)
    reviewer.template_type = reviewer.template.template_meta.template_type
    reviewer.template.max_length = engine.template.max_length
    reviewer.template.truncation_strategy = "raise"
    reviewer.max_batch_size = 2
    head = JointHead.from_tokenizer(reviewer.template.tokenizer, config=model.config)
    if not head.load_pretrained(str(adapter)):
        raise ValueError("Missing lamp review head")
    head.to(model.device).eval()
    model.load_adapter(str(adapter), adapter_name=ROLE, is_trainable=False)
    model.eval()
    enable_joint_choice_readout(model, review_head=head, review_role=ROLE)

    def review(text, frame):
        validate_inventory(frame)
        with reviewing(adapters):
            result, batches = score_polarity_group(
                reviewer, head, readout, frame, text, context=with_family_context,
            )
        if batches != [2]:
            raise ValueError("Expected both lamp orders in a single model batch")
        return validate_result(result["fitted"], frame)

    return review

"""Paired lamp-role inference on the serial residential engine. No device transport."""
from contextlib import contextmanager
from copy import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

from lamp_reference_partitions import ordered_questions, score_views

ROLE = "lamp_partition"
SHARED = "lamp_shared_roster"
NAMED = "lamp_named_sets"


def ballot_role(questions, has_shared_role, has_named_role=False):
    """Route by the number of target sets in the ballot, never by an action word."""
    if len(questions) != 2:
        raise ValueError("Two inventory views required")
    counts = [len(view["questions"]) for view in questions]
    if counts[0] < 2 or counts[0] != counts[1]:
        raise ValueError("Inconsistent lamp ballot sizes")
    if has_named_role and counts[0] >= 4:
        return NAMED
    return SHARED if has_shared_role and counts[0] == 2 else ROLE


@contextmanager
def reviewing(adapters, role=ROLE):
    """Restore both the original PEFT role and its scoring head on failure."""
    active = adapters.active
    model = adapters.model
    review_roles = (ROLE, SHARED, NAMED)
    if active is None or model.active_adapters != [active] or active in review_roles or role not in review_roles:
        raise ValueError("Expected one active room adapter")
    adapters.active = None
    try:
        model.set_adapter(role)
        if model.active_adapters != [role]:
            raise ValueError("Failed to select the lamp partition adapter")
        yield
    finally:
        adapters.select(active)
        if model.active_adapters != [active]:
            adapters.active = None
            raise ValueError("Failed to restore the original room adapter")


def checked_checkpoint(manifest, expected):
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected lamp partition manifest")
    meta = json.loads(data)
    adapter = (manifest.parent / meta["checkpoint"]).resolve(strict=True)
    if not adapter.is_relative_to(manifest.parent.resolve()):
        raise ValueError("Checkpoint outside registered run")
    files = {"adapter_model.safetensors", "adapter_config.json", "scoring_head.safetensors", "scoring_head.json"}
    if set(meta["candidate"]) != files:
        raise ValueError("Missing lamp partition artifact")
    for name, digest in meta["candidate"].items():
        path = (adapter / name).resolve(strict=True)
        if path.parent != adapter:
            raise ValueError("Artifact outside registered checkpoint")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Lamp partition artifact mismatch")
    return adapter


def group_members(text, names, infer):
    """Preserve all groups. Never collapse a mixed plan to a single direction."""
    unknown = ["unclear"] * len(names)
    if not 2 <= len(names) <= 13:
        return unknown, 0
    try:
        questions = ordered_questions(text, names, "name")
    except ValueError:
        return unknown, 0
    start = perf_counter()
    answers = infer(questions)
    vote = score_views(text, names, answers)
    elapsed = round((perf_counter() - start) * 1000)
    plan = vote["stable"]
    if not plan or len(plan.replace(".", "")) < 2 or len(set(plan) - {"."}) != 1:
        return unknown, elapsed
    actions = {"+": "turn_on", "-": "turn_off", ".": "preserve"}
    return [actions[symbol] for symbol in plan], elapsed


def load_partition_role(engine, adapters, manifest, expected, *, shared_manifest=None, shared_digest=None,
                        named_manifest=None, named_digest=None):
    checkpoint = checked_checkpoint(Path(manifest), expected)
    if (shared_manifest is None) != (shared_digest is None):
        raise ValueError("Incomplete shared roster binding")
    checkpoints = {ROLE: checkpoint}
    if shared_manifest is not None:
        checkpoints[SHARED] = checked_checkpoint(Path(shared_manifest), shared_digest)
    if (named_manifest is None) != (named_digest is None):
        raise ValueError("Incomplete named set binding")
    if named_manifest is not None:
        checkpoints[NAMED] = checked_checkpoint(Path(named_manifest), named_digest)
    run = _review_engine(engine, adapters, checkpoints)

    def infer(questions):
        return run(questions, ballot_role(questions, SHARED in checkpoints, NAMED in checkpoints))

    return infer


def load_plan_contrast(engine, adapters, parent, candidate):
    """Offline paired evaluation only. Each arm requires a separately pinned manifest."""
    paths = {role: checked_checkpoint(Path(manifest), expected)
             for role, (manifest, expected) in ((ROLE, parent), (NAMED, candidate))}
    if paths[ROLE] == paths[NAMED]:
        raise ValueError("Contrast requires distinct checkpoints")
    run = _review_engine(engine, adapters, paths)

    def compare(questions, *, trained):
        if type(trained) is not bool or len(questions) != 2:
            raise ValueError("Expected a comparison arm and two inventory orders")
        return run(questions, NAMED if trained else ROLE)

    return compare


def _review_engine(engine, adapters, checkpoints):
    from home_joint_choice_readout import enable_joint_choice_readout
    from home_joint_swift_plugin import JointEngine, JointHead
    from swift.infer_engine import RequestConfig

    model = engine.model
    if adapters is None or model is not adapters.model or set(checkpoints).intersection(model.peft_config):
        raise ValueError("Expected the original serial room engine")
    reviewer = copy(engine)
    reviewer.template = JointEngine._get_template(reviewer, engine.processor)
    reviewer.template_type = reviewer.template.template_meta.template_type
    reviewer.template.max_length = engine.template.max_length
    reviewer.template.truncation_strategy = "raise"
    reviewer.max_batch_size = 2
    heads = {}
    for name, path in checkpoints.items():
        head = JointHead.from_tokenizer(reviewer.template.tokenizer, config=model.config)
        if not head.load_pretrained(str(path)):
            raise ValueError("Missing lamp partition scoring head")
        heads[name] = head.to(model.device).eval()
        model.load_adapter(str(path), adapter_name=name, is_trainable=False)
    model.eval()
    enable_joint_choice_readout(model, review_head=heads.pop(ROLE), review_role=ROLE, additional_heads=heads)

    def infer(questions, role):
        if role not in checkpoints:
            raise ValueError("Unregistered review role")
        with reviewing(adapters, role):
            replies = reviewer.infer(questions, RequestConfig(stream=False), use_tqdm=False)
            contents = []
            for reply in replies:
                if isinstance(reply, Exception):
                    raise reply
                contents.append(reply.choices[0].message.content)
            return contents

    return infer

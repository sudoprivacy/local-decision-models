"""Run an offline, three-question decision probe on an already verified local model.

The caller owns a dedicated, idle model and independently pins its weights and
tokenizer. The private capture contains features. Only preview returns a plan.
Neither entry point opens a connection to a gateway or an external provider.
"""

import base64
import hashlib
import sys
from time import monotonic_ns

import home_base_native_replay as replay
import home_base_pair_edit_review as review
import home_base_pair_parallel as pair
import torch


def _candidates(tokenizer):
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in pair.LETTERS]
    if any(len(x) != 1 or type(x[0]) is not int or x[0] < 0 for x in ids):
        raise ValueError("invalid_answer_token")
    result = [x[0] for x in ids]
    if len(set(result)) != len(result):
        raise ValueError("ambiguous_answer_tokens")
    return result


def _prompts(tokenizer, questions):
    if tokenizer.padding_side != "left":
        raise ValueError("expected_left_padding")
    result = []
    for q in questions:
        prompt = tokenizer.apply_chat_template(
            q, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if not prompt.endswith("<think>\n\n</think>\n\n") or prompt.count("<|im_start|>") != 3:
            raise ValueError("unexpected_chat_template")
        result.append(prompt)
    batch = tokenizer(result, return_tensors="pt", add_special_tokens=False, padding=True)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    if (
        ids.ndim != 2
        or ids.size(0) != 3
        or not 1 <= ids.size(1) <= 2048
        or ids.shape != mask.shape
        or not ((mask == 0) | (mask == 1)).all()
        or not mask[:, -1].all()
        or (mask[:, 1:] < mask[:, :-1]).any()
    ):
        raise ValueError("invalid_prompt_batch")
    return ids, mask


@torch.inference_mode()
def capture(model, tokenizer, room, text, *, width):
    """Internal training/replay fixture. Do not expose the returned row in UX or APIs."""
    if (
        type(width) is not int
        or not 1 <= width <= replay.learned.linear.MAX_WIDTH
        or sys.byteorder != "little"
        or not isinstance(model, torch.nn.Module)
        or model.training
    ):
        raise ValueError("invalid_local_model")
    questions = pair.questions(room, text, shifted=False)
    choices = _candidates(tokenizer)
    start = monotonic_ns()
    ids, mask = _prompts(tokenizer, questions)
    lengths = mask.sum(-1).tolist()
    device = model.get_input_embeddings().weight.device
    head = model.lm_head
    observations = []

    def record(module, args):
        if module is not head or observations or len(args) != 1 or args[0].shape != (3, 1, width):
            raise ValueError("unexpected_readout_layout")
        observations.append(args[0][:, 0, :].detach().clone())

    hook = head.register_forward_pre_hook(record)
    try:
        result = model(
            input_ids=ids.to(device),
            attention_mask=mask.to(device),
            use_cache=False,
            logits_to_keep=1,
            return_dict=True,
        )
    finally:
        hook.remove()
    logits = result.logits
    if (
        len(observations) != 1
        or logits.ndim != 3
        or logits.shape[:2] != (3, 1)
        or logits.size(2) <= max(choices)
    ):
        raise ValueError("missing_native_output")
    p = logits[:, -1].float().softmax(-1)
    values = torch.cat((p[:, choices], p.amax(-1, keepdim=True)), dim=1).tolist()
    ms = round((monotonic_ns() - start) / 1_000_000)
    data = observations[0].to(device="cpu", dtype=torch.bfloat16).contiguous()
    raw = data.view(torch.uint8).numpy().tobytes()
    row = dict(
        size=width,
        readout=base64.b64encode(raw).decode("ascii"),
        digest=hashlib.sha256(raw).hexdigest(),
        scores=[
            dict(input=pair.letter.binding(q), p=v[:-1], peak=v[-1], ms=ms, tokens=n)
            for q, v, n in zip(questions, values, lengths, strict=True)
        ],
    )
    replay.checked(room, text, row, width=width)
    return row


def preview(model, tokenizer, reviewer, room, text, *, contract, presence_contract, registered_rooms=()):
    """Keep private readouts in memory. Only return the bound, non-executable proposal."""
    if type(reviewer) is not review.SelectiveReviewer:
        raise ValueError("expected_selective_reviewer")
    heads = reviewer.reviewer.model
    if (
        replay.learned._pin(contract) != heads.contract
        or replay.learned._pin(presence_contract) != reviewer.presence.contract
    ):
        raise ValueError("wrong_native_contract")
    row = capture(model, tokenizer, room, text, width=heads.scope.center.numel())
    return reviewer.preview(
        room,
        text,
        row,
        contract=contract,
        presence_contract=presence_contract,
        registered_rooms=registered_rooms,
    )

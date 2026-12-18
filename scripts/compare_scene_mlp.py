"""Offline experiment: coalesce equal causal prefixes only inside a tokenwise MLP.

Do not retain tokens across batches. The measured model still evaluates every
attention row, option and physical scene member. An optimizer that alters a
decision is not interchangeable with the unmodified scoring model.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Plan:
    size: int
    length: int
    cuts: tuple[tuple[int, int], ...]  # Earlier source row and equal prefix per input.

    @property
    def saved(self):
        return sum(k for _, k in self.cuts)


def plan_for(ids, masks, *, minimum=32):
    """Use rows that start identically including padding, never a shared substring."""
    if type(minimum) is not int or minimum <= 0:
        raise ValueError("Expected a positive prefix size")
    if (not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64)
            or not 2 <= len(ids) <= 4 or not minimum < ids.shape[1] <= 2048):
        return None
    if masks is not None:
        if not isinstance(masks, torch.Tensor) or masks.shape != ids.shape or masks.device != ids.device:
            return None
        keys = torch.stack((ids, masks), -1).tolist()
    else:
        keys = ids.tolist()
    cuts = []
    for i, row in enumerate(keys):
        source, best = i, 0
        for prev in range(i):
            # Keep each last token, even on exact duplicate requests.
            match = next((j for j, (x, y) in enumerate(zip(row, keys[prev], strict=True)) if x != y), len(row))
            match = min(match, len(row) - 1)
            if match >= minimum and match > best:
                source, best = prev, match
        cuts.append((source, best))
    result = Plan(len(cuts), len(keys[0]), tuple(cuts))
    return result if result.saved else None


def coalesced(original, hidden, plan, *, verify):
    """Check the proposed inputs at each layer and decline a mismatching batch."""
    if (not plan or torch.is_grad_enabled() or hidden.ndim != 3
            or hidden.shape[:2] != (plan.size, plan.length)):
        return original(hidden)
    if verify and not all(torch.equal(hidden[src, :n], hidden[i, :n])
                          for i, (src, n) in enumerate(plan.cuts) if n):
        return original(hidden)
    tails = torch.cat([hidden[i, n:] for i, (_, n) in enumerate(plan.cuts)], dim=0)
    outputs = original(tails.unsqueeze(0))[0]
    rows = []
    start = 0
    for src, n in plan.cuts:
        end = start + plan.length - n
        tail = outputs[start:end]
        rows.append(torch.cat([rows[src][:n], tail], dim=0) if n else tail)
        start = end
    return torch.stack(rows)

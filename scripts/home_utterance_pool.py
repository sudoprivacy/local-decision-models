"""Frozen-purpose probe: locate the employee content independent of the decision suffix."""
import json


def span(tokenizer, ids, raw):
    """Use verified character offsets from a round-trip through this checkpoint's tokenizer."""
    if not isinstance(raw, str) or not raw or not ids:
        raise ValueError("Missing raw turn")
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    serialized = json.dumps({"员工原话": raw}, ensure_ascii=False)
    if text.count(serialized) != 1:
        raise ValueError("No unique original utterance frame")
    start = text.index(serialized) + len('{"员工原话": "')
    end = text.index(serialized) + len(serialized) - 2
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    bounds = encoded["offset_mapping"]
    if encoded["input_ids"] != ids or len(bounds) != len(ids):
        raise ValueError("Retokenization mismatch")
    content = [i for i, (left, right) in enumerate(bounds) if left < end and right > start]
    if not content or bounds[content[0]][0] > start or bounds[content[-1]][1] < end:
        raise ValueError("Incomplete original utterance")
    return content[0], content[-1] + 1


def pool(hidden, bounds):
    """One forward pass, four predeclared views, only the utterance varies between probes."""
    import torch

    start, end = bounds
    if hidden.ndim != 3 or hidden.shape[0] != 1 or not 0 <= start < end <= hidden.shape[1]:
        raise ValueError("Unexpected hidden state shape or span")
    utterance = hidden[0, start:end].float()
    mean = torch.nn.functional.normalize(utterance, dim=-1).mean(dim=0)
    return torch.stack((hidden[0, -1].float(), utterance[-1], mean, utterance.mean(dim=0))).detach().cpu().numpy().copy()


def independent_cases():
    for name in ("嵌入灯", "餐边柜的灯", "台球桌球灯", "壁画上方的小灯", "走道射灯", "书桌前那条灯带"):
        for label, verb, short in (("on", "打开", "开"), ("off", "关闭", "关")):
            part = f"{name}维持原状，剩下的请你帮忙{verb}"
            for text in (f"你按这个做，{part}", f"别去碰{name}就行，别的全给我{short}喽",
                         f"其他的赶紧{short}了，单留下{name}", f"刚才说先别管，我变主意了，{part}"):
                yield label, text
            for text in (f"我没吩咐你{part}，就这样放着吧", f"谁说要{part}？哪盏都先别弄",
                         f"我说错了，{part}这句作废", f"别再{short}了，所有灯都先放那儿，包括{name}"):
                yield "hold", text
            for text in (f"等周末再{part}", f"如果说‘{part}’，这条指令管用吗"):
                yield "other", text

"""Offline short named-lamp scope study. No user records, dispatch or production hooks."""

from home_family_review_cases import assert_disjoint, normalized
from home_named_lamp_power import FIT, TEST, examples, split
from home_named_lamp_review import unanimous_named

TRAIN_LAMPS = ("壁灯", "吊灯", "小夜灯", "壁洗灯2", "灯槽3", "展示灯4")
CHECK_LAMPS = ("台灯", "顶灯", "落地灯2", "轨道灯3")

# Contrast the same name and verb in commands, quotations and other scopes.
# Different names in the two partitions include both numbered and plain fixtures.
TRAIN = {
    "named": ("{v}{}", "{s}{}", "{}{v}", "{}{s}", "请{v}{}", "把{}{v}"),
    "rest": ("除{}都{v}", "{}除外都{s}"),
    "room": ("全屋含{}都{v}", "{}也算，所有灯{s}"),
    "hold": ("别{s}{}", "{}没{v}吗", "{}怎么{s}", "等会{v}{}", "{v}{}？只是问问",
             "{}先别{s}", "{v}{}和走廊灯", "{}{v}后拉帘", "{}定时{s}", "他说{v}{}"),
}
CHECK = {
    "named": ("{v}{}", "{}{v}", "{s}{}", "{}{s}", "{}给我{v}", "{s}一下{}"),
    "rest": ("别管{}其余{s}", "除{}之外都{v}"),
    "room": ("每盏都{s}，含{}", "{}一起，全屋{v}"),
    "hold": ("先不要{s}{}", "{}{v}没", "怎么{v}{}", "明早{s}{}", "只是在说{v}{}",
             "{}不用{v}", "{v}{}和餐灯", "{s}{}并开门", "预约{}{v}", "解释下{v}{}"),
}


def partitions():
    """Keep prior training and test rows in their original order."""
    original, held = split()
    if set(TRAIN_LAMPS + FIT) & set(CHECK_LAMPS + TEST):
        raise ValueError("shared fixture")
    extra = list(examples(TRAIN_LAMPS, TRAIN))
    short = list(examples(CHECK_LAMPS, CHECK))
    assert_disjoint(original + extra, held + short)
    texts = [normalized(raw) for _, _, raw in held + short]
    if len(set(texts)) != len(texts):
        raise ValueError("duplicate check phrase")
    return original, extra, held, short


def feature_order():
    """Hash the ordered synthetic rows, including the two test partitions."""
    import hashlib
    import json

    payload = json.dumps(partitions(), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_features(path, digest, order):
    import hashlib

    import numpy as np

    shape = (sum(map(len, partitions())), 3, 3, 4096)
    if order != feature_order() or path.stat().st_size != 4 * int(np.prod(shape)):
        raise ValueError("unexpected feature layout")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("unexpected feature digest")
        f.seek(0)
        data = np.fromfile(f, dtype="<f4").reshape(shape)
    if not np.isfinite(data).all():
        raise ValueError("non-finite feature")
    return data


def compare(labels, original, candidate):
    """Count added named votes and losses separately, even if total accuracy rises."""
    size = len(labels)
    if not size or len(original) != size or len(candidate) != size:
        raise ValueError("incomplete vote set")
    named = {"named/on", "named/off"}
    expected = [s + "/" + d for s, d, _ in labels]
    report = {}
    for key, votes in (("reference", original), ("augmented", candidate)):
        report[key] = {
            "rows": size,
            "correct": sum(v == want for v, want in zip(votes, expected, strict=True)),
            "named_expected": sum(want in named for want in expected),
            "named_correct": sum(v in named and v == want for v, want in zip(votes, expected, strict=True)),
            "wrong_named": sum(v in named and v != want for v, want in zip(votes, expected, strict=True)),
        }
    report["new_wrong_named"] = sum(
        b in named and b != want and b != a for want, a, b in zip(expected, original, candidate, strict=True)
    )
    report["lost_correct"] = sum(
        a == want and b != want for want, a, b in zip(expected, original, candidate, strict=True)
    )
    return report


def study(features, reference, output):
    """Refit only the existing scope projections. All plans still require independent review."""
    from home_lamp_layer_review import review_layers
    from home_lamp_layer_training import save_review
    from home_named_lamp_power import fit_named, load_named

    original, extra, held, short = partitions()
    train = original + extra
    n = len(train)
    if features.shape != (n + len(held) + len(short), 3, 3, 4096):
        raise ValueError("incomplete feature set")

    model = fit_named(features[:n], [(s, d) for s, d, _ in train])
    digest = save_review(output, model)
    fitted = load_named(output, digest)
    report = {"train": n, "digest": digest}
    for key, rows in (("original_check", held), ("short_check", short)):
        x = features[n:n + len(rows)]
        report[key] = compare(rows, [review_layers(row, reference) for row in x],
                              [review_layers(row, fitted) for row in x])
        n += len(rows)
    return report


def supplement(existing, layers, auxiliary, *, strict=True):
    """Offline proposal only. Do not replace a vote for hold, group or any other scope."""
    from home_lamp_layer_review import review_layers

    if existing is not None:
        return existing
    if strict:
        return unanimous_named(layers, auxiliary)
    vote = review_layers(layers, auxiliary)
    return vote if vote in ("named/on", "named/off") else None


def supplement_checks(features, reference, auxiliary, *, strict=True):
    from home_lamp_layer_review import review_layers

    original, extra, held, short = partitions()
    offset = len(original) + len(extra)
    if features.shape != (offset + len(held) + len(short), 3, 3, 4096):
        raise ValueError("incomplete feature set")
    reports = {}
    for key, rows in (("original_check", held), ("short_check", short)):
        x = features[offset:offset + len(rows)]
        initial = [review_layers(row, reference) for row in x]
        proposed = [supplement(v, row, auxiliary, strict=strict) for v, row in zip(initial, x, strict=True)]
        reports[key] = compare(rows, initial, proposed)
        offset += len(rows)
    return reports

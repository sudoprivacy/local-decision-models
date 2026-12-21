"""Offline contrasts for numbered fixture power requests. No device or serving hooks."""

import hashlib
import json

from home_family_review_cases import assert_disjoint, normalized
from home_named_lamp_power import examples, fit_named, load_named
from home_short_named_study import compare, partitions, supplement

TRAIN = ("镜灯", "灯箱", "灯条", "光带", "底灯", "线灯")
CHECK = ("吊球灯", "灯槽灯", "边灯", "导光条")
FIT_CASES = {
    "named": ("{s}{}", "{v}{}", "{}{s}", "{}{v}", "{l}{}", "请{s}{}", "{s}下{}", "{}马上{s}"),
    "rest": ("除{}以外都{s}", "{}不要动，剩下的{v}"),
    "room": ("{}和其他灯都{s}", "所有灯都{v}，算上{}"),
    "hold": ("晚点{s}{}", "{}等下{s}", "刚才{s}{}了吗", "怎么{s}{}", "没让你{v}{}",
             "{}先别{s}", "{s}{}和门头灯", "周五{v}{}", "请{s}{}并拉帘", "{s}{}的定时", "听说他要{s}{}",
             "{s}{}这句话怎么翻译"),
}
CHECK_CASES = {
    "named": ("{s}{}", "{v}{}", "{}{s}", "{}{v}", "麻烦{s}{}", "{}给我{s}下", "{l}{}吧", "{}现在{v}"),
    "rest": ("{}除外，全{s}吧", "其它灯{v}，{}保持"),
    "room": ("{}也包括，整屋{v}", "每个都{s}，包括{}"),
    "hold": ("明年{s}{}", "半个小时再{s}{}", "{}{s}着没", "{s}{}的方法", "别去{v}{}",
             "{}暂时不要{s}", "玄关和{}都{s}", "到周末再{v}{}", "{s}{}再把风扇开起来",
             "{s}{}的记忆", "有人提过要{s}{}", "用英语怎么说{s}{}"),
}


def numbered_sets():
    if set(map(normalized, TRAIN)) & set(map(normalized, CHECK)):
        raise ValueError("overlap across families")
    fitting = list(examples([f"{f}{i}" for f in TRAIN for i in (1, 2)], FIT_CASES))
    checking = list(examples([f"{f}{i}" for f in CHECK for i in (1, 2, 3)], CHECK_CASES))
    old, short, held, held_short = partitions()
    assert_disjoint(old + short + fitting, held + held_short + checking)
    assert_disjoint(held + held_short + checking, old + short + fitting)
    return fitting, checking


def order():
    data = json.dumps(numbered_sets(), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def read_numbered(path, digest, expected_order):
    import numpy as np

    total = sum(map(len, numbered_sets()))
    shape = (total, 3, 3, 4096)
    if expected_order != order() or path.stat().st_size != 4 * 3 * 3 * 4096 * total:
        raise ValueError("unexpected numbered layout")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("unexpected numbered digest")
        stream.seek(0)
        return np.fromfile(stream, dtype="<f4").reshape(shape)


def evaluate(old_features, extra_features, base, short_model, output):
    import numpy as np
    from home_lamp_layer_review import review_layers
    from home_lamp_layer_training import save_review

    original, short, held, held_short = partitions()
    fitting, checking = numbered_sets()
    n = len(original) + len(short)
    for array, size in [
        (old_features, n + len(held) + len(held_short)),
        (extra_features, len(fitting) + len(checking)),
    ]:
        if array.shape != (size, 3, 3, 4096) or not np.isfinite(array).all():
            raise ValueError("invalid layer features")
    train = np.concatenate((old_features[:n], extra_features[:len(fitting)]))
    model = fit_named(train, [(s, d) for s, d, _ in original + short + fitting])
    digest = save_review(output, model)
    numbered = load_named(output, digest)
    report = {"train": len(train), "digest": digest}
    for label, rows, x in [
        ("old", held, old_features[n:n + len(held)]),
        ("short", held_short, old_features[n + len(held):]),
        ("numbered", checking, extra_features[len(fitting):]),
    ]:
        prior = [review_layers(row, base) for row in x]
        for name, supplement_model in (("short", short_model), ("numbered", numbered)):
            after = [supplement(v, row, supplement_model, strict=True) for v, row in zip(prior, x, strict=True)]
            report[f"{label}_{name}"] = compare(rows, prior, after)
    return report

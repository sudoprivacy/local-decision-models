"""Compare frozen lamp-reference questions without ever dispatching an action."""

from itertools import combinations

from home_lamp_relation import reference_options, relation_questions, resolve
from home_named_group_audit import OFFICE, OTHER


def cases():
    """Two room layouts with explicit names, exceptions and passive contrasts."""
    for names in (OFFICE, OTHER):
        for verb in ("打开", "关闭"):
            for size in (1, 2, 3):
                for group in combinations(names, size):
                    listed = "、".join(group)
                    yield names, f"list{size}", verb + listed, group
                    if size == 3:
                        spoken = "麻烦把" + "和".join(reversed(group)) + "都" + verb + "一下吧"
                        yield names, "spoken", spoken, group
                        yield names, "cancel", spoken + "，算了先别执行", ()
                        yield names, "question", "怎么才能" + verb + listed + "？", ()
            for keep in names:
                others = tuple(n for n in names if n != keep)
                yield names, "except", f"除了{keep}，其他灯都{verb}", others
            yield names, "all", f"帮我{verb}房间里的全部灯具", names
            yield names, "family", verb + "所有" + names[0].rstrip("0123456789"), names[:2]


def questions(raw, names, demo=None):
    """Old and expanded forms differ only in their set of choices."""
    if len(names) != 4 or len(set(names)) != 4 or not all(names):
        raise ValueError("Expected four unique lamp labels")
    display = {n: n + "（办公室演示灯）" if n == demo else n for n in names}
    old = reference_options(names, display=display)
    extended = dict(old)
    empty = extended.pop(())
    for triple in combinations(names, 3):
        extended.setdefault(tuple(sorted(triple)), "、".join(display[n] for n in triple))
    extended[()] = empty
    if len(extended) > 16:
        raise ValueError("Too many alternatives")
    shown = [display[n] for n in names]
    relation, current = relation_questions(raw, shown, old)
    expanded = relation_questions(raw, shown, extended)[1]
    complement = {
        tuple(sorted(x for x in names if x != n)): "只漏了" + display[n] for n in names
    }
    complement[()] = "不是恰好指定三盏、要求不同、没有要求现在操作或指向不明确"
    inverse = (current[0], "现在要一起改变电源的灯具中，四盏里有哪一盏不在名单里？", complement)
    return relation, current, expanded, inverse


def compare(scorer, raw, names, demo=None):
    """Compare member sets only. No direction, purpose, authorization or execution."""
    proposals = []
    for order in (names, names[::-1]):
        votes, _ = scorer.option_votes(questions(raw, order, demo), "member")
        relation, current, expanded, inverse = votes
        proposals.append((
            resolve(names, relation, current),
            resolve(names, relation, expanded),
            set(inverse) if relation == "only" else set(),
            set(expanded),
        ))
    return proposals

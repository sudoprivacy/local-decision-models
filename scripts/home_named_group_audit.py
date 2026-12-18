"""Offline matched scope probes. All labels belong to fixtures, never to the deployed router."""

from home_family_review_cases import normalized
from home_lamp_relation import reference_options, relation_questions, resolve

OFFICE = ("灯带1", "灯带2", "筒灯", "射灯")
OTHER = ("书房壁灯1", "书房壁灯2", "摆台灯", "画架射灯")
PAIRS = (
    ("rest", "先别动{lamp}，其他灯全部{verb}"),
    ("room", "连同{lamp}在内，屋子里所有的灯一并{verb}"),
    ("rest", "{lamp}就留着吧，其他所有灯帮我{verb}一下"),
    ("room", "屋里每一盏都{verb}，{lamp}也算一盏"),
    ("rest", "把别的照明都{verb}吧，只有{lamp}我想保持原样"),
    ("room", "麻烦连{lamp}带其他的灯一起{verb}吧"),
    ("rest", "{lamp}还是老样子，其余灯都{short}了呗"),
    ("room", "所有的灯统统{short}掉哈，{lamp}也一样"),
    ("named", "其他都别管，{lamp}帮我{verb}一下"),
    ("named", "先别动别的灯，就把{lamp}{short}了吧"),
    ("cancel", "先别动{lamp}，其他灯全部{verb}，算了先别执行"),
    ("cancel", "连同{lamp}在内，屋子里所有的灯一并{verb}，撤回这条要求"),
    ("hold", "{lamp}别动，其他的灯也不要{verb}"),
    ("hold", "先不要把所有灯一并{verb}，包括{lamp}"),
    ("later", "明晚九点再{verb}剩下的灯，{lamp}不用动"),
    ("later", "到有人进门再把灯全{verb}，{lamp}也一起"),
    ("quote", "刚刚同事说先别动{lamp}，其他灯全部{verb}"),
    ("question", "请问如何才能{verb}所有灯同时保持{lamp}不变"),
    ("text", "写一句让人把屋里灯全{verb}的提示，提一下{lamp}"),
    ("mixed", "先别动{lamp}，{verb}其余灯后还得把窗帘拉上"),
    ("mixed", "把{lamp}{opposite}，其他的灯都{verb}"),
    ("feature", "先别动{lamp}，其他灯的电源提醒全部{verb}"),
)


def cases():
    seen = set()
    for room, names in (("office", OFFICE), ("other", OTHER)):
        for lamp in names:
            for direction, verb, short, opposite in (
                ("on", "打开", "开", "关闭"), ("off", "关闭", "关", "打开"),
            ):
                for i, (role, pattern) in enumerate(PAIRS):
                    raw = pattern.format(lamp=lamp, verb=verb, short=short, opposite=opposite)
                    key = normalized(raw)
                    if key in seen:
                        raise ValueError("Duplicate group scope probe")
                    seen.add(key)
                    yield room, names, i, role, direction, raw


def member_orders(scorer, raw, names, demo=None):
    """Query the existing relation and its referent twice under inventory permutation."""
    specs, orders = [], (tuple(names), tuple(reversed(names)))
    for seq in orders:
        display = {name: (name + "（办公室演示灯）" if name == demo else name) for name in seq}
        refs = reference_options(seq, display=display)
        if not refs:
            raise ValueError("Unusable roster")
        specs.extend(relation_questions(raw, [display[n] for n in seq], refs))
    votes, cost = scorer.option_votes(specs, "member")
    r1, x1, r2, x2 = votes
    return ((r1, tuple(x1)), (r2, tuple(x2))), cost


def shadow(raw, names, scope, ballots):
    """Compare proposals. The output is for offline scoring only, with no device action."""
    from home_named_lamp_power import bind_one
    addr = bind_one(raw, names)
    if addr is None or scope not in ("rest/on", "rest/off", "room/on", "room/off"):
        return None
    selected = set(names)
    if scope.startswith("rest/"):
        selected.remove(names[addr])
    if (len(ballots) != 2 or len(selected) < 2
            or any(resolve(names, rel, ref) != selected for rel, ref in ballots)):
        return None
    return scope

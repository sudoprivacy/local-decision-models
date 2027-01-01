"""Balanced synthetic controls for the four-lamp role probe, never used at inference.

Keep each template family together across device permutations, punctuation,
clause order, and the two possible meanings of maintaining a lamp's state.
"""

from dataclasses import dataclass
from itertools import permutations

from home_base_lamp_mentions import ROLES, questions

# Each side has a full crossing of first-lamp direction and second-lamp
# endpoint. The fifth field asks to leave the second lamp alone instead.
_TRAIN = (
    ("on", "开一下{}", "on", "{}需要保持亮着", "{}保持原样就好"),
    ("on", "请点亮{}", "off", "让{}保持关着", "让{}维持现状"),
    ("off", "把{}关掉", "on", "{}继续开着", "{}继续照旧"),
    ("off", "熄灭{}", "off", "{}要保持关闭", "{}要保持当前状态"),
)
_HELD = (
    ("on", "{}给我开起来", "on", "{}务必留在开启状态", "{}以前怎样就怎样"),
    ("on", "麻烦把{}打开", "off", "{}则维持熄灭", "{}则维持原先的样子"),
    ("off", "{}给我关一下", "on", "请确保{}是亮的", "请别对{}做任何调整"),
    ("off", "请把{}熄掉", "off", "{}还是得灭着", "{}还是老样子就行"),
)


@dataclass(frozen=True)
class Example:
    text: str
    family: str
    roles: tuple[int, ...]


def examples(catalog, *, split):
    """Yield 96 examples per split, with paired effects and both clause orders."""
    questions("contract", catalog)
    if any(a in b for a, b in permutations(catalog, 2)):
        raise ValueError("overlapping_lamp_names")
    if split not in ("train", "held"):
        raise ValueError("invalid_split")
    # Cover every undirected pair once per family, and each ordering twice
    # per split. Flipping the first device does not change the language split.
    pairs = tuple((a, b) for i, a in enumerate(catalog) for b in catalog[i + 1 :])
    for i, (first, action, second, endpoint, unchanged) in enumerate(_TRAIN if split == "train" else _HELD):
        for x, y in pairs:
            a, b = (y, x) if i in (1, 2) else (x, y)
            for effect, phrase in ((second, endpoint), ("preserve", unchanged)):
                choices = {a: first, b: effect}
                labels = tuple(ROLES.index(choices.get(name, "absent")) for name in catalog)
                left, right = action.format(a), phrase.format(b)
                for one, two in ((left, right), (right, left)):
                    yield Example(f"{one}，{two}", f"lamp-state-{split}-{i}", labels)

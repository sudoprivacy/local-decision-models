"""Score private, synthetic two-lamp review pairs without a model or device connection.

Verify the frozen case list and both question fingerprints before counting
scope, named roles, untouched catalog entries and immediate intent separately.
These are language judgments, never simulated or physical operations.
"""

import argparse
import json
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from ldm.mentor import local_teacher, nine_wire, pair_coverage, pair_review, split_level

CHOICES = ("split", "inventory", "roles", "unclear")
LABELS = {"on": "打开", "off": "关闭", "preserve": "保持", "unknown": "不明"}


def _require(ok):
    if not ok:
        raise ValueError("invalid_mention_evidence")


def _questions(mode):
    _require(mode in CHOICES)
    variants = tomllib.loads(Path(__file__).with_name("mentor_mentions.toml").read_text("utf8"))
    base = {"SCOPE": split_level.SCOPE, "ROLES": split_level.ROLES}
    if mode == "roles":
        return dict(base, ROLES=variants["inventory"]["ROLES"])
    return base if mode == "split" else variants[mode]


def _verified(pool, text, receipt, questions):
    """Replay the original schema and validators. Never infer a missing answer."""
    _require(type(receipt) is dict and set(receipt) == {"fields", "pins"})
    fields, pins = receipt["fields"], receipt["pins"]
    _require(type(pins) is dict and set(pins) == {"roles", "scope"})
    _require(type(fields) is dict and set(fields) == {"涉及设备", "形式", *nine_wire.LAMPS})

    def answer(prompt, source, schema, limit):
        key = {split_level.ROLES: "roles", split_level.SCOPE: "scope"}[prompt]
        packet = [questions[key.upper()], source, schema, limit]
        digest = sha256(json.dumps(packet, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        _require(pins[key] == digest)
        return json.dumps({k: fields[k] for k in schema["required"]}, allow_nan=False)

    reader = split_level.reader(pool, answer, text)
    return pair_review._original(text, reader, pair_review.PROMPT + pair_coverage.PAIR_CLARIFICATION)


def _add(count, fields, level, other, goal):
    names = {level, other}
    mentions = fields["涉及设备"]
    scope = len(mentions) == 2 and set(mentions) == names
    absent = all(fields[n] == "未提及" for n in nine_wire.LAMPS if n not in names)
    roles = fields[level] == "设亮度" and fields[other] == LABELS[goal]
    timing = (fields["形式"] == "立即调整") == (goal != "unknown")
    count["total"] += 1
    count["scope"] += int(scope)
    count["other_absent"] += int(absent)
    count["both_roles"] += int(roles)
    count["timing"] += int(timing)
    count["all_correct"] += int(scope and absent and roles and timing)
    if goal == "unknown":
        count["recognized_unknown"] += int(fields[other] == "不明")
        count["guessed_action"] += int(fields[other] in {"打开", "关闭", "设亮度"})
    elif goal == "preserve":
        count["preserve_omitted"] += int(other not in mentions)


def summarize(cases, records, before, after):
    """Cases are [index, original, brightness lamp, companion lamp, companion goal]."""
    _require(type(cases) is list and cases and type(records) is list and len(records) == len(cases))
    _require(before != after)
    versions = {"old": _questions(before), "new": _questions(after)}
    scores = {label: {"clear": Counter(), "ambiguous": Counter()} for label in versions}
    indices, sentences = set(), set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for case, item in zip(cases, records, strict=True):
            _require(type(case) is list and len(case) == 5 and type(item) is list and len(item) == 2)
            idx, text, level, other, goal = case
            number, pair = item
            _require(type(idx) is type(number) is int and 0 <= idx == number and idx not in indices)
            _require(type(text) is str and text not in sentences and ("%" in text or "％" in text))
            _require(
                goal in LABELS
                and level != other
                and {n for n in nine_wire.LAMPS if n in text} == {level, other}
            )
            _require(type(pair) is dict and set(pair) == set(versions))
            indices.add(idx)
            sentences.add(text)
            for label, questions in versions.items():
                fields = _verified(pool, text, pair[label], questions)
                bucket = "ambiguous" if goal == "unknown" else "clear"
                _add(scores[label][bucket], fields, level, other, goal)
    return dict(schema="home.synthetic.mentions.v1", before=before, after=after, results=scores)


def _read(path, pin):
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == pin)
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("cases", "records"):
        parser.add_argument("--" + k, type=Path, required=True)
        parser.add_argument("--" + k + "-sha256", required=True)
    for k in ("before", "after"):
        parser.add_argument("--" + k, choices=CHOICES, required=True)
    args = parser.parse_args()
    try:
        cases = json.loads(_read(args.cases, args.cases_sha256), object_pairs_hook=local_teacher.unique)
        lines = _read(args.records, args.records_sha256).splitlines()
        records = [json.loads(line, object_pairs_hook=local_teacher.unique) for line in lines]
        summary = summarize(cases, records, args.before, args.after)
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        parser.error("Invalid or incomplete private review comparison")
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

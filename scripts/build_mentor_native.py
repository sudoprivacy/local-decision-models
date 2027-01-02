"""Build the dependency-free, read-only DGX lamp advice worker."""

import argparse
import ast
import hashlib
import re
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FILES = (
    "__init__",
    "local_teacher",
    "native_power",
    "nine_wire",
    "pair_coverage",
    "pair_review",
    "power_review",
    "power_selection",
    "preview",
    "privacy",
    "routing",
    "session",
    "trial_wire",
)
ENTRY = b"import sys\nfrom mentor.native_power import serve\nserve(sys.stdin.buffer, sys.stdout.buffer)\n"


def _study_source(src, field, text):
    """Change one string literal, never the evaluator, transport or conditions."""
    fields = [
        node.value
        for node in ast.parse(src).body
        if isinstance(node, ast.Assign)
        and any(isinstance(name, ast.Name) and name.id == field for name in node.targets)
    ]
    if len(fields) != 1 or type(text) is not str or not text.strip():
        raise ValueError("invalid_study_prompt")
    original = ast.get_source_segment(src, fields[0])
    replacement = '"""' + text + '"""'
    if not original or src.count(original) != 1 or ast.literal_eval(replacement) != text:
        raise ValueError("invalid_study_prompt")
    return src.replace(original, replacement, 1)


def _effect_source(src):
    """Relabel a single review question, preserving the original downstream categories."""
    study = tomllib.loads(Path(__file__).with_name("mentor_keep_effect.toml").read_text(encoding="utf8"))
    labels = study.get("LABELS")
    if (
        set(study) != {"PROMPT", "LABELS"}
        or type(labels) is not list
        or len(labels) != 4
        or any(type(item) is not str or not item.strip() for item in labels)
        or len(set(labels)) != 4
    ):
        raise ValueError("invalid_effect_study")
    entry = "return _category(text, complete, PROMPT, [POWER, KEEP, LEVEL, OTHER])"
    if src.count(entry) != 1:
        raise ValueError("missing_coverage_entry")
    return _study_source(src, "PROMPT", study["PROMPT"]).replace(
        entry,
        f"labels = {labels!r}\n"
        "    answer = _category(text, complete, PROMPT, labels)\n"
        "    return [POWER, KEEP, LEVEL, OTHER][labels.index(answer)]",
    )


def _level_first(source):
    """Schedule the existing coverage vote alone for explicit percentages."""
    launch = "            effects = pool.submit(level_coverage.classify, text, complete) if check_coverage else None"
    pool = "        with ThreadPoolExecutor(max_workers=6 if check_coverage else 4) as pool:"
    if source.count(launch) != 1 or source.count(pool) != 1 or source.index(pool) >= source.index(launch):
        raise ValueError("missing_level_schedule_entry")
    first = (
        pool + "\n"
        '            level_first = check_coverage and ("%" in text or "％" in text)\n'
        "            if level_first:\n"
        "                effects = pool.submit(level_coverage.classify, text, complete)\n"
        "                effects.result()"
    )
    fallback = "            if not level_first:\n    " + launch
    return source.replace(launch, fallback).replace(pool, first)


def _overlap_names(source):
    """Launch the reverse-name question alongside the existing independent votes."""
    launch = "            raw = _original("
    check = "named_level.agrees(text, goals, complete)"
    workers = "max_workers=6 if check_coverage else 4"
    if any(source.count(k) != 1 for k in (launch, check, workers)) or not (
        source.index(workers) < source.index(launch) < source.index(check)
    ):
        raise ValueError("missing_name_schedule_entry")
    start = (
        "            vote = parallel_level.schedule(pool, text, complete) if check_coverage else complete\n"
    )
    return (
        source.replace(workers, "max_workers=7 if check_coverage else 4")
        .replace(launch, start + launch)
        .replace(check, "named_level.agrees(text, goals, vote)")
    )


def _split_names(source):
    anchor = "text, complete, PROMPT + pair_coverage.PAIR_CLARIFICATION if check_coverage else PROMPT"
    workers = "max_workers=7 if check_coverage else 4"
    if source.count(anchor) != 1 or source.count(workers) != 1:
        raise ValueError("missing_split_entry")
    call = "text, split_level.reader(pool, complete, text) if check_coverage else complete, "
    return source.replace(workers, "max_workers=8 if check_coverage else 4").replace(
        anchor, call + "PROMPT + pair_coverage.PAIR_CLARIFICATION if check_coverage else PROMPT"
    )


def _mention_source(src, choice):
    """Compare mention wording with the same scope, role and timing validators."""
    if choice not in ("roles", "inventory", "unclear"):
        raise ValueError("invalid_mention_study")
    experiments = tomllib.loads(Path(__file__).with_name("mentor_mentions.toml").read_text(encoding="utf8"))
    fields = experiments["inventory" if choice == "roles" else choice]
    if set(fields) != {"ROLES", "SCOPE"}:
        raise ValueError("invalid_mention_fields")
    src = _study_source(src, "ROLES", fields["ROLES"])
    return src if choice == "roles" else _study_source(src, "SCOPE", fields["SCOPE"])


def build(
    destination,
    *,
    pair_study=False,
    stability_study=False,
    level_coverage_study=False,
    named_level_study=False,
    level_first_study=False,
    overlap_names_study=False,
    split_names_study=False,
    mention_study=None,
    state_study=False,
    keep_review=False,
    overlap_keep_review=False,
    compact_keep_review=False,
    intent_keep_review=False,
    contrast_keep_review=False,
    effect_keep_review=False,
    instruction_keep_review=False,
    mention_keep_review=False,
    correction_keep_review=False,
    overlap_correction_keep_review=False,
    ordinary_keep_review=False,
    office_preview=False,
    preview_state_study=False,
    preview_level_study=False,
    office_joint_preview=False,
    office_context_preview=False,
    office_overlap_preview=False,
    office_extent_preview=False,
    office_counted_preview=None,
    office_channel_preview=None,
    office_room_preview=None,
    office_room_delay_preview=None,
    office_room_frequency_preview=None,
    office_catalog_preview=None,
):
    variants = (
        pair_study,
        stability_study,
        level_coverage_study,
        named_level_study,
        level_first_study,
        overlap_names_study,
        split_names_study,
        mention_study is not None,
        state_study,
        keep_review,
        overlap_keep_review,
        compact_keep_review,
        intent_keep_review,
        contrast_keep_review,
        effect_keep_review,
        instruction_keep_review,
        mention_keep_review,
        correction_keep_review,
        overlap_correction_keep_review,
        ordinary_keep_review,
        office_preview,
        preview_state_study,
        preview_level_study,
        office_joint_preview,
        office_context_preview,
        office_overlap_preview,
        office_extent_preview,
        office_counted_preview is not None,
        office_channel_preview is not None,
        office_room_preview is not None,
        office_room_delay_preview is not None,
        office_room_frequency_preview is not None,
        office_catalog_preview is not None,
    )
    if sum(variants) > 1:
        raise ValueError("multiple_studies")
    if ordinary_keep_review:
        overlap_correction_keep_review = True
    if overlap_correction_keep_review:
        correction_keep_review = True
        overlap_keep_review = True
    if correction_keep_review:
        mention_keep_review = True
    if mention_keep_review:
        instruction_keep_review = True
    if office_catalog_preview is not None:
        if (
            type(office_catalog_preview) not in (tuple, list)
            or len(office_catalog_preview) != 2
            or any(type(p) is not str or not re.fullmatch("[0-9a-f]{64}", p) for p in office_catalog_preview)
        ):
            raise ValueError("invalid_catalog_preview_pins")
        office_room_preview, catalog_pin = office_catalog_preview
    if office_room_frequency_preview is not None:
        office_room_delay_preview = office_room_frequency_preview
    if office_room_delay_preview is not None:
        office_room_preview = office_room_delay_preview
    if office_room_preview is not None:
        if type(office_room_preview) is not str or not re.fullmatch("[0-9a-f]{64}", office_room_preview):
            raise ValueError("invalid_preview_digest")
        office_preview = True
    if office_channel_preview is not None:
        office_counted_preview = office_channel_preview
    if office_counted_preview is not None:
        if type(office_counted_preview) is not str or not re.fullmatch(
            "[0-9a-f]{64}", office_counted_preview
        ):
            raise ValueError("invalid_preview_digest")
        office_extent_preview = True
    base = Path(__file__).resolve().parents[1] / "src" / "ldm" / "mentor"
    changes = {}
    if pair_study:
        changes["PROMPT"] = (
            Path(__file__).with_name("mentor_pair_study.txt").read_text(encoding="utf8").strip()
        )
    if stability_study or state_study:
        changes = tomllib.loads((base / "pair_prompts.toml").read_text(encoding="utf8"))
        if set(changes) != {"PROMPT", "SPEECH", "OTHER_LAMP"}:
            raise ValueError("invalid_study_fields")
    files = {"__main__.py": ENTRY}
    if mention_study is not None:
        split_names_study = True
    if split_names_study:
        split = (base / "split_level.py").read_text(encoding="utf8")
        if mention_study is not None:
            split = _mention_source(split, mention_study)
        files["mentor/split_level.py"] = split.encode()
        overlap_names_study = True
    if overlap_names_study:
        files["mentor/parallel_level.py"] = (base / "parallel_level.py").read_text(encoding="utf8").encode()
    if level_first_study or overlap_names_study:
        named_level_study = True
    if named_level_study:
        level_coverage_study = True
        files["mentor/named_level.py"] = (base / "named_level.py").read_text(encoding="utf8").encode()
    if level_coverage_study:
        files["mentor/level_coverage.py"] = (base / "level_coverage.py").read_text(encoding="utf8").encode()
    categorical = intent_keep_review or contrast_keep_review or effect_keep_review or instruction_keep_review
    if categorical:
        study = "mentor_keep_intent.toml" if intent_keep_review else "mentor_keep_contrast.toml"
        prompts = tomllib.loads(Path(__file__).with_name(study).read_text(encoding="utf8"))
        if set(prompts) != {"ORDER_PROMPT", "SPEECH"}:
            raise ValueError("invalid_intent_study")
        changes["SPEECH"] = prompts["SPEECH"]
    if keep_review or overlap_keep_review or compact_keep_review or categorical:
        files["__main__.py"] = ENTRY.replace(b"mentor.native_power", b"mentor.keep_review")
        files["mentor/keep_review.py"] = (base / "keep_review.py").read_text(encoding="utf8").encode()
    if overlap_keep_review:
        files["__main__.py"] = ENTRY.replace(b"mentor.native_power", b"mentor.keep_overlap")
        files["mentor/keep_overlap.py"] = (base / "keep_overlap.py").read_text(encoding="utf8").encode()
    if correction_keep_review:
        files["__main__.py"] = ENTRY.replace(b"mentor.native_power", b"mentor.keep_correction")
        for module in ("keep_correction", "pair_correction"):
            files[f"mentor/{module}.py"] = (base / f"{module}.py").read_text(encoding="utf8").encode()
        if overlap_correction_keep_review:
            files["__main__.py"] = ENTRY.replace(b"mentor.native_power", b"mentor.keep_correction_overlap")
            module = base / "keep_correction_overlap.py"
            files["mentor/keep_correction_overlap.py"] = module.read_text(encoding="utf8").encode()
        if ordinary_keep_review:
            files["__main__.py"] = ENTRY.replace(b"mentor.native_power", b"mentor.keep_ordinary")
            files["mentor/keep_ordinary.py"] = (base / "keep_ordinary.py").read_text(encoding="utf8").encode()
        for module in ("__init__", "home_base"):
            files[f"ldm/{module}.py"] = (base.parent / f"{module}.py").read_text(encoding="utf8").encode()
    if compact_keep_review:
        files["mentor/compact_pair.py"] = (base / "compact_pair.py").read_text(encoding="utf8").encode()
    if instruction_keep_review:
        source = (base / "pair_instruction.py").read_text(encoding="utf8")
        if mention_keep_review:
            study = Path(__file__).with_name("mentor_keep_mentions.toml")
            wording = tomllib.loads(study.read_text(encoding="utf8"))
            if set(wording) != {"ROLES"}:
                raise ValueError("invalid_mention_study")
            source = _study_source(source, "ROLES", wording["ROLES"])
        files["mentor/pair_instruction.py"] = source.encode()
    context_preview = office_context_preview or office_overlap_preview or office_extent_preview
    joint_preview = office_joint_preview or context_preview
    level_preview = preview_level_study or joint_preview
    if office_preview or preview_state_study or level_preview:
        files["__main__.py"] = ENTRY.replace(b"mentor.native_power", b"mentor.office_preview")
        files["mentor/pair_prompts.toml"] = (base / "pair_prompts.toml").read_text(encoding="utf8").encode()
        for module in ("office_preview", "web", "preview_checks", "pair_state"):
            source = (base / f"{module}.py").read_text(encoding="utf8")
            if preview_state_study and module == "office_preview":
                anchor = "    message = web.render"
                if source.count(anchor) != 1:
                    raise ValueError("missing_preview_entry")
                hook = '    from .preview_state import wrap\n    probe = wrap(request["text"], probe)\n'
                source = source.replace(anchor, hook + anchor)
            if level_preview and module == "office_preview":
                anchor = '    message = web.render(_verified(request["text"], probe))'
                if source.count(anchor) != 1:
                    raise ValueError("missing_level_entry")
                hook = (
                    "    from . import preview_levels\n"
                    '    text = request["text"]\n'
                    "    result = preview_levels.evaluate(text) if preview_levels.fits(text) else _verified(text, probe)\n"
                    "    message = web.render(result)"
                )
                if office_overlap_preview:
                    hook = hook.replace("_verified(text, probe)", "_verified(text, probe, overlap=True)")
                if context_preview:
                    hook = hook.replace(
                        "    message = web.render(result)",
                        "    from .preview_context import check\n    message = web.render(check(text, result))",
                    )
                if office_extent_preview:
                    hook = hook.replace(
                        "    message = web.render(check(text, result))",
                        "    from . import preview_extent\n"
                        "    message = web.render(preview_extent.check(text, check(text, result)))",
                    )
                if office_counted_preview is not None:
                    hook = hook.replace(
                        "    message = web.render(preview_extent.check(text, check(text, result)))",
                        "    from .counted_client import single_location\n"
                        "    message = web.render(single_location(text, preview_extent.check(text, check(text, result))))",
                    )
                source = source.replace(anchor, hook)
            files[f"mentor/{module}.py"] = source.encode("utf8")
    if level_preview:
        source = (base / "preview_levels.py").read_text(encoding="utf8")
        if joint_preview:
            # Keep the comparison arm byte-identical. Only the planner behind the
            # synthetic scene and purpose checks changes in the joint worker.
            anchor = 'result["计划"] = _plan(text, exchange, ctx, complete, roles)'
            if source.count(anchor) != 1:
                raise ValueError("missing_joint_entry")
            hook = (
                "from .preview_joint import plan\n"
                '                result["计划"] = plan(text, exchange, ctx, complete, roles)'
            )
            source = source.replace(anchor, hook)
        files["mentor/preview_levels.py"] = source.encode("utf8")
    if preview_state_study:
        files["mentor/preview_state.py"] = (
            (base / "preview_state.py").read_text(encoding="utf8").encode("utf8")
        )
    if state_study:
        files["mentor/pair_state.py"] = (base / "pair_state.py").read_text(encoding="utf8").encode("utf8")
    for name in FILES:
        src = (base / f"{name}.py").read_text(encoding="utf8")
        if level_coverage_study and name == "pair_review":
            anchor = "pool.submit(pair_coverage.classify, text, complete)"
            imports = "from .power_review import place_check"
            if src.count(anchor) != 1 or src.count(imports) != 1:
                raise ValueError("missing_level_coverage_entry")
            src = src.replace(imports, "from . import level_coverage\n" + imports).replace(
                anchor, "pool.submit(level_coverage.classify, text, complete)"
            )
            if named_level_study:
                check = "pair_coverage.level_companion(text, (op for op, _ in actions.values()), complete)"
                if src.count(check) != 1:
                    raise ValueError("missing_companion_entry")
                src = src.replace(imports, "from . import named_level\n" + imports).replace(
                    check, "named_level.agrees(text, goals, complete)"
                )
                if level_first_study:
                    src = _level_first(src)
                if overlap_names_study:
                    src = _overlap_names(src).replace(imports, "from . import parallel_level\n" + imports)
                if split_names_study:
                    src = _split_names(src).replace(imports, "from . import split_level\n" + imports)
        if (state_study or compact_keep_review or instruction_keep_review) and name == "native_power":
            original = "from .pair_review import evaluate_complete"
            if src.count(original) != 1:
                raise ValueError("missing_pair_entry")
            reviewer = "compact_pair" if compact_keep_review else "pair_state"
            if instruction_keep_review:
                reviewer = "pair_instruction"
            src = src.replace(original, f"from .{reviewer} import evaluate_complete")
        if name == "pair_coverage":
            for field, text in changes.items():
                src = _study_source(src, field, text)
            if categorical:
                original = '_category(text, complete, SPEECH, ["示例", "请求"]) == "请求"'
                if src.count(original) != 1:
                    raise ValueError("missing_speech_entry")
                src = src.replace(
                    original,
                    '_category(text, complete, SPEECH, ["引用咨询", "取消", "状态陈述", "委托"]) == "委托"',
                )
            if effect_keep_review:
                src = _effect_source(src)
        if categorical and name == "pair_review":
            src = _study_source(src, "ORDER_PROMPT", prompts["ORDER_PROMPT"])
        files[f"mentor/{name}.py"] = src.encode("utf8")
    if context_preview:
        files["mentor/preview_context.py"] = (base / "preview_context.py").read_text(encoding="utf8").encode()
    if office_extent_preview:
        files["mentor/preview_extent.py"] = (base / "preview_extent.py").read_text(encoding="utf8").encode()
        files["mentor/preview_source.py"] = (base / "preview_source.py").read_text(encoding="utf8").encode()
    if joint_preview:
        files["mentor/preview_joint.py"] = (base / "preview_joint.py").read_text(encoding="utf8").encode()
    if office_counted_preview is not None or office_room_preview is not None:
        scripts = Path(__file__).resolve().parent
        for module in (
            "home_base_preview_wire",
            "home_base_pair_verdict",
            "home_base_pair_targets",
            "home_base_pair_inventory",
            "home_base_pair_levels",
        ):
            files[module + ".py"] = (scripts / (module + ".py")).read_text(encoding="utf8").encode()
        for module in ("__init__", "home_base"):
            files["ldm/" + module + ".py"] = (
                (base.parent / (module + ".py")).read_text(encoding="utf8").encode()
            )
    if office_room_preview is not None:
        for module in ("home_base_prepare", "home_base_room_service"):
            files[module + ".py"] = (scripts / (module + ".py")).read_text(encoding="utf8").encode()
        files["ldm/home_base_scope.py"] = (
            (base.parent / "home_base_scope.py").read_text(encoding="utf8").encode()
        )
        files["mentor/room_client.py"] = (base / "room_client.py").read_text(encoding="utf8").encode()
        options = ""
        if office_room_delay_preview is not None:
            for module in ("room_delay", "pair_delay"):
                files[f"mentor/{module}.py"] = (base / f"{module}.py").read_text(encoding="utf8").encode()
            options = ", delay_review=True"
            if office_room_frequency_preview is not None:
                options += ", timeline=True"
        files["__main__.py"] = (
            f"from mentor.room_client import main\nmain({office_room_preview!r}{options})\n"
        ).encode()
        if office_catalog_preview is not None:
            files["ldm/home_base_yeelight.py"] = (base.parent / "home_base_yeelight.py").read_bytes()
            files["mentor/room_catalog_preview.py"] = (base / "room_catalog_preview.py").read_bytes()
            files["__main__.py"] = (
                "from mentor.room_catalog_preview import main\n"
                f"main({office_room_preview!r}, {catalog_pin!r})\n"
            ).encode()
    if office_counted_preview is not None:
        files["mentor/counted_client.py"] = (base / "counted_client.py").read_text(encoding="utf8").encode()
        options = ""
        if office_channel_preview is not None:
            files["mentor/pair_delay.py"] = (base / "pair_delay.py").read_text(encoding="utf8").encode()
            options = ", allow_handoff=True"
        files["__main__.py"] = (
            "import sys\nfrom mentor.office_preview import serve\n"
            "def pair(text):\n"
            "    from mentor.counted_client import preview\n"
            f"    return preview(text, {office_counted_preview!r}{options})\n"
            "serve(sys.stdin.buffer, sys.stdout.buffer, pair_planner=pair)\n"
        ).encode()
    with ZipFile(destination, "x") as bundle:
        for name, content in files.items():
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = 0o600 << 16
            bundle.writestr(item, content, compress_type=ZIP_DEFLATED, compresslevel=9)
    return hashlib.sha256(Path(destination).read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    study = parser.add_mutually_exclusive_group()
    study.add_argument(
        "--office-catalog-preview",
        nargs=2,
        metavar=("ROOM_KIT_SHA256", "SYNTHETIC_CATALOG_SHA256"),
        help="Preview only the specified synthetic capability catalog. No live or teacher requests.",
    )
    study.add_argument(
        "--office-room-frequency-preview",
        metavar="FREQUENCY_RELEASE_SHA256",
        help="Review one-off delays with a frequency-aware synthetic worker (preview only)",
    )
    study.add_argument(
        "--office-room-delay-preview",
        metavar="ROOM_KIT_SHA256",
        help="Review deferred lamp plans locally after a synthetic room handoff (preview only)",
    )
    study.add_argument(
        "--office-room-preview",
        metavar="ROOM_KIT_SHA256",
        help="Preview complete synthetic room plans through a pinned same-user local worker",
    )
    study.add_argument(
        "--ordinary-keep-review",
        action="store_true",
        help="Compare preservation and purpose wording for ordinary two-lamp requests",
    )
    study.add_argument(
        "--overlap-correction-keep-review",
        action="store_true",
        help="Compare concurrent language checks for spoken corrections on the private two-frame stream",
    )
    study.add_argument(
        "--correction-keep-review",
        action="store_true",
        help="Study spoken corrections with independent checks for omitted devices and constraints",
    )
    study.add_argument(
        "--mention-keep-review",
        action="store_true",
        help="Compare explicit mention and preservation roles under the same timing checks",
    )
    study.add_argument(
        "--instruction-keep-review",
        action="store_true",
        help="Separate the user's timing and scope from the named lamp roles in isolation",
    )
    study.add_argument(
        "--effect-keep-review",
        action="store_true",
        help="Compare final requested effects and corrections in an isolated two-lamp reviewer",
    )
    study.add_argument(
        "--contrast-keep-review",
        action="store_true",
        help="Compare paired speech examples and explicit condition checks in the isolated reviewer",
    )
    study.add_argument(
        "--intent-keep-review",
        action="store_true",
        help="Study reports, cancellations and timing in the isolated power-and-preservation worker",
    )
    study.add_argument(
        "--compact-keep-review",
        action="store_true",
        help="Compare explicit short per-lamp labels in the isolated power-and-preservation worker",
    )
    study.add_argument(
        "--overlap-keep-review",
        action="store_true",
        help="Overlap text-only local pair checks with the initial room planner in an isolated trial",
    )
    study.add_argument(
        "--keep-review",
        action="store_true",
        help="Build a stand-alone power-and-preservation reviewer without the ordinary entry point",
    )
    study.add_argument(
        "--office-channel-preview",
        metavar="SHA256",
        help="Use the bound channel kit with local mentor handoff in synthetic two-lamp previews",
    )
    study.add_argument(
        "--office-counted-preview",
        metavar="KIT_SHA256",
        help="Use the local counted kit for synthetic two-lamp previews only",
    )
    study.add_argument(
        "--office-extent-preview",
        action="store_true",
        help="Check for unmentioned lamps after the synthetic plan and timing checks",
    )
    study.add_argument(
        "--office-overlap-preview",
        action="store_true",
        help="Overlap local alias review with the primary decision for synthetic multi-lamp previews",
    )
    study.add_argument(
        "--office-context-preview",
        action="store_true",
        help="Also verify the context of a two-lamp power and preservation preview",
    )
    study.add_argument(
        "--office-joint-preview",
        action="store_true",
        help="Office synthetic preview with joint brightness plans and independent checks",
    )
    study.add_argument(
        "--preview-level-study",
        action="store_true",
        help="Compare purpose and full two-lamp brightness plans in synthetic requests only",
    )
    study.add_argument(
        "--preview-state-study",
        action="store_true",
        help="Offline comparison of final states, device aliases and the requested effects in synthetic previews",
    )
    study.add_argument(
        "--office-preview",
        action="store_true",
        help="Serve the synthetic preview alongside the unchanged office model checks",
    )
    study.add_argument(
        "--pair-study",
        action="store_true",
        help="Use the experimental two-lamp prompt for offline comparisons",
    )
    study.add_argument(
        "--level-coverage-study",
        action="store_true",
        help="Isolate the absolute brightness coverage question in the read-only pair reviewer",
    )
    study.add_argument(
        "--mention-study",
        choices=("roles", "inventory", "unclear"),
        help="Offline only: compare absent names, ambiguous goals and explicit preservation.",
    )
    study.add_argument(
        "--split-names-study",
        action="store_true",
        help="Offline only: separate scope and catalog roles while asking the reverse-name question.",
    )
    study.add_argument(
        "--overlap-names-study",
        action="store_true",
        help="Offline only: ask the blind lamp-name question concurrently for explicit percentages.",
    )
    study.add_argument(
        "--level-first-study",
        action="store_true",
        help="Finish explicit percentage coverage before the other independent named-lamp checks",
    )
    study.add_argument(
        "--named-level-study",
        action="store_true",
        help="Compare the independent two-lamp decision by name and direction after the coverage check",
    )
    study.add_argument(
        "--stability-study",
        action="store_true",
        help="Compare effect, speech and companion reviews in isolation",
    )
    study.add_argument(
        "--state-study",
        action="store_true",
        help="Also require an independent check of explicit requests to leave a lamp alone",
    )
    args = parser.parse_args()
    print(build(**vars(args)))

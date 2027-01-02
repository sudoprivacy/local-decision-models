"""Offline alternative serialization for the independent four-lamp reviewer.

The original source text and all six fields of the verdict are required.
This adapter cannot consult plans, lamp states, operator actions or labels.
"""

import json
from copy import deepcopy

from ldm.mentor import local_teacher

_FORMATS = {"可": "立即调整", "停": "不能并行执行"}
_CODES = {"无": "未提及", "开": "点亮", "关": "熄灭", "留": "照旧", "疑": "不明", "调": "设亮度"}


def _check(schema, text):
    supplied = json.loads(text, object_pairs_hook=local_teacher.unique)
    names = supplied["登记灯具"]
    if (
        set(supplied) != {"登记灯具", "原话"}
        or type(names) is not list
        or len(names) != 4
        or any(type(n) is not str or not n for n in names)
        or len(set(names)) != 4
        or list(schema["properties"]) != ["涉及设备", "形式", *names]
        or schema["required"] != list(schema["properties"])
        or schema["additionalProperties"] is not False
        or schema["properties"]["形式"] != dict(type="string", enum=list(_FORMATS.values()))
        or any(schema["properties"][n] != dict(type="string", enum=list(_CODES.values())) for n in names)
    ):
        raise ValueError("unexpected_review_catalog")
    return names


def adapter(complete):
    """Encode every roster position, even for a device absent from the request."""

    def ask(prompt, text, schema, limit):
        if "形式" not in schema["properties"] or "涉及设备" not in schema["properties"]:
            return complete(prompt, text, schema, limit)
        names = _check(schema, text)
        props = {
            "名": deepcopy(schema["properties"]["涉及设备"]),
            "行": dict(type="string", enum=list(_FORMATS)),
            "灯": dict(type="array", items=dict(type="string", enum=list(_CODES)), minItems=4, maxItems=4),
        }
        short = dict(type="object", additionalProperties=False, properties=props, required=list(props))
        body, separator, _ = prompt.partition("\n按字段选择，必须从对应选项中取值，输出 JSON。\n")
        if not separator:
            raise ValueError("unknown_review_instructions")
        question = (
            body
            + "\n只输出 JSON。名是逐字摘录涉及的全部设备名（包括未登记、保持的），行是形式，灯是四个结论，严格按登记灯具的顺序，未提及也要占一个位置。\n"
            + json.dumps({"行": _FORMATS, "灯": _CODES, "灯的顺序": names}, ensure_ascii=False)
        )
        raw = complete(question, text, short, limit)
        record = json.loads(raw, object_pairs_hook=local_teacher.unique)
        if type(record) is not dict or set(record) != set(props):
            raise ValueError("missing_review_field")
        mentioned, mode, roles = record["名"], record["行"], record["灯"]
        if (
            type(mentioned) is not list
            or len(mentioned) > 8
            or any(type(n) is not str or not n for n in mentioned)
            or len(set(mentioned)) != len(mentioned)
            or type(mode) is not str
            or mode not in _FORMATS
            or type(roles) is not list
            or len(roles) != 4
            or any(type(c) is not str or c not in _CODES for c in roles)
        ):
            raise ValueError("invalid_review_row")
        return json.dumps(
            {
                "涉及设备": mentioned,
                "形式": _FORMATS[mode],
                **{n: _CODES[c] for n, c in zip(names, roles, strict=True)},
            },
            ensure_ascii=False,
        )

    return ask


def split_adapter(complete):
    """Overlap mention extraction and full keyed role assignment. Require both."""
    from concurrent.futures import ThreadPoolExecutor

    def ask(prompt, text, schema, limit):
        if "形式" not in schema["properties"] or "涉及设备" not in schema["properties"]:
            return complete(prompt, text, schema, limit)
        names = _check(schema, text)
        body, separator, _ = prompt.partition("\n按字段选择，必须从对应选项中取值，输出 JSON。\n")
        if not separator:
            raise ValueError("unknown_review_instructions")

        def section(keys, instruction):
            props = {k: deepcopy(schema["properties"][k]) for k in keys}
            options = {k: f["enum"] for k, f in props.items() if "enum" in f}
            shape = dict(type="object", additionalProperties=False, properties=props, required=list(keys))
            query = body + "\n" + instruction + "\n" + json.dumps(options, ensure_ascii=False)
            raw = complete(query, text, shape, limit)
            data = json.loads(raw, object_pairs_hook=local_teacher.unique)
            if (
                type(data) is not dict
                or set(data) != set(keys)
                or any(type(data[k]) is not str or data[k] not in vals for k, vals in options.items())
            ):
                raise ValueError("incomplete_review_section")
            return data

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                section,
                ["涉及设备", "形式"],
                "仅输出涉及设备和形式。逐字提取全部名字，包括未登记和要求保持的设备。形式须考虑整句话。",
            )
            roles = section(
                names, "只按登记的四个灯名分别填写要求。未提及的灯也要填。不得根据提及先后调换名字。"
            )
            mentions = future.result()
        devices = mentions["涉及设备"]
        if (
            type(devices) is not list
            or len(devices) > 8
            or any(type(n) is not str or not n for n in devices)
            or len(set(devices)) != len(devices)
        ):
            raise ValueError("invalid_device_list")
        return json.dumps({**mentions, **roles}, ensure_ascii=False)

    return ask

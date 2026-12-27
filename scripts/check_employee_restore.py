"""Recognize the terminal receipt of a supervised single-lamp recovery, without re-sending it."""
import json


def restore_complete(rows, text, lamp):
    """The employee service can store an early ACK and a separate readback in this same turn."""
    if not rows or not all(isinstance(v, str) and v.strip() for v in (text, lamp)):
        return False
    seq, role, mid, raw = rows[0]
    if (type(seq) is not int or role != "human" or not isinstance(mid, str) or not mid
            or json.loads(raw)["data"]["content"] != text):
        return False
    if not 2 <= len(rows) <= 3 or any(
            row[0] != seq + i or row[1] != "ai" for i, row in enumerate(rows[1:], 1)):
        return False
    first = json.loads(rows[1][3])["data"]
    ack = first.get("additional_kwargs", {}).get("office_power_ack_for")
    if ack is None:
        # A synchronous response has no second turn. The actual field receipt
        # must still be checked separately against the child and ledger.
        content = first["content"]
        return (len(rows) == 2 and type(content) is str and lamp in content
                and "power_observed" in content and "gateway_ack" in content)
    if (ack != mid or len(rows) != 3 or rows[1][2] == rows[2][2]
            or rows[2][2] != "lamp-readback:" + mid):
        return False
    final = json.loads(rows[2][3])["data"]["content"]
    return type(final) is str and lamp in final and "指令已核实" in final

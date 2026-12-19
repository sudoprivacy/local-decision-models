import json

import pytest

from scripts.report_office_query_overlap import summarize


def batch():
    row = dict(inventory=True, sent=True, entry_ms=220, text="omit input",
               dom=dict(painted=370, finalPaint=1020, failed=False, visible="visible",
                        visibleEnd="visible", cleared=True),
               metrics=dict(before_room_read=45, room_read_to_decision_ms=680, room_read=70,
                            scene_catalog_inference_ms=100, room_model_inference_ms=690, scene_catalog=120,
                            room_model=600, early_overlap_ms=50, early_join_ms=70, early_read_notice_ms=20))
    return dict(records=[row], hardware_writes=0, phase="done", closed=True,
                traffic=dict(http=2, ws=1, off_host=0))


def test_inference_may_exceed_remaining_decision_wait():
    result = summarize([batch()])
    m = result["overall"]["median_ms"]
    assert m["inference"] == m["catalog_inference"] + m["room_inference"] == 690
    assert m["decision_wait"] == 680
    assert m["entry"] + m["setup"] + m["decision_wait"] + m["decision_to_paint"] == m["final"] == 1020
    assert result["notice_turns"] == result["early_turns"] == 1
    assert "omit input" not in json.dumps(result)


def test_pre_overlap_release_and_no_notice():
    old, interim = batch(), batch()
    for b in old, interim:
        b["records"][0]["metrics"].pop("early_read_notice_ms")
    a = old["records"][0]
    a["inventory"] = False
    for key in "early_overlap_ms", "early_join_ms":
        del a["metrics"][key]
    a["metrics"]["room_read_to_decision_ms"] = 730
    a["dom"]["finalPaint"] = 999
    result = summarize([old, interim])
    assert result["notice_turns"] == 0
    assert result["early_turns"] == result["overall"]["under_one_second"] == 1
    assert result["status"]["fastest_ms"] == 999
    assert result["inventory"]["fastest_ms"] == 1020


@pytest.mark.parametrize("bad", [dict(early_read_notice_ms=71), dict(early_overlap_ms=0),
                                 dict(early_join_ms=-1), dict(room_read_to_decision_ms=800),
                                 dict(room_model_inference_ms=730), dict(early_overlap_ms=300)])
def test_reject_bad_spans(bad):
    capture = batch()
    capture["records"][0]["metrics"].update(bad)
    with pytest.raises(ValueError):
        summarize([capture])


@pytest.mark.parametrize("field,value", [("hardware_writes", 1), ("phase", "running"), ("closed", False)])
def test_require_completed_read_only_batches(field, value):
    b = batch()
    b[field] = value
    with pytest.raises(ValueError):
        summarize([b])


def with_frames():
    capture = batch()
    row = capture["records"][0]
    row.update(edge=dict(user_turn=2, token=970), ws=dict(user_turn=48, token=1044))
    row["dom"]["answer"] = 995
    row["metrics"]["total_ms"] = 735
    return capture


def test_delivery_separates_browser_frame_from_driver_and_paint():
    result = summarize([batch(), with_frames()])
    delivery = result["browser_delivery"]
    assert delivery == dict(count=1, unobserved=1, median_ms=dict(
        enter_to_send=2, send_to_entry=218, decision_to_return=10, return_to_frame=15,
        frame_to_answer=25, answer_to_paint=25, frame_to_paint=50))
    m = delivery["median_ms"]
    assert m["decision_to_return"] + m["return_to_frame"] + m["frame_to_paint"] == 75
    assert "browser_delivery" not in summarize([batch()])


@pytest.mark.parametrize("section,key,value", [
    ("edge", "user_turn", 221), ("metrics", "total_ms", 724), ("edge", "token", 954),
    ("edge", "token", 996), ("dom", "answer", 1021), ("edge", "user_turn", True),
])
def test_delivery_refuses_inverted_or_non_integer_times(section, key, value):
    capture = with_frames()
    capture["records"][0][section][key] = value
    with pytest.raises(ValueError):
        summarize([capture])


def test_missing_frame_cannot_fall_back_to_test_driver():
    capture = with_frames()
    del capture["records"][0]["edge"]["token"]
    with pytest.raises(KeyError):
        summarize([capture])

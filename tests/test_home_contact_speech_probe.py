import pytest
from home_contact_speech_probe import speech_sets


def test_speech_sets_hold_out_addresses_as_well_as_wording():
    train, held = speech_sets()
    assert (len(train), len(held)) == (384, 160)
    for rows in (train, held):
        assert all((a[0], b[0]) == ("direct", "relay") for a, b in zip(rows[::2], rows[1::2], strict=True))
        assert len({s for _, s in rows}) == len(rows)
        assert not any("{" in s or "}" in s for _, s in rows)
        for ending in ("", "！", "。 "):
            with pytest.raises(ValueError, match="overlap"):
                speech_sets([rows[-1][1] + ending])
    assert all(any(key in s for key in ("二层", "大堂", "控制器七", "书房")) for _, s in held)
    assert not any(any(key in s for key in ("二层", "大堂", "控制器七", "书房")) for _, s in train)


def test_standard_and_quoted_commands_share_the_operation():
    train, held = speech_sets()
    for rows in (train, held):
        for _, text in rows:
            assert any(verb in text for verb in ("接通", "闭合", "合上", "断开"))
    assert all(a[1] in b[1] for a, b in zip(train[::24], train[1::24], strict=True))

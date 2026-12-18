import numpy as np
import probe_lamp_direction as study
import pytest

NAMES = ("大堂灯", "楼梯灯", "后门灯1", "吊灯2")


def test_design():
    lamps, speech = study.examples(NAMES)
    assert len(lamps) == 708 and len(speech) == 700
    assert len({text for _, text, *_ in lamps} & {text for _, _, text, *_ in speech}) == 0
    assert [i for i, *_ in speech] == list(range(1, 1400, 2))


def test_feature_contract():
    with pytest.raises(ValueError, match="representations"):
        list(study.study(NAMES, np.zeros((20, 3, 4096)), np.zeros((120, 3, 4096))))


def test_never_fit_on_held_or_office_requests(monkeypatch):
    seen = []
    lamp = np.broadcast_to(np.arange(708)[:, None, None], (708, 3, 4096))
    speech = np.arange(1400) + 10000
    speech[-120::2] = np.arange(648, 708)
    pause = np.broadcast_to(speech[:, None, None], (1400, 3, 4096))

    def fit(x, labels, ridge):
        assert list(x[:, 0]) == [*range(432), *range(10001, 10960, 2)]
        assert len(labels) == len(x)
        seen.append(len(x))
        return len(seen)

    monkeypatch.setattr(study, "fit", fit)
    monkeypatch.setattr(study, "classify", lambda x, j: [("on" if j == 1 else "hold", .1)] * len(x))
    result = list(study.study(NAMES, lamp, pause))
    assert seen == [912] * 3 and len(result) == 496
    assert {guess for *_, guess in result} == {"hold"}
    speech[-2] = 999
    with pytest.raises(ValueError, match="different frozen"):
        list(study.study(NAMES, lamp, pause))

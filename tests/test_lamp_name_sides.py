import pytest
from home_lamp_name_sides import representations


def test_pairing_preserves_original_and_only_uses_the_outside_tokens():
    np = pytest.importorskip("numpy")
    from home_lamp_name_context import context

    text = "小夜灯的电源"
    values = np.eye(len(text))
    offsets = [(i, i + 1) for i in range(len(text))]
    original = context(text, "小夜灯", offsets, values)
    results = representations(text, "小夜灯", offsets, values)
    assert all(np.array_equal(v, original) for v in results)
    assert representations("灯和灯", "灯", offsets, values) is None
    assert representations(text, text, offsets, values) is None

    text = "关电源给顶灯"
    results = representations(text, "顶灯", offsets, values)
    assert np.array_equal(results[0], context(text, "顶灯", offsets, values))
    assert np.array_equal(results[1][2], values[:4].mean(axis=0))
    assert np.array_equal(results[2][0], values[:4].mean(axis=0))
    assert np.array_equal(results[3][2], values[3])
    assert not np.any(np.stack(results)[:, :, 4:])


def test_middle_name_excludes_subwords_touching_its_edges():
    np = pytest.importorskip("numpy")
    text = "电源给筒灯关下"
    tokens = np.eye(5)
    ranges = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 7)]
    variants = representations(text, "筒灯", ranges, tokens)
    assert not np.any(np.stack(variants)[:, :, 2:4])
    assert np.array_equal(variants[1][2], tokens[:2].mean(axis=0))
    assert np.array_equal(variants[3][2], tokens[1])
    assert all(np.array_equal(x[1], tokens[4]) for x in variants)
    with pytest.raises(ValueError):
        representations(text, "筒灯", ranges, tokens[:-1])

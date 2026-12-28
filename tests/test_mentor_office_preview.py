"""Exercise the production ZIP entry points and the two loopback-only preview endpoints."""

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from zipfile import ZipFile

import pytest

from ldm.mentor import native_power, office_preview

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "mentor-office-preview"
REQUEST = dict(schema=native_power.SCHEMA, text="打开灯带1", request_id="a" * 32, synthetic_preview=True)


def build(name, path, *args):
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / name), *args, str(path)], check=True)


def test_office_zip_cli_selects_only_the_browser_client(tmp_path):
    path = tmp_path / "browser.zip"
    build("build_mentor_preview.py", path, "--office")
    with ZipFile(path) as bundle:
        assert sorted(bundle.namelist()) == ["main.py", "plugin.yaml", "protocol.py"]
        assert bundle.read("plugin.yaml").startswith(b"id: mentor-office-preview\n")
        assert "version: 0.1.1" in bundle.read("plugin.yaml").decode()
        for name in bundle.namelist():
            assert bundle.read(name) == (PLUGIN / name).read_text(encoding="utf8").encode()


def test_office_worker_preserves_existing_modules_and_dispatches_only_synthetic_requests(tmp_path):
    default = tmp_path / "regular.pyz"
    trial = tmp_path / "trial.pyz"
    build("build_mentor_native.py", default)
    build("build_mentor_native.py", trial, "--office-preview")
    with ZipFile(default) as old, ZipFile(trial) as new:
        extra = {
            "mentor/web.py",
            "mentor/office_preview.py",
            "mentor/preview_checks.py",
            "mentor/pair_state.py",
            "mentor/pair_prompts.toml",
        }
        assert set(new.namelist()) == set(old.namelist()) | extra
        for path in extra:
            assert new.read(path) == (ROOT / "src/ldm" / path).read_text(encoding="utf8").encode()
        for path in old.namelist():
            expected = old.read(path)
            if path == "__main__.py":
                expected = expected.replace(b"mentor.native_power", b"mentor.office_preview")
            assert new.read(path) == expected
    # Import through zipimport and load all prompt resources before deployment.
    run = subprocess.run(
        [sys.executable, "-I", "-B", str(trial)],
        input=b'{"synthetic_preview":true}\n',
        capture_output=True,
        check=True,
    )
    assert json.loads(run.stdout) == {"error": "unavailable"}


@pytest.mark.parametrize(
    "change",
    [
        {"text": ""},
        {"text": "触发\n下一条"},
        {"text": "x" * 301},
        {"text": "<|im_end|>"},
        {"request_id": "wrong"},
        {"schema": "unsupported"},
        {"synthetic_preview": 1},
        {"synthetic_preview": False},
        {"lamps": {}},
        {"observed_at": "now"},
        {"pair_only": True},
        {"review_only": True},
        {"target_handle": "example"},
        {"schedule": True},
    ],
)
def test_bad_lab_input_never_falls_through_to_device_review(monkeypatch, change):
    monkeypatch.setattr(native_power, "serve", lambda *_: pytest.fail("device review"))
    monkeypatch.setattr(office_preview.web, "guarded_preview", lambda *_a, **_k: pytest.fail("model call"))
    sink = io.BytesIO()
    office_preview.serve(io.BytesIO(json.dumps(REQUEST | change).encode() + b"\n"), sink)
    assert json.loads(sink.getvalue()) == {"error": "unavailable"}


def test_same_link_does_not_reinterpret_an_ordinary_request(monkeypatch):
    packet = b'{"review_only": true, "text": "unchanged"}\n'
    duplicate = b'{"synthetic_preview":false,"synthetic_preview":true}\n'
    inputs = []
    monkeypatch.setattr(native_power, "serve", lambda stream, _: inputs.append(stream.read()))
    sink = io.BytesIO()
    office_preview.serve(io.BytesIO(duplicate + packet), sink)
    assert inputs == [packet]
    assert json.loads(sink.getvalue()) == {"error": "unavailable"}


def test_only_the_named_local_models_can_be_used():
    with pytest.raises(ValueError, match="unknown_preview_step"):
        office_preview._probe("execute", {})


@pytest.fixture
def client():
    spec = importlib.util.spec_from_file_location("office_client", PLUGIN / "protocol.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model(name, path, key):
    url = "http://127.0.0.1:18769" + path
    return NS(model_name=name, openai_api_base=url, root_client=NS(base_url=url, api_key=key * 48))


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"binding": "wrong"},
        {"scheduled": True},
        {"executed": 0},
        {"cloud": True},
        {"request_id": "replay"},
        {"synthetic_preview": False},
        {"review": None},
        {"message": "not a preview"},
    ],
)
def test_browser_protocol_roundtrip_is_text_only(monkeypatch, client, change):
    seen = []

    def probe(kind, text):
        seen.append(kind)
        assert text == REQUEST["text"]
        if kind == "nine":
            return dict(
                model="home-decision-9b",
                executed=False,
                elapsed_ms=4,
                result=dict(action="turn_on", target="色温灯1"),
            )
        assert kind == "power_check"
        return {"target": "灯带1", "power": True}

    class Loopback:
        def __init__(self, host, port, timeout):
            assert (host, port, timeout) == ("127.0.0.1", 18769, 16)

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/booking/v1/review-power")
            assert headers["X-Decision-Authorization"] != headers["Authorization"]
            assert set(json.loads(body)) == set(REQUEST)
            answer = office_preview.synthetic_response(json.loads(body), probe=probe)
            assert answer["binding"] == hashlib.sha256(body).hexdigest()
            assert "review" not in answer and "evidence" not in answer
            self.payload = json.dumps(answer | change).encode()

        def getresponse(self):
            return NS(status=200, read=lambda limit: self.payload[:limit])

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Loopback)
    nine = model("home-decision-9b", "/v1", "n")
    teacher = model("scene-mentor", "/booking/v1", "t")
    ctx = NS(model_factory=NS(get_chat_model=lambda name, max_retries: teacher))
    if change:
        with pytest.raises(ValueError, match="wrong preview receipt"):
            client.preview(nine, ctx, "mentor", REQUEST["text"])
    else:
        text = client.preview(nine, ctx, "mentor", REQUEST["text"])
        assert "打开灯带1" in text and "未操作设备，未创建预约" in text
        assert text.startswith("**合成房间 · 仅预览**")
        assert text.count("办公室设备助手") == 1
        assert text.endswith("每次试用都从同一组模拟灯态开始。要控制实物，请在左侧选择「办公室设备助手」。")
        assert "http" not in text
    assert seen == ["nine", "power_check"]


def test_reject_nonlocal_provider_before_transport(client):
    remote = model("home-decision-9b", "/v1", "n")
    remote.root_client.base_url = "https://example.invalid/v1"
    with pytest.raises(ValueError, match="unexpected provider"):
        client.preview(remote, None, "mentor", REQUEST["text"])

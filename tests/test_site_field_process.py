"""The warm CLI still authenticates each turn and never resubmits a lost write."""

import hashlib
import json
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from site_field_process import NativeFieldProcess


@pytest.fixture
def native_worker(tmp_path):
    # Exercise real process pipes, the deployed request loop and native CLI-shaped
    # stdin/stdout. Only the site monitor and the native lamp are synthetic.
    archive = tmp_path / "field.zip"
    archive.write_bytes(b"reviewed fixture")
    grant = tmp_path / "grant.json"
    grant.write_text(json.dumps({"target": {"gateway_identity": "bound"}, "interface": "read-only-iface"}))
    cli = tmp_path / "field_cli.py"
    cli.write_text(textwrap.dedent("""
        import importlib.util, json, os, sys, types
        from pathlib import Path
        from types import SimpleNamespace
        spec = importlib.util.spec_from_file_location("wrapper", WRAPPER)
        wrapper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrapper)
        pkg = types.ModuleType("ldm")
        pkg.__path__ = []
        sys.modules["ldm"] = pkg
        root = Path(sys.argv[-1]).parent
        class Monitor:
            def __init__(self, config, *, track_interfaces):
                assert track_interfaces is True
                assert config["interface"] is None
                self.n = 0
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def reader(self):
                self.n += 1
                return self.n
        sys.modules["site_lamp_status"] = SimpleNamespace(RegisteredGatewayMonitor=Monitor,
            approval_active=lambda cfg: not (root/"revoked").exists())
        field = SimpleNamespace(_reader=lambda policy: "original")
        def main(args):
            if sys.stdin.readline().strip() != "fixture-secret":
                print('{"error_code":"lamp_denied"}')
                return 1
            if args == ["lost"]:
                with (root/"writes").open("a") as f: f.write("1")
                os._exit(13)
            print(json.dumps({"reader": field._reader(SimpleNamespace(gateway_identity=args[-1])),
                              "pid": os.getpid()}))
            return 0
        field.main = main
        sys.exit(wrapper.serve(field, Path(sys.argv[1]), sys.argv[2], Path(sys.argv[-1])))
    """).replace("WRAPPER", repr(str(ROOT / "packaging/office-windows/field_cli.py"))))
    prefix = [sys.executable, "-B", str(cli), str(archive), hashlib.sha256(archive.read_bytes()).hexdigest()]
    with NativeFieldProcess(prefix, grant) as worker:
        def request(arg, token=b"fixture-secret"):
            return worker.run_command([*prefix, arg], input=token + b"\n", capture_output=True, timeout=8)
        yield request


def test_rechecks_identity_token_and_approval_per_command(native_worker, tmp_path):
    a = json.loads(native_worker("bound").stdout)
    assert a["reader"] == 1
    assert native_worker("bound", b"wrong").returncode == 1
    b = json.loads(native_worker("bound").stdout)
    assert b == {"pid": a["pid"], "reader": 2}
    assert json.loads(native_worker("outside").stdout)["reader"] == "original"
    (tmp_path / "revoked").touch()
    assert native_worker("bound").returncode == 1


def test_lost_native_reply_is_never_replayed(native_worker, tmp_path):
    with pytest.raises(ValueError, match="Missing native"):
        native_worker("lost")
    assert (tmp_path / "writes").read_text() == "1"
    assert native_worker("bound").returncode == 0
    assert (tmp_path / "writes").read_text() == "1"


def test_changed_archive_is_not_used(native_worker, tmp_path):
    assert native_worker("bound").returncode == 0
    (tmp_path / "field.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Missing native"):
        native_worker("bound")

"""Produce the pinned office launcher with a single replay-validation overlay."""

from hashlib import sha256
from textwrap import indent

LAUNCHER = "1b45569768a6ea4b96b8e2785d4b7522bc7eb1492aa2d257f2d7f52d673d31e1"
ORIGINAL = "e32685449d0884e0411b36dc1ed63d709196ffd49501c4f31d0fc1ad44540635"
CANDIDATE = "0e6fbbd9904ad8ea64cf90e7ab8e943d44a7b33464d21c63ed9ba18720bab7a3"
ANCHOR = b"                import moss_harness as _stream_host"


def block() -> str:
    """Resolve the original first and change only the history package's search path."""
    return f'''import octop.infra.history as _history_pkg
_rec_name = "octop.infra.history.recorder"
_rec_prior = _read_root.parent / "office-context-r1244/packages/octop/infra/history/recorder.py"
_rec_dir = _read_root.parent / "office-recorder-{CANDIDATE[:16]}"
_rec_file = _rec_dir / "recorder.py"
if not sys.dont_write_bytecode or _rec_name in sys.modules:
    raise RuntimeError("expected a fresh office recorder")
_rec_spec = _read_find(_rec_name)
if (not _rec_spec or _rec_spec.origin != str(_rec_prior)
        or _rec_prior.resolve(strict=True) != _rec_prior
        or _read_digest(_rec_prior.read_bytes()).hexdigest() != "{ORIGINAL}"):
    raise RuntimeError("unexpected office recorder base")
if (_rec_file.resolve(strict=True) != _rec_file or list(_rec_dir.iterdir()) != [_rec_file]
        or _read_digest(_rec_file.read_bytes()).hexdigest() != "{CANDIDATE}"):
    raise RuntimeError("unexpected office recorder overlay")
_history_pkg.__path__.insert(0, str(_rec_dir))
_rec_spec = _read_find(_rec_name)
if not _rec_spec or _rec_spec.origin != str(_rec_file):
    raise RuntimeError("unexpected office recorder import")
'''


def build(launcher: bytes) -> bytes:
    if sha256(launcher).hexdigest() != LAUNCHER or launcher.count(ANCHOR) != 1:
        raise ValueError("unexpected office launcher")
    result = launcher.replace(ANCHOR, indent(block(), " " * 16).encode() + ANCHOR)
    compile(result, "office-web.py", "exec")
    return result

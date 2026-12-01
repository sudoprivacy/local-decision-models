"""Run the native field executor from the office's separately reviewed release."""

import hashlib
import importlib
import sys
from pathlib import Path

archive, expected, *args = sys.argv[1:]
if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != expected:
    raise SystemExit("Field executor digest mismatch")
sys.path.insert(0, archive)

raise SystemExit(importlib.import_module("ldm.lamp_control").main(args))

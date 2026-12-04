"""Lifetime of a site-owned employee registration."""

import math
import time
from pathlib import Path


def approval_active(config):
    """Accept a finite window or a separately issued, revocable site registration."""
    expiry = config.get("expires_at")
    if "grant_lifetime" not in config:
        return type(expiry) in (int, float) and math.isfinite(expiry) and time.time() < expiry
    if config["grant_lifetime"] != "until_revoked" or expiry is not None:
        return False
    try:
        digest = config["approval_digest"]
        return (len(digest) == 64 and bytes.fromhex(digest).hex() == digest
                and Path(config["approval_file"]).read_bytes() == digest.encode("ascii"))
    except (KeyError, OSError, TypeError, ValueError):
        return False

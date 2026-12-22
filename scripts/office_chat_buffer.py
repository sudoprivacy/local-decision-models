"""Coalesce small loopback chat responses without changing connection lifetime."""

import argparse
import hashlib
from pathlib import Path

SOURCE_SHA256 = "053f8086c643c6204caae8ad6dde45d3334e9066cce195f5b4d17f22649a1b82"


def build(source: bytes) -> bytes:
    """Change only output buffering on the separately distributed DGX adapter."""
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("unreviewed chat adapter")
    code = source.decode("utf-8")
    handler = "class Handler(BaseHTTPRequestHandler):"
    send = "        self.wfile.write(body)"
    if code.count(handler) != 1 or code.count(send) != 1:
        raise ValueError("unexpected chat adapter layout")

    # BaseHTTPRequestHandler writes the headers and the payload separately.
    # Keep HTTP/1.0 and its normal connection close. Flush before the handler
    # returns, including on error replies. Larger bodies may span writes.
    code = code.replace(handler, handler + "\n    wbufsize = 8192\n")
    code = code.replace(send, send + "\n        self.wfile.flush()")
    compile(code, "<office-chat-buffer>", "exec")
    return code.encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    candidate = build(args.original.read_bytes())
    with args.output.open("xb") as out:
        out.write(candidate)
    print(hashlib.sha256(candidate).hexdigest())

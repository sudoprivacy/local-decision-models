"""Build a loopback chat adapter that can reuse one socket for a scene/room pair.

The original SudoEdge adapter remains separately distributed. Only change the
HTTP envelope of a successful non-streamed catalog reply. Never cache a score,
request, credential, user, or authorization decision across requests.
"""

import argparse
import hashlib
import inspect
from pathlib import Path

SOURCE_SHA256 = "053f8086c643c6204caae8ad6dde45d3334e9066cce195f5b4d17f22649a1b82"


def allow_room_followup(handler, *, status, schema, streaming):
    """One bounded idle wait after a completely read and authorized POST."""
    return (
        status == 200
        and schema == "residential.scene.catalog.v1"
        and streaming is False
        and handler.path == "/v1/chat/completions"
        and handler.command == "POST"
        and handler.request_version == "HTTP/1.1"
        and handler.protocol_version == "HTTP/1.0"
        and not getattr(handler, "_paired_once", False)
        and not handler.headers.defects
        and len(handler.headers.get_all("Host", ())) == 1
        and len(handler.headers.get_all("Authorization", ())) == 1
        and [v.lower().strip() for v in handler.headers.get_all("Connection", ())] == ["keep-alive"]
        and not any(k in handler.headers for k in ("Expect", "Upgrade", "Proxy-Connection", "Trailer"))
    )


def _change(source, before, after):
    if source.count(before) != 1:
        raise ValueError("unexpected chat adapter layout")
    return source.replace(before, after)


def build(source: bytes) -> bytes:
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("unreviewed chat adapter")
    code = source.decode("utf-8")
    code = _change(
        code, "class Handler(BaseHTTPRequestHandler):",
        inspect.getsource(allow_room_followup) + '''

class Handler(BaseHTTPRequestHandler):
    # Flush the headers and short catalog body together before reading again.
    # Keep the base HTTP/1.0 parser and its close-by-default error handling.
    wbufsize = MAX_OUTPUT + 4096''',
    )
    code = _change(
        code, 'def answer(self, status, body, mime="application/json"):\n        self.send_response(status)',
        '''def answer(self, status, body, mime="application/json", *, pair=False):
        if pair:
            self._paired_once = True
            self.protocol_version = "HTTP/1.1"
            try:
                self.send_response(status)
                self.send_header("Connection", "keep-alive")
            finally:
                self.protocol_version = "HTTP/1.0"
        else:
            self.send_response(status)''',
    )
    code = _change(
        code, "        self.wfile.write(body)",
        '''        self.wfile.write(body)
        if pair:
            self.wfile.flush()
            self.connection.settimeout(6)''',
    )
    code = _change(
        code, '                size = int(self.headers.get("Content-Length", "0"))',
        '''                lengths = self.headers.get_all("Content-Length", ())
                if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                        or not re.fullmatch(r"[0-9]+", lengths[0])):
                    raise ValueError("invalid request length")
                size = int(lengths[0])''',
    )
    code = _change(
        code, "                query = json.loads(self.rfile.read(size))",
        '''                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError("incomplete request body")
                query = json.loads(data)''',
    )
    code = _change(
        code, "                self.answer(upstream.status, reply, upstream.headers.get_content_type())",
        '''                pair = allow_room_followup(self, status=upstream.status, schema=schema,
                                             streaming=turn.get("stream"))
                self.answer(upstream.status, reply, upstream.headers.get_content_type(), pair=pair)''',
    )
    compile(code, "<office-chat-pair>", "exec")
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

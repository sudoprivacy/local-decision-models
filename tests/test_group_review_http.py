"""Exercise the authenticated employee HTTP route and the separate model worker together."""
from contextlib import ExitStack
from http.client import HTTPConnection
from http.server import HTTPServer
import json
from pathlib import Path
import socketserver
import sys
import tempfile
import unittest
from threading import Thread
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from home_decision_provider import Handler, MODEL, Scorer
from home_resident_group_review import SCHEMA
from home_trained_group_review import GroupReviewHandler


@unittest.skipUnless(hasattr(socketserver, "UnixStreamServer"), "Run the worker socket on Linux")
class GroupReviewHTTPTests(unittest.TestCase):
    def test_employee_review_route(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        tmp_path = Path(temp)
        path = tmp_path / "review.sock"
        frame = {"observed_at": "2026-12-15T13:30:00+00:00",
                 "lamps": [{"label": "A", "name": "窗前灯"}, {"label": "B", "name": "吊灯"}]}
        raw = "  吊灯先别开。  "
        result = {"schema": SCHEMA, "model": MODEL, "mode": "advice", "observed_at": frame["observed_at"],
                  "scope": "unverified", "goals": {}, "executed": False, "inference_ms": 3}
        received = []
        def answer(observation, text):
            received.append((observation, text))
            return result

        with ExitStack() as resources:
            worker = resources.enter_context(socketserver.UnixStreamServer(str(path), GroupReviewHandler))
            worker.review = answer
            api = resources.enter_context(HTTPServer(("127.0.0.1", 0), Handler))
            api.authorization = b"Bearer fixture"
            api.score = object.__new__(Scorer)
            api.score.args = SimpleNamespace(trained_group_review_socket=path)
            for server in (worker, api):
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                resources.callback(thread.join)
                resources.callback(server.shutdown)
            def post(token):
                conn = HTTPConnection("127.0.0.1", api.server_port, timeout=5)
                body = {"model": MODEL, "messages": [
                    {"role": "system", "content": SCHEMA + "\n" + json.dumps(frame)},
                    {"role": "user", "content": raw}]}
                try:
                    conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": token, "Content-Type": "application/json"})
                    reply = conn.getresponse()
                    return reply.status, json.loads(reply.read())
                finally:
                    conn.close()
            assert post("Bearer unknown")[0] == 401
            assert received == []
            status, data = post("Bearer fixture")
            assert status == 200
            assert json.loads(data["choices"][0]["message"]["content"]) == result
            assert received == [(frame, raw)]
            api.score.args.trained_group_review_socket = tmp_path / "missing.sock"
            assert post("Bearer fixture")[0] == 503
            assert received == [(frame, raw)]

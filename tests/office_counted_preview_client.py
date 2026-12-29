"""Run the real preview middleware in a separate MossWork venv using a pipe-only fixture."""

import asyncio
import http.client
import importlib.util
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch


def load_plugin():
    root = Path(__file__).resolve().parents[1] / "plugins" / "mentor-office-preview"
    spec = importlib.util.spec_from_file_location(
        "fixture_preview", root / "main.py", submodule_search_locations=[str(root)]
    )
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plugin
    spec.loader.exec_module(plugin)
    return plugin


class Pipe:
    def __init__(self, host, port, timeout):
        if (host, port, timeout) != ("127.0.0.1", 18769, 16):
            raise ValueError("non_fixture_host")

    def request(self, method, path, body, headers):
        assert (method, path) == ("POST", "/booking/v1/review-power")
        assert headers["Authorization"] == "Bearer " + "t" * 48
        assert headers["X-Decision-Authorization"] == "Bearer " + "n" * 48
        print(json.dumps({"payload": json.loads(body)}), flush=True)
        self.data = sys.stdin.buffer.readline(65537)

    def getresponse(self):
        return NS(status=200, read=lambda limit: self.data[:limit])

    def close(self):
        pass


def model(name, suffix, key):
    base = "http://127.0.0.1:18769" + suffix
    return NS(model_name=name, openai_api_base=base, root_client=NS(base_url=base, api_key=key * 48))


async def run():
    with TemporaryDirectory() as home:
        os.environ["MOSSWORK_HOME"] = home
        plugin = load_plugin()
        data = dict(mode="synthetic-only", actor="fixture", agent="preview", thread="test", mentor="local")
        (Path(home) / "mentor-office-preview.private.json").write_text(json.dumps(data), encoding="utf8")

        def mentor(ref, max_retries):
            assert (ref, max_retries) == ("local", 0)
            return model("scene-mentor", "/booking/v1", "t")

        middleware = plugin.OfficePreview(NS(model_factory=NS(get_chat_model=mentor)))
        with patch.object(http.client, "HTTPConnection", Pipe):
            for idx, line in enumerate(sys.stdin.buffer):
                text, mode = json.loads(line)
                message = plugin.HumanMessage(content=text, id=str(idx))
                cfg = dict(user="fixture", agent_id="preview", thread_id="test")
                if mode == "other":
                    cfg["user"] = "someone_else"
                elif mode == "cron":
                    cfg["mosswork_cron_occurrence"] = "not_a_turn"
                else:
                    assert mode == "turn"
                req = NS(
                    runtime=NS(configurable=cfg),
                    model=model("home-decision-9b", "/v1", "n"),
                    state={"messages": [message]},
                )
                answer = await middleware.awrap_model_call(req, None)
                (reply,) = answer.result
                print(json.dumps({"text": reply.content}), flush=True)


if __name__ == "__main__":
    asyncio.run(run())

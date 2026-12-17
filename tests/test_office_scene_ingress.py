"""Contract check with paired checkouts of the office plugin, SudoEdge and DGX provider."""
import importlib.util
import json
import os
import sys
import threading
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@contextmanager
def serving(handler, **settings):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        vars(server).update(settings)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def load_module(monkeypatch, name, file, package=False):
    spec = importlib.util.spec_from_file_location(
        name, file, submodule_search_locations=[str(file.parent)] if package else None
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def paired_scene_service(tmp_path, monkeypatch):
    edge = os.environ.get("LDM_SCENE_INGRESS_ROOT")
    scorer = os.environ.get("LDM_SCENE_PROVIDER_ROOT")
    if not edge or not scorer:
        pytest.skip("Set LDM_SCENE_INGRESS_ROOT and LDM_SCENE_PROVIDER_ROOT for the paired services")
    import httpx
    from langchain_openai import ChatOpenAI

    monkeypatch.syspath_prepend(str(Path(scorer) / "scripts"))
    provider = load_module(monkeypatch, "paired_provider", Path(scorer) / "scripts/home_decision_provider.py")
    ingress = load_module(monkeypatch, "paired_ingress", Path(edge) / "scripts/home-decision-chat.py")
    cfg = tmp_path / "route.json"
    route = {"baseUrl": "http://127.0.0.1:3000/v1", "apiKey": "inner-test"}
    cfg.write_text(json.dumps({"auth_modes": {"api-key": {"sudorouter": route}}}))
    engine = provider.Scorer.__new__(provider.Scorer)
    with serving(provider.Handler, score=engine, authorization=b"Bearer inner-test") as upstream:
        # Replace only the router's socket destination. Keep both HTTP endpoints and SDK intact.
        class Router:
            def open(self, req, timeout):
                assert req.full_url == "http://127.0.0.1:3000/v1/chat/completions"
                req.full_url = upstream + "/v1/chat/completions"
                return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=5)

        with serving(ingress.Handler, auth=b"Bearer outer-test", mentor_auth=None,
                     router_config=cfg, opener=Router()) as url, httpx.Client(trust_env=False) as client:
            sdk = ChatOpenAI(model=provider.MODEL, base_url=url + "/v1", api_key="outer-test",
                             timeout=5, max_retries=0, http_client=client)

            yield ingress, engine, sdk


def test_title_review_crosses_both_authenticated_http_handlers(paired_scene_service, monkeypatch):
    ingress, engine, sdk = paired_scene_service
    source = Path(__file__).resolve().parents[1] / "plugins/office-lamp/main.py"
    app = load_module(monkeypatch, "paired_employee", source, True)
    from paired_employee.office_scene_plan import catalog, direct_approval_key

    scene = dict(id="closing", name="晚间闭馆", description="闭馆时关闭灯光", revision="a" * 64, steps=[])
    policy = dict(actor="tester", thread="thread", registered_scenes=[scene], scene_booking={"mentor_model": "m"})
    policy["direct_scene_approvals"] = {"closing": direct_approval_key(policy, "closing", scene["revision"],
                                                                      scene["description"])}
    title, = catalog(policy)["scenes"]
    engine.args = SimpleNamespace(purpose_adapter="fixture")
    seen = []

    def vote(specs, role):
        assert role == "purpose" and len(specs) == 2
        assert all(s["员工原话"] == s["已登记场景"] == title["name"] for s, _, _ in specs)
        seen.append(role)
        return iter(("operate", "operate")), 7

    engine.option_votes = vote
    request = SimpleNamespace(model=SimpleNamespace(
        model_name=sdk.model_name, openai_api_base="http://127.0.0.1:18769/v1", invoke=sdk.invoke))
    ctx = Mock()

    def local():
        return app.local_scene_name_review(request, policy, title["name"], title)

    assert app.office_booking.confirm_scene_now(title["name"], title, ctx, policy, local_review=local)
    assert not ctx.model_factory.get_chat_model.called and seen == ["purpose"]
    monkeypatch.setattr(ingress, "RESIDENTIAL_SCHEMAS",
                        ingress.RESIDENTIAL_SCHEMAS - {"residential.scene.name_review.v1"})
    assert local() is None and seen == ["purpose"]

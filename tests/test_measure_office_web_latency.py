from unittest.mock import Mock

import pytest

from scripts import measure_office_web_latency as web


def connections(monkeypatch, *, keep=True, status=200, body=b'{"checks":{"database":true}}'):
    class Client:
        sock = None

        def request(self, method, path, headers):
            assert method == "GET" and path == "/api/health/ready"
            assert headers == {"Cache-Control": "no-cache", "Accept": "application/json"}
            if not self.sock or not keep:
                self.sock = object()

        def getresponse(self):
            return Mock(status=status, read=Mock(return_value=body))

        def close(self):
            self.sock = None

    create = Mock(side_effect=lambda *args, **kwargs: Client())
    monkeypatch.setattr(web.http.client, "HTTPConnection", create)
    monkeypatch.setattr(web.time, "sleep", lambda _: None)
    return create


@pytest.mark.parametrize("where,port", [("office", 18775), ("forwarded", 18777)])
def test_probe_is_local_and_does_not_follow_redirects(monkeypatch, where, port):
    create = connections(monkeypatch)
    result = web.summarize(web.probe(web.PORTS[where]))
    assert result["all"]["count"] == 15 and result["reused"]["count"] == 10
    assert create.call_count == 5
    for c in create.call_args_list:
        assert c.args == ("127.0.0.1", port) and c.kwargs == {"timeout": 7}


def test_reopened_sockets_are_not_reuse(monkeypatch):
    connections(monkeypatch, keep=False)
    assert web.summarize(web.probe(18775))["reused"] == {"count": 0}


@pytest.mark.parametrize("response", [
    {"status": 302}, {"status": 503}, {"body": b'{"checks":{"database":1}}'},
    {"body": b'{"checks":{"database":false}}'}, {"body": b"<html/>"},
])
def test_bad_responses_do_not_count_as_fast(monkeypatch, response):
    create = connections(monkeypatch, **response)
    with pytest.raises(ValueError):
        web.probe(18775)
    assert create.call_count == 1


def test_reject_unknown_port(monkeypatch):
    create = connections(monkeypatch)
    with pytest.raises(ValueError):
        web.probe(18770)
    create.assert_not_called()


def test_failed_probe_identifies_endpoint_without_response_text(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["check", "forwarded"])
    monkeypatch.setattr(web, "probe", Mock(side_effect=TimeoutError("private error detail")))
    with pytest.raises(SystemExit):
        web.main()
    captured = capsys.readouterr()
    assert "forwarded health check failed (TimeoutError)" in captured.err
    assert "private" not in captured.err and not captured.out


@pytest.mark.parametrize("bad", [{"ok": False}, {"ms": True}, {"ms": -1}, {"ms": float("nan")}, {"steady": 1}])
def test_summary_requires_all_samples(bad):
    samples = [dict(ms=v, steady=v % 3 != 0) for v in range(15)]
    assert web.summarize(samples)["all"]["median_ms"] == 7
    with pytest.raises(ValueError):
        web.summarize(samples[:-1])
    samples[1].update(bad)
    with pytest.raises(ValueError):
        web.summarize(samples)

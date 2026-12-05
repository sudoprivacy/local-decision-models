import http.client
import importlib.util
import json
import threading
import time
from datetime import datetime
from pathlib import Path

from ldm.home_mock import MockGateway
from ldm.yeelight_discovery import Discovery, Gateway

spec = importlib.util.spec_from_file_location(
    "site_lamp_status", Path(__file__).resolve().parents[1] / "scripts/site_lamp_status.py"
)
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


def test_authorized_queries_read_the_bound_gateway_each_time(monkeypatch):
    gateway = Gateway("127.0.0.1", "mock-mac", "mock-did", "mock-pid")
    found = [gateway]
    monkeypatch.setattr(site, "discover_gateways", lambda interface: Discovery(found, 1))
    with MockGateway() as mock, site.ThreadingHTTPServer(("127.0.0.1", 0), site.Handler) as server:
        mock.nodes[0]["roomid"] = 201
        monkeypatch.setattr(site, "YeelightReader", lambda host: mock.reader())
        server.auth = b"Bearer test-status-key"
        server.config = dict(
            actor="user",
            thread="thread",
            expires_at=time.time() + 120,
            gateway_identity=gateway.identity,
            node_id=101,
            room_id=201,
            product_type=mock.nodes[0]["pt"],
        )
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        request = dict(actor="user", thread="thread", request_id="a" * 32)

        def query(data, path="/lamp-status", auth="Bearer test-status-key"):
            conn = http.client.HTTPConnection(*server.server_address, timeout=5)
            try:
                conn.request(
                    "POST",
                    path,
                    json.dumps(data).encode(),
                    {"Authorization": auth, "Content-Type": "application/json"},
                )
                response = conn.getresponse()
                body = response.read()
                return response.status, json.loads(body) if response.status == 200 else None
            finally:
                conn.close()

        try:
            assert query(request, path="/lamp-turn")[0] == 404
            assert query(request, path="/site-observations")[0] == 403
            server.config["read_nodes"] = [
                {"label": "演示", "room_id": 201, "node_id": 101, "product_type": mock.nodes[0]["pt"]}
            ]
            code, full = query(request, path="/room-observation")
            assert code == 200 and full["request_id"] == request["request_id"]
            room_lamp, = full["devices"]
            assert room_lamp["demo_lamp"] is True and room_lamp["product_type"] == mock.nodes[0]["pt"]
            assert not ({"node_id", "gateway_identity", "room_id"} & room_lamp.keys())
            code, readings = query(request, path="/site-observations")
            assert code == 200 and readings["request_id"] == request["request_id"]
            assert [row["label"] for row in readings["devices"]] == ["演示"]
            assert "node_id" not in readings["devices"][0]
            code, names = query(request, path="/named-lamps")
            assert code == 200 and names["lamps"] == [
                {"name": mock.nodes[0]["n"], "bound": True, "online": True, "power": mock.nodes[0]["params"]["p"]}
            ]
            for index, product, wire in ((301, 13, "1-sp"), (302, 7, "1-p")):
                mock.nodes.append(dict(id=index, nt=2, roomid=201, pt=product, o=True, params={wire: True}))
                binding = dict(label=f"Device{index}", node_id=index, room_id=201, product_type=product)
                server.config["read_nodes"].append(binding)
                for raw, expected in ((False, False), (True, True), (1, None)):
                    mock.nodes[-1]["params"]["0-blp"] = raw
                    detailed = query(request, path="/site-observations")[1]["devices"][-1]["state"]
                    assert detailed["backlight_on"] is expected
                    assert detailed["channel_power"]["1"] is True
                    room = query(request, path="/room-observation")[1]["devices"][-1]
                    assert room["state"] == {"channel_power": {"1": True}}
                    extended = query(request, path="/room-property-observation")[1]["devices"][-1]
                    assert extended == {**room, "state": detailed}
                server.config["read_nodes"].pop()
                mock.nodes.pop()
            old_name = mock.nodes[1]["n"]
            mock.nodes[1]["n"] = mock.nodes[0]["n"]
            assert query(request, path="/named-lamps")[1]["lamps"] == []
            mock.nodes[1]["n"] = old_name
            server.config["read_nodes"][0]["room_id"] = 999
            assert query(request, path="/site-observations")[0] == 503
            assert query(request, auth="Bearer wrong")[0] == 403
            assert query({**request, "thread": "unbound"})[0] == 403
            assert query({**request, "node_id": 101})[0] == 400
            mock.nodes[0]["params"]["p"] = False
            code, off = query(request)
            assert code == 200 and off["online"] is True and off["power"] is False
            assert set(off) == {"request_id", "observed_at", "online", "power"}
            assert (
                off["request_id"] == request["request_id"]
                and datetime.fromisoformat(off["observed_at"]).tzinfo
            )
            mock.nodes[0]["params"]["p"] = True
            assert query({**request, "request_id": "b" * 32})[1]["power"] is True
            mock.nodes[0]["o"] = False
            assert query(request)[1]["power"] is None
            mock.nodes[0]["roomid"] = 202
            assert query(request)[0] == 503
            mock.nodes[0]["roomid"] = 201
            found.append(gateway)
            assert query(request)[0] == 503
            server.config["expires_at"] = time.time() - 1
            assert query(request)[0] == 403
            assert mock.mock_commands_sent == 0
        finally:
            server.shutdown()
            worker.join()

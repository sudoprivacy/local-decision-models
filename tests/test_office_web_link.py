import runpy
from pathlib import Path

import pytest


arguments = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "packaging/office-windows/office_link.py")
)["arguments"]


@pytest.mark.parametrize("mode", ["status", "control"])
def test_web_forward_requires_opt_in_and_preserves_existing_routes(mode):
    profile = {"site_ssh": "example-office", "mode": mode}
    previous = arguments(profile)
    web_route = "127.0.0.1:18768:127.0.0.1:18768"
    assert web_route not in previous
    assert arguments({**profile, "forward_web_ui": False}) == previous
    assert arguments({**profile, "forward_web_ui": True}) == [
        *previous[:-1], "-R", web_route, profile["site_ssh"]
    ]
    assert "ExitOnForwardFailure=yes" in previous
    assert "StrictHostKeyChecking=yes" in previous


@pytest.mark.parametrize("value", ["true", 1, None])
def test_web_forward_rejects_ambiguous_opt_in(value):
    with pytest.raises(ValueError, match="boolean"):
        arguments({"site_ssh": "example-office", "mode": "control", "forward_web_ui": value})


@pytest.mark.parametrize("field", ["local_status_port", "local_control_port", "local_model_port"])
def test_web_forward_cannot_share_another_service_port(field):
    with pytest.raises(ValueError, match="conflicts"):
        arguments({"site_ssh": "example-office", "mode": "control", "forward_web_ui": True, field: 18768})

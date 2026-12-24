"""Supervisor start requests: rail calibration flags, refusals and the RPC round trip."""

from pathlib import Path
from typing import Any, Iterator
from unittest.mock import MagicMock

import portal
import pytest

from i2rt.flow_base import flow_base_supervisor as fbs


@pytest.fixture
def popen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    """Replace the process launch, and point the PID file at an empty folder."""
    popen = MagicMock()
    popen.return_value.pid = 42
    popen.return_value.poll.return_value = None
    monkeypatch.setattr(fbs.subprocess, "Popen", popen)
    monkeypatch.setattr(fbs, "_CONTROLLER_PID_FILE", tmp_path / "base-controller.pid")
    return popen


def _controller(**kwargs: Any) -> fbs.ControllerProcess:
    return fbs.ControllerProcess("/venv", "/root", "can0", **kwargs)


def _launched(popen: MagicMock) -> str:
    return popen.call_args.args[0][-1]


@pytest.mark.parametrize("request_", [None, {}, {"rail_meters_per_rad": None}])
def test_no_values_launch_the_controller_defaults(popen: MagicMock, request_: Any) -> None:
    reply = _controller().start(request_)
    assert "--rail" not in _launched(popen)
    assert reply["started"]
    assert reply["rail_meters_per_rad"] is None
    assert reply["rail_total_stroke_m"] is None


def test_values_become_flags_and_are_reported(popen: MagicMock) -> None:
    reply = _controller().start({"rail_meters_per_rad": 0.02, "rail_total_stroke_m": 1.1})
    assert _launched(popen).endswith(" --linear-rail --rail-meters-per-rad 0.02 --rail-total-stroke-m 1.1")
    assert (reply["rail_meters_per_rad"], reply["rail_total_stroke_m"]) == (0.02, 1.1)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), "1; reboot"])
@pytest.mark.parametrize("key", ["rail_meters_per_rad", "rail_total_stroke_m"])
def test_an_invalid_value_is_refused_without_raising(popen: MagicMock, key: str, value: Any) -> None:
    reply = _controller().start({key: value})
    assert not reply["started"]
    assert key in reply["error"]
    popen.assert_not_called()


def test_a_running_child_reports_what_it_was_launched_with(popen: MagicMock) -> None:
    controller = _controller()
    controller.start({"rail_meters_per_rad": 0.02})
    reply = controller.start({"rail_meters_per_rad": 0.03})
    assert reply["already_running"]
    assert reply["rail_meters_per_rad"] == 0.02
    assert popen.call_count == 1


def test_an_external_controller_reports_no_rail_values(popen: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fbs, "_read_controller_pid", lambda: 7)
    reply = _controller().start({"rail_meters_per_rad": 0.02})
    assert reply == {"started": False, "already_running": True, "pid": 7}


def test_no_linear_rail_drops_the_values(popen: MagicMock) -> None:
    reply = _controller(no_linear_rail=True).start({"rail_meters_per_rad": 0.02})
    assert "--rail" not in _launched(popen)
    assert reply["rail_meters_per_rad"] is None


@pytest.fixture
def client(popen: MagicMock) -> Iterator[fbs.FlowBaseSupervisorClient]:
    """A client talking to a supervisor server over a real portal connection."""
    port = portal.free_port()
    server = portal.Server(port)
    server.bind("start", _controller().start)
    server.start(block=False)
    client = fbs.FlowBaseSupervisorClient(port=port)
    yield client
    client.close()
    server.close()


def test_values_survive_the_rpc_and_a_refusal_keeps_the_server_up(
    client: fbs.FlowBaseSupervisorClient, popen: MagicMock
) -> None:
    assert "positive" in client.start(rail_total_stroke_m=-1.0)["error"]
    reply = client.start(rail_meters_per_rad=0.02)
    assert float(reply["rail_meters_per_rad"]) == 0.02
    assert reply["rail_total_stroke_m"] is None
    assert _launched(popen).endswith(" --rail-meters-per-rad 0.02")

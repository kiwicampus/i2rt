"""Linear rail homing: the short move with a configured ratio, and the full stroke that measures it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import List, Optional

import pytest

from i2rt.flow_base import linear_rail_controller as lrc


class FakeRailMotor:
    """Records velocity commands and trips a limit switch after a number of them."""

    def __init__(self, upper_after: Optional[int] = None, lower_after: int = 1):
        self.rail: Optional[lrc.LinearRailController] = None
        self.velocities: List[float] = []
        self.zeroed = False
        self.pos = 3.0
        self._upper_after = upper_after
        self._lower_after = lower_after

    def set_velocity(self, vel: float) -> None:
        self.velocities.append(vel)
        ups = sum(1 for v in self.velocities if v > 0)
        downs = sum(1 for v in self.velocities if v < 0)
        if self.rail is not None:
            self.rail.upper_limit_triggered = self._upper_after is not None and ups >= self._upper_after and downs == 0
            self.rail.lower_limit_triggered = downs >= self._lower_after

    def get_state(self) -> SimpleNamespace:
        return SimpleNamespace(pos=self.pos, vel=2.0)

    def set_zero_position(self) -> None:
        self.zeroed = True
        self.pos = 0.0


def _home(
    monkeypatch: pytest.MonkeyPatch, motor: FakeRailMotor, up_duration: float = 0.1, **kwargs: float
) -> lrc.LinearRailController:
    monkeypatch.setattr(lrc, "set_brake_gpio", lambda engaged: None)
    monkeypatch.setattr(lrc, "HOMING_UP_DURATION", up_duration)
    rail = lrc.LinearRailController(motor, rail_speed=14.0, auto_home=False, **kwargs)
    motor.rail = rail
    rail._initialize_linear_rail()
    return rail


def test_homing_moves_up_for_the_set_time_then_down_to_the_lower_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    motor = FakeRailMotor()
    rail = _home(monkeypatch, motor)
    moves = [v for v in motor.velocities if v != 0.0]
    first_down = next(i for i, v in enumerate(moves) if v < 0)
    assert first_down >= 2, "the 0.1 s move up re-applies its velocity every 50 ms"
    assert all(v == 7.0 for v in moves[:first_down])
    assert all(v == -7.0 for v in moves[first_down:])
    assert motor.velocities[-1] == 0.0
    assert motor.zeroed and rail.initialized


def test_the_upper_limit_ends_the_move_up_early(monkeypatch: pytest.MonkeyPatch) -> None:
    motor = FakeRailMotor(upper_after=1)
    _home(monkeypatch, motor, up_duration=30.0)
    assert [v for v in motor.velocities if v > 0] == [7.0]
    assert motor.zeroed


def test_a_rail_already_at_the_upper_limit_only_moves_down(monkeypatch: pytest.MonkeyPatch) -> None:
    motor = FakeRailMotor()
    monkeypatch.setattr(lrc, "set_brake_gpio", lambda engaged: None)
    rail = lrc.LinearRailController(motor, auto_home=False)
    motor.rail = rail
    rail.upper_limit_triggered = True
    rail._initialize_linear_rail()
    assert not [v for v in motor.velocities if v > 0]
    assert motor.zeroed


def test_a_move_down_that_never_reaches_the_limit_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    motor = FakeRailMotor(lower_after=10**9)
    monkeypatch.setattr(lrc, "set_brake_gpio", lambda engaged: None)
    monkeypatch.setattr(lrc, "HOMING_UP_DURATION", 0.05)
    rail = lrc.LinearRailController(motor, auto_home=False, homing_timeout=0.2)
    motor.rail = rail
    with pytest.raises(RuntimeError, match="moving down"):
        rail._initialize_linear_rail()
    assert not motor.zeroed and motor.velocities[-1] == 0.0


def test_metres_come_from_the_fixed_ratio_once_homed(monkeypatch: pytest.MonkeyPatch) -> None:
    motor = FakeRailMotor()
    monkeypatch.setattr(lrc, "set_brake_gpio", lambda engaged: None)
    unhomed = lrc.LinearRailController(motor, auto_home=False)
    assert unhomed.get_state()["position"]["linear"] is None

    rail = _home(monkeypatch, motor)
    motor.pos = 32.212
    state = rail.get_state()
    assert state["meters_per_rad"] == lrc.RAIL_METERS_PER_RAD == 0.015522
    assert state["position"]["linear"] == pytest.approx(0.50, abs=1e-4)
    assert state["velocity"]["linear"] == pytest.approx(2.0 * 0.015522)


def test_a_configured_ratio_replaces_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    motor = FakeRailMotor()
    rail = _home(monkeypatch, motor, meters_per_rad=0.02)
    motor.pos = 10.0
    assert rail.get_state()["position"]["linear"] == pytest.approx(0.2)


class TravellingRailMotor(FakeRailMotor):
    """Reads one angle while the upper limit is triggered and another at the lower limit."""

    def __init__(self, theta_upper: float, theta_lower: float, upper_after: Optional[int] = 4):
        super().__init__(upper_after=upper_after)
        self._theta_upper = theta_upper
        self._theta_lower = theta_lower

    def get_state(self) -> SimpleNamespace:
        if not self.zeroed:
            self.pos = self._theta_lower if self.rail.lower_limit_triggered else self._theta_upper
        return super().get_state()


def test_a_total_stroke_drives_to_both_limits_and_measures_the_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    motor = TravellingRailMotor(theta_upper=45.0, theta_lower=-5.0)
    # The upper limit needs four commands 50 ms apart, longer than the short move up would last.
    rail = _home(monkeypatch, motor, up_duration=0.01, meters_per_rad=0.02, total_stroke_m=1.0)
    assert len([v for v in motor.velocities if v > 0]) == 4
    assert motor.zeroed and rail.initialized
    assert rail.meters_per_rad == pytest.approx(1.0 / 50.0)
    rail = _home(monkeypatch, TravellingRailMotor(45.0, -5.0), meters_per_rad=0.02, total_stroke_m=0.5)
    assert rail.meters_per_rad == pytest.approx(0.01), "the measured ratio wins over the configured one"


def test_a_total_stroke_without_an_upper_limit_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    motor = TravellingRailMotor(45.0, -5.0, upper_after=None)
    with pytest.raises(RuntimeError, match="moving up"):
        _home(monkeypatch, motor, total_stroke_m=1.0, homing_timeout=0.2)
    assert not motor.zeroed and motor.velocities[-1] == 0.0


def test_limits_at_the_same_angle_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    motor = TravellingRailMotor(3.0, 3.0)
    with pytest.raises(RuntimeError, match="calibration failed"):
        _home(monkeypatch, motor, total_stroke_m=1.0)
    assert not motor.zeroed

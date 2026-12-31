"""A smooth joint path through commands that arrive slower, and less evenly, than the control loop runs."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence, Tuple

import numpy as np

# How fast the least seen arrival delay may grow back (s per s), so a lasting rise in delay is followed.
LAG_DRIFT_PER_S = 0.001
# How much the played clock's speed may differ from the wall's while it settles on its lead.
CLOCK_EASE = 0.02
# The longest step the played clock eases over, so a stalled loop is no one leap.
MAX_EASE_STEP_S = 0.05


@dataclass(frozen=True)
class CommandCurveConfig:
    """Timing of the curve, in seconds."""

    delay_s: float = 0.015  # how far behind the newest command the curve is played
    carry_s: float = 0.05  # how long a command is carried along its velocity once the curve runs past it
    fade_s: float = 0.025  # time constant of the carry's fade, and of the glide that absorbs a correction
    timeout_s: float = 0.1  # silence after which the curve holds where it is


@dataclass
class _Point:
    t: float
    pos: np.ndarray
    vel: np.ndarray
    stamp: Optional[float]


class CommandCurve:
    """Cubic Hermite path through stamped commands, played ``delay_s`` behind the newest one.

    Times given as ``now`` come from one monotonic clock; stamps are the sender's own clock.
    Not thread safe: the owner serialises ``push`` and ``sample``.
    """

    def __init__(self, config: Optional[CommandCurveConfig] = None, passthrough: Sequence[int] = ()) -> None:
        self._config = config or CommandCurveConfig()
        self._delay_s = max(self._config.delay_s, 0.0)
        self._carry_s = max(self._config.carry_s, 0.0)
        self._fade_s = max(self._config.fade_s, 1e-3)
        self._timeout_s = max(self._config.timeout_s, 1e-3)
        # Slots that take the newest command as it is, such as a gripper.
        self._passthrough = list(passthrough)
        self.reset()

    def reset(self) -> None:
        """Forget the path: the next command is taken as it is."""
        self._points: Deque[_Point] = deque()
        self._lag = 0.0  # least delay a stamped command arrived with (now minus stamp)
        self._clock_lag = 0.0  # how far behind ``now`` the path is played
        self._clock_t = 0.0
        self._pushed_t: Optional[float] = None
        self._offset: Optional[np.ndarray] = None
        self._offset_rate: Optional[np.ndarray] = None
        self._glide_t = 0.0
        self._held: Optional[np.ndarray] = None

    def push(self, pos: np.ndarray, vel: np.ndarray, now: float, stamp: Optional[float] = None) -> bool:
        """Take one command; False when it repeats the newest one and changes nothing."""
        pos = np.array(pos, dtype=float)
        vel = np.array(vel, dtype=float)
        if stamp is not None and not (np.isfinite(stamp) and stamp > 0.0):
            stamp = None
        newest = self._points[-1] if self._points else None
        same_size = newest is not None and newest.pos.shape == pos.shape
        repeat = same_size and stamp is not None and stamp == newest.stamp
        if repeat and np.array_equal(newest.pos, pos) and np.array_equal(newest.vel, vel):
            return False

        age = now - self._pushed_t if self._pushed_t is not None else np.inf
        # Where the output is now, so the change this command brings glides in and is never a step.
        was = self._output(now) if same_size else None
        if repeat:
            # The sender moved its target for the same stamp: the newest point takes the new values.
            newest.pos, newest.vel = pos, vel
        else:
            t = stamp if stamp is not None else now - self._lag
            # A new run, a stamp out of order or a long gap: the path starts over at this command.
            if newest is None or not same_size or age > self._timeout_s or not 0.0 < t - newest.t <= self._timeout_s:
                self._points.clear()
                t = stamp if stamp is not None else now
                self._lag = now - t
                self._clock_lag = self._lag + self._delay_s
                self._clock_t = now
            elif stamp is not None:
                # A command that comes later than the others uses up some of the lead and never moves the clock.
                self._lag = min(self._lag + age * LAG_DRIFT_PER_S, now - stamp)
            self._points.append(_Point(t, pos, vel, stamp))
        self._held = None
        self._pushed_t = now
        self._offset = None
        if was is not None:
            now_pos, now_vel = self._path(now)
            self._offset = was[0] - now_pos
            self._offset_rate = was[1] - now_vel
            self._glide_t = now
        return True

    def sample(self, now: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Position and velocity to command at ``now``; None before the first command."""
        if not self._points:
            return None
        if self._held is None and now - self._pushed_t > self._timeout_s:
            self._held = self._output(now)[0]
        if self._held is None:
            # The played clock eases toward its lead behind the sender, never jumping.
            dt = min(max(now - self._clock_t, 0.0), MAX_EASE_STEP_S)
            self._clock_t = now
            ease = CLOCK_EASE * dt
            self._clock_lag += min(max(self._lag + self._delay_s - self._clock_lag, -ease), ease)
        pos, vel = self._output(now)
        return pos, vel

    def _output(self, now: float) -> Tuple[np.ndarray, np.ndarray]:
        """The path plus what is left of the last correction; the newest command on passthrough slots."""
        newest = self._points[-1]
        if self._held is not None:
            pos, vel = self._held.copy(), np.zeros_like(self._held)
        else:
            pos, vel = self._path(now)
            if self._offset is not None:
                # The correction returns to nothing, critically damped from its own rate.
                w = 1.0 / self._fade_s
                t = max(now - self._glide_t, 0.0)
                decay = np.exp(-w * t)
                swing = self._offset_rate + w * self._offset
                pos = pos + (self._offset + swing * t) * decay
                vel = vel + (self._offset_rate - w * swing * t) * decay
        pos[self._passthrough] = newest.pos[self._passthrough]
        vel[self._passthrough] = newest.vel[self._passthrough]
        return pos, vel

    def _path(self, now: float) -> Tuple[np.ndarray, np.ndarray]:
        """The commanded path at the played clock, without any correction."""
        clock = max(now - self._clock_lag, self._points[0].t)
        while len(self._points) > 2 and self._points[1].t <= clock:
            self._points.popleft()
        a = self._points[0]
        b = self._points[1] if len(self._points) > 1 else a
        if clock >= b.t:
            # Past the newest command: carried along its velocity, then fading to rest.
            since = clock - b.t
            carried = min(since, self._carry_s)
            keep = np.exp((carried - since) / self._fade_s)
            ahead = carried + self._fade_s * (1.0 - keep)
            return b.pos + b.vel * ahead, b.vel * keep

        h = b.t - a.t
        u = (clock - a.t) / h
        moved = b.pos - a.pos
        # Joints sent without a velocity at either end follow the straight line between the two.
        unguided = (a.vel == 0.0) & (b.vel == 0.0)
        m0 = np.where(unguided, moved, a.vel * h)
        m1 = np.where(unguided, moved, b.vel * h)
        u2, u3 = u * u, u * u * u
        pos = (2 * u3 - 3 * u2 + 1) * a.pos + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * b.pos + (u3 - u2) * m1
        vel = ((6 * u2 - 6 * u) * (a.pos - b.pos) + (3 * u2 - 4 * u + 1) * m0 + (3 * u2 - 2 * u) * m1) / h
        # Kept between the two commands, so never off the commanded path; at rest where that binds.
        low, high = np.minimum(a.pos, b.pos), np.maximum(a.pos, b.pos)
        bound = (pos < low) | (pos > high)
        return np.clip(pos, low, high), np.where(bound, 0.0, vel)

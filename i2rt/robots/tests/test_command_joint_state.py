"""command_joint_state hands the control loop a whole command, never one still being filled in."""

import threading
from types import SimpleNamespace
from typing import Any, List, Tuple

import numpy as np

from i2rt.robots.motor_chain_robot import JointCommands, MotorChainRobot

N_JOINTS = 6


class _SpyRobot(MotorChainRobot):
    """Records, for every write of the shared command, whether the lock was held and what was written."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_commands" and "writes" in self.__dict__:
            self.__dict__["writes"].append((self._command_lock.locked(), value))
        super().__setattr__(name, value)


def _make_robot() -> Tuple[Any, List[Tuple[bool, JointCommands]]]:
    """A robot wired just enough to take a command, without a CAN bus or control thread."""
    robot: Any = _SpyRobot.__new__(_SpyRobot)
    robot._command_lock = threading.Lock()
    robot._commands = JointCommands.init_all_zero(N_JOINTS)
    robot.motor_chain = [None] * N_JOINTS
    robot._joint_limits = None
    robot._gripper_index = None
    robot._transmissions = {}
    robot._kp = np.full(N_JOINTS, 80.0)
    robot._kd = np.full(N_JOINTS, 5.0)
    robot.remapper = SimpleNamespace(
        to_robot_joint_pos_space=lambda v: v,
        to_robot_joint_vel_space=lambda v: v,
    )
    robot.writes = []
    return robot, robot.writes


def test_the_command_is_swapped_in_once_under_the_lock() -> None:
    """A write outside the lock, or of a command without gains, is one the loop could send as limp."""
    robot, writes = _make_robot()
    pos = np.linspace(0.1, 0.6, N_JOINTS)
    vel = np.linspace(-0.3, 0.3, N_JOINTS)

    robot.command_joint_state({"pos": pos.copy(), "vel": vel.copy()})

    assert len(writes) == 1, f"expected one swap of the command, saw {len(writes)}"
    locked, written = writes[0]
    assert locked, "the command was replaced without holding the command lock"
    assert np.array_equal(written.pos, pos)
    assert np.array_equal(written.vel, vel)
    assert np.array_equal(written.kp, robot._kp)
    assert np.array_equal(written.kd, robot._kd)


def test_gains_given_with_the_command_replace_the_configured_ones() -> None:
    robot, writes = _make_robot()
    kp = np.full(N_JOINTS, 10.0)
    kd = np.full(N_JOINTS, 1.0)

    robot.command_joint_state({"pos": np.zeros(N_JOINTS), "vel": np.zeros(N_JOINTS), "kp": kp, "kd": kd})

    written = writes[0][1]
    assert np.array_equal(written.kp, kp)
    assert np.array_equal(written.kd, kd)


def test_at_zero_velocity_it_commands_what_command_joint_pos_does() -> None:
    """Holds with a gripper slot, joint limits and a remapper that rescales: the position only path."""
    n = N_JOINTS + 1
    commanded = []
    for send in ("pos", "state"):
        robot, _ = _make_robot()
        robot.motor_chain = [None] * n
        robot._gripper_index = N_JOINTS
        robot._joint_limits = np.tile([-1.0, 1.0], (N_JOINTS, 1))
        robot._kp, robot._kd = np.full(n, 80.0), np.full(n, 5.0)
        robot.remapper = SimpleNamespace(
            to_robot_joint_pos_space=lambda v: v * 2.0 + 0.1,
            to_robot_joint_vel_space=lambda v: v * 2.0,
        )
        pos = np.array([0.2, -1.5, 0.4, 1.7, 0.0, -0.3, 0.6])
        if send == "pos":
            robot.command_joint_pos(pos)
        else:
            robot.command_joint_state({"pos": pos, "vel": np.zeros(n)})
        commanded.append(robot._commands)

    by_pos, by_state = commanded
    for field in ("pos", "vel", "kp", "kd", "torques"):
        assert np.array_equal(getattr(by_pos, field), getattr(by_state, field)), field

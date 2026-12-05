"""Dual-arm SO-101 MuJoCo Gymnasium & LeRobot EnvHub environment for chess.

Exposes ``ChessDualSO101Env``, ``sim_settings``, and ``make_env`` using true
SO-101 ``so_follower`` motor conventions (arm joints in degrees, ``gripper.pos``
in ``[0, 100]``) with uniquely namespaced ``white_`` and ``black_`` arms.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import chess
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from so101_nexus.config import PhysicsConfig, SO101_JOINT_NAMES
from so101_nexus.lerobot_dataset import dataset_row_to_sim_qpos, sim_qpos_to_dataset_row

from chess_assets import (
    BoardStateTracker,
    ChessPieceSpec,
    compile_chess_scene,
)

SO101_MOTOR_NAMES: tuple[str, ...] = tuple(f"{joint}.pos" for joint in SO101_JOINT_NAMES)

# Tucked-back resting pose (degrees for joints 0..4, [0, 100] for gripper).
# Keeps the inactive arm behind x = +/-0.145 m, completely clear of the board,
# capture trays, and overhead camera view.
DEFAULT_CHESS_REST_QPOS_DEG: tuple[float, ...] = (0.0, -95.0, 95.0, -80.0, 0.0, 15.0)

DEFAULT_OBS_WIDTH: int = 256
DEFAULT_OBS_HEIGHT: int = 256
DEFAULT_FPS: int = 50
DEFAULT_EPISODE_LENGTH: int = 4000

_PHYSICS_TIMESTEP_S: float = PhysicsConfig().timestep_s

_PIECE_FULL_NAMES: dict[int, str] = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}


def _configure_free_camera(cam: mujoco.MjvCamera, params: Mapping[str, Any]) -> None:
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = params["lookat"]
    cam.distance = float(params["distance"])
    cam.elevation = float(params["elevation"])
    cam.azimuth = float(params["azimuth"])


def format_chess_move_instruction(board: chess.Board, move_uci: str) -> str:
    """Format a natural-language task instruction for a legal UCI chess move."""
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        return f"Execute chess move {move_uci}."

    color_name = "white" if board.turn == chess.WHITE else "black"
    opp_name = "black" if board.turn == chess.WHITE else "white"
    from_sq = chess.square_name(move.from_square)
    to_sq = chess.square_name(move.to_square)
    moving_piece = board.piece_at(move.from_square)
    piece_label = _PIECE_FULL_NAMES[moving_piece.piece_type] if moving_piece else "piece"

    if board.is_castling(move):
        side = "kingside" if chess.square_file(move.to_square) == 6 else "queenside"
        rank = "1" if board.turn == chess.WHITE else "8"
        rook_from = f"h{rank}" if side == "kingside" else f"a{rank}"
        rook_to = f"f{rank}" if side == "kingside" else f"d{rank}"
        return (
            f"Castle {side}: move the {color_name} king from {from_sq} to {to_sq} "
            f"and the rook from {rook_from} to {rook_to}."
        )

    if board.is_capture(move):
        if board.is_en_passant(move):
            cap_file = chess.square_file(move.to_square)
            cap_rank = chess.square_rank(move.from_square)
            cap_sq = chess.square_name(chess.square(cap_file, cap_rank))
            return (
                f"Move the {color_name} {piece_label} from {from_sq} to {to_sq} "
                f"en passant and remove the captured {opp_name} pawn at {cap_sq} to the tray."
            )
        captured_piece = board.piece_at(move.to_square)
        cap_label = _PIECE_FULL_NAMES[captured_piece.piece_type] if captured_piece else "piece"
        return (
            f"Move the {color_name} {piece_label} from {from_sq} to {to_sq} "
            f"and remove the captured {opp_name} {cap_label} to the tray."
        )

    if move.promotion is not None:
        promo_label = _PIECE_FULL_NAMES[move.promotion]
        return (
            f"Pick up the {color_name} pawn at {from_sq}, place it on {to_sq}, "
            f"and promote it to a {promo_label}."
        )

    return f"Pick up the {color_name} {piece_label} at {from_sq} and place it on {to_sq}."


def sim_settings(task: str = "chess_dual", **make_env_kwargs: Any) -> dict[str, Any]:
    """Declare dual-arm SO-101 chess environment conventions for LeRobot EnvHub."""
    del task
    obs_w = int(make_env_kwargs.get("observation_width", DEFAULT_OBS_WIDTH))
    obs_h = int(make_env_kwargs.get("observation_height", DEFAULT_OBS_HEIGHT))
    fps = int(make_env_kwargs.get("fps", DEFAULT_FPS))
    return {
        "fps": fps,
        "control_mode": "position",
        "semantics": "so101-position-v1",
        "state_names": list(SO101_MOTOR_NAMES),
        "action_names": list(SO101_MOTOR_NAMES),
        "robot_type": "so_follower",
        "features": {
            "observation.images.overhead": (obs_h, obs_w, 3),
            "observation.images.white_wrist": (obs_h, obs_w, 3),
            "observation.images.black_wrist": (obs_h, obs_w, 3),
            "observation.state": (len(SO101_MOTOR_NAMES),),
            "action": (len(SO101_MOTOR_NAMES),),
        },
    }


class _ArmHandles:
    """Compiled MuJoCo joint/actuator/site/camera handles for one prefixed SO-101 arm."""

    def __init__(self, model: mujoco.MjModel, prefix: str) -> None:
        self.prefix = prefix
        self.joint_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{n}") for n in SO101_JOINT_NAMES],
            dtype=np.int32,
        )
        self.actuator_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{n}") for n in SO101_JOINT_NAMES],
            dtype=np.int32,
        )
        if np.any(self.joint_ids < 0) or np.any(self.actuator_ids < 0):
            raise RuntimeError(f"Missing joints or actuators for arm prefix {prefix!r}")
        self.qpos_addrs = np.array([model.jnt_qposadr[j] for j in self.joint_ids], dtype=np.int32)
        self.dof_addrs = np.array([model.jnt_dofadr[j] for j in self.joint_ids], dtype=np.int32)
        self.gripper_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}gripperframe")
        self.wrist_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"{prefix}wrist_cam")
        if self.gripper_site_id < 0 or self.wrist_cam_id < 0:
            raise RuntimeError(f"Missing gripperframe or wrist_cam for arm prefix {prefix!r}")

        ctrl_range = model.actuator_ctrlrange[self.actuator_ids]
        jnt_range = model.jnt_range[self.joint_ids]
        self.low_rad = np.maximum(ctrl_range[:, 0], jnt_range[:, 0]).astype(np.float64)
        self.high_rad = np.minimum(ctrl_range[:, 1], jnt_range[:, 1]).astype(np.float64)
        self.gripper_limits_rad = (float(self.low_rad[-1]), float(self.high_rad[-1]))
        self.motor_low = np.asarray(
            sim_qpos_to_dataset_row(self.low_rad, gripper_limits_rad=self.gripper_limits_rad),
            dtype=np.float32,
        )
        self.motor_high = np.asarray(
            sim_qpos_to_dataset_row(self.high_rad, gripper_limits_rad=self.gripper_limits_rad),
            dtype=np.float32,
        )


class ChessDualSO101Env(gym.Env):
    """Turn-based dual-arm SO-101 chess environment in MuJoCo.

    Both arms use LeRobot's ``so_follower`` motor convention: body joints
    ``shoulder_pan.pos .. wrist_roll.pos`` in degrees and ``gripper.pos`` in ``[0, 100]``.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": DEFAULT_FPS}

    def __init__(
        self,
        *,
        observation_width: int = DEFAULT_OBS_WIDTH,
        observation_height: int = DEFAULT_OBS_HEIGHT,
        fps: int = DEFAULT_FPS,
        episode_length: int = DEFAULT_EPISODE_LENGTH,
        egocentric_overhead: bool = True,
        rest_qpos_deg: Sequence[float] = DEFAULT_CHESS_REST_QPOS_DEG,
        render_mode: str | None = None,
        arm_xml_path: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}; expected None or {self.metadata['render_modes']}"
            )
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")

        self.obs_width = int(observation_width)
        self.obs_height = int(observation_height)
        self.fps = int(fps)
        self._max_episode_steps = int(episode_length)
        self.egocentric_overhead = bool(egocentric_overhead)
        self.rest_qpos_deg = np.asarray(rest_qpos_deg, dtype=np.float32)
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": self.fps}
        self._n_substeps = max(1, round(1.0 / (self.fps * _PHYSICS_TIMESTEP_S)))

        self.model, self.piece_specs = compile_chess_scene(
            arm_xml_path=arm_xml_path
        )
        self.data = mujoco.MjData(self.model)
        self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), self.obs_width, 640)
        self.model.vis.global_.offheight = max(
            int(self.model.vis.global_.offheight), self.obs_height, 480
        )

        self.arms: dict[str, _ArmHandles] = {
            "white": _ArmHandles(self.model, "white_"),
            "black": _ArmHandles(self.model, "black_"),
        }
        self.tracker = BoardStateTracker(self.model, self.piece_specs)

        self._overhead_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead")
        self._side_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "side")
        if self._overhead_cam_id < 0 or self._side_cam_id < 0:
            raise RuntimeError("Chess scene missing 'overhead' or 'side' camera")

        motor_low = self.arms["white"].motor_low
        motor_high = self.arms["white"].motor_high
        image_space = spaces.Box(0, 255, (self.obs_height, self.obs_width, 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict(
                    {
                        "overhead": image_space,
                        "white_wrist": image_space,
                        "black_wrist": image_space,
                    }
                ),
                "agent_pos": spaces.Box(low=motor_low, high=motor_high, dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(low=motor_low, high=motor_high, dtype=np.float32)

        self.active_turn: str = "white"
        self.task: str = "chess_dual"
        self.task_description: str = "White to move. Pick up a white chess piece and make a legal move."
        self._step_count: int = 0

        self._obs_renderer: mujoco.Renderer | None = None
        self._rgb_renderer: mujoco.Renderer | None = None
        self._viewer: Any | None = None

    @property
    def board(self) -> chess.Board:
        return self.tracker.board

    @property
    def fen(self) -> str:
        return self.tracker.board.fen()

    def _ensure_obs_renderer(self) -> mujoco.Renderer:
        if self._obs_renderer is None:
            self._obs_renderer = mujoco.Renderer(self.model, width=self.obs_width, height=self.obs_height)
            self._obs_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        return self._obs_renderer

    def _render_cam(self, camera_id: int) -> np.ndarray:
        renderer = self._ensure_obs_renderer()
        renderer.update_scene(self.data, camera=camera_id)
        return renderer.render().copy()

    def render_camera(self, name: str) -> np.ndarray:
        """Render a named camera view (``overhead``, ``overhead_white``, ``overhead_black``,
        ``white_wrist``, ``black_wrist``, ``side``)."""
        if name == "overhead":
            return self._render_cam(self._overhead_cam_id)
        if name == "overhead_white":
            return self._render_cam(self._overhead_cam_id)
        if name == "overhead_black":
            return np.rot90(self._render_cam(self._overhead_cam_id), 2).copy()
        if name == "white_wrist":
            return self._render_cam(self.arms["white"].wrist_cam_id)
        if name == "black_wrist":
            return self._render_cam(self.arms["black"].wrist_cam_id)
        if name == "side":
            return self._render_cam(self._side_cam_id)
        raise ValueError(f"Unknown camera {name!r}")

    def arm_motor_state(self, player: str) -> np.ndarray:
        arm = self.arms[player]
        qpos_rad = self.data.qpos[arm.qpos_addrs]
        row = sim_qpos_to_dataset_row(qpos_rad, gripper_limits_rad=arm.gripper_limits_rad)
        return np.asarray(row, dtype=np.float32)

    def _rest_rad(self, player: str) -> np.ndarray:
        arm = self.arms[player]
        rad = np.asarray(
            dataset_row_to_sim_qpos(self.rest_qpos_deg, gripper_limits_rad=arm.gripper_limits_rad),
            dtype=np.float64,
        )
        return np.clip(rad, arm.low_rad, arm.high_rad)

    def _apply_motor_target(self, player: str, action_deg: np.ndarray) -> None:
        arm = self.arms[player]
        clipped = np.clip(np.asarray(action_deg, dtype=np.float32), arm.motor_low, arm.motor_high)
        target_rad = np.asarray(
            dataset_row_to_sim_qpos(clipped, gripper_limits_rad=arm.gripper_limits_rad),
            dtype=np.float64,
        )
        self.data.ctrl[arm.actuator_ids] = np.clip(target_rad, arm.low_rad, arm.high_rad)

    def get_player_observation(self, player: str) -> dict[str, Any]:
        """Return egocentric observation dict for ``player`` (``'white'`` or ``'black'``)."""
        if player not in ("white", "black"):
            raise ValueError(f"player must be 'white' or 'black', got {player!r}")
        raw_overhead = self._render_cam(self._overhead_cam_id)
        overhead = np.rot90(raw_overhead, 2).copy() if (self.egocentric_overhead and player == "black") else raw_overhead
        wrist = self._render_cam(self.arms[player].wrist_cam_id)
        return {
            "pixels": {
                "overhead": overhead,
                f"{player}_wrist": wrist,
                "wrist": wrist,
            },
            "agent_pos": self.arm_motor_state(player),
        }

    def _obs(self) -> dict[str, Any]:
        raw_overhead = self._render_cam(self._overhead_cam_id)
        if self.egocentric_overhead and self.active_turn == "black":
            overhead = np.rot90(raw_overhead, 2).copy()
        else:
            overhead = raw_overhead
        white_wrist = self._render_cam(self.arms["white"].wrist_cam_id)
        black_wrist = self._render_cam(self.arms["black"].wrist_cam_id)
        return {
            "pixels": {
                "overhead": overhead,
                "white_wrist": white_wrist,
                "black_wrist": black_wrist,
            },
            "agent_pos": self.arm_motor_state(self.active_turn),
        }

    def _info(self) -> dict[str, Any]:
        fallen = [st.name for st in self.tracker.fallen_pieces(self.data)]
        return {
            "active_turn": self.active_turn,
            "fen": self.fen,
            "task_description": self.task_description,
            "is_game_over": bool(self.board.is_game_over()),
            "is_success": bool(self.board.is_game_over()),
            "white_state": self.arm_motor_state("white"),
            "black_state": self.arm_motor_state("black"),
            "fallen_pieces": fallen,
            "captured_white": list(self.tracker.captured_white),
            "captured_black": list(self.tracker.captured_black),
        }

    def set_turn(self, player: str, task_description: str | None = None) -> None:
        if player not in ("white", "black"):
            raise ValueError(f"player must be 'white' or 'black', got {player!r}")
        self.active_turn = player
        if task_description is not None:
            self.task_description = task_description

    def switch_turn(self, task_description: str | None = None) -> str:
        next_player = "black" if self.active_turn == "white" else "white"
        self.set_turn(next_player, task_description=task_description)
        return next_player

    def park_arm(self, player: str, n_control_steps: int = 35) -> None:
        """Smoothly return ``player`` arm to ``rest_qpos_deg`` over ``n_control_steps``."""
        start_deg = self.arm_motor_state(player)
        target_deg = self.rest_qpos_deg.copy()
        inactive = "black" if player == "white" else "white"
        for i in range(1, max(1, n_control_steps) + 1):
            alpha = 0.5 * (1.0 - np.cos(np.pi * i / max(1, n_control_steps)))
            cmd = (1.0 - alpha) * start_deg + alpha * target_deg
            self._apply_motor_target(player, cmd)
            self._apply_motor_target(inactive, self.rest_qpos_deg)
            mujoco.mj_step(self.model, self.data, nstep=self._n_substeps)
            if self.render_mode == "human":
                self.render()

    def is_arm_at_rest(self, player: str, tol_deg: float = 8.0) -> bool:
        state = self.arm_motor_state(player)
        return bool(np.all(np.abs(state[:5] - self.rest_qpos_deg[:5]) <= tol_deg))

    def format_move_instruction(self, move_uci: str) -> str:
        return format_chess_move_instruction(self.board, move_uci)

    def commit_move(
        self,
        move_uci: str,
        *,
        moved_piece_name: str | None = None,
        captured_piece_name: str | None = None,
    ) -> chess.Move:
        """Record a completed chess move in ``python-chess`` and hand off turn."""
        if captured_piece_name is not None:
            self.tracker.register_capture(captured_piece_name)
        move = self.tracker.apply_move(move_uci, moved_piece_name=moved_piece_name)
        next_turn = "white" if self.board.turn == chess.WHITE else "black"
        self.active_turn = next_turn
        return move

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self._step_count = 0
        mujoco.mj_resetData(self.model, self.data)

        for player, arm in self.arms.items():
            rest_rad = self._rest_rad(player)
            self.data.qpos[arm.qpos_addrs] = rest_rad
            self.data.ctrl[arm.actuator_ids] = rest_rad

        fen = options.get("fen") if options else None
        self.tracker.reset(fen=fen)
        self.active_turn = "white" if self.board.turn == chess.WHITE else "black"

        if options and "task_description" in options:
            self.task_description = str(options["task_description"])
        else:
            self.task_description = (
                f"{self.active_turn.capitalize()} to move. Pick up a {self.active_turn} piece "
                "and place it on its target square."
            )

        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=self._n_substeps * 6)

        obs = self._obs()
        if self.render_mode == "human":
            self.render()
        return obs, self._info()

    def step_physics(self, action: np.ndarray) -> None:
        """Advance physics by one control step without rendering camera observations."""
        action_arr = np.asarray(action, dtype=np.float32)
        if action_arr.shape == (len(SO101_JOINT_NAMES),):
            inactive = "black" if self.active_turn == "white" else "white"
            self._apply_motor_target(self.active_turn, action_arr)
            self._apply_motor_target(inactive, self.rest_qpos_deg)
        elif action_arr.shape == (2 * len(SO101_JOINT_NAMES),):
            self._apply_motor_target("white", action_arr[:6])
            self._apply_motor_target("black", action_arr[6:])
        else:
            raise ValueError(
                f"Expected action shape (6,) or (12,), got {action_arr.shape}"
            )
        mujoco.mj_step(self.model, self.data, nstep=self._n_substeps)
        self._step_count += 1

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        action_arr = np.asarray(action, dtype=np.float32)
        if action_arr.shape == (len(SO101_JOINT_NAMES),):
            inactive = "black" if self.active_turn == "white" else "white"
            self._apply_motor_target(self.active_turn, action_arr)
            self._apply_motor_target(inactive, self.rest_qpos_deg)
        elif action_arr.shape == (2 * len(SO101_JOINT_NAMES),):
            self._apply_motor_target("white", action_arr[:6])
            self._apply_motor_target("black", action_arr[6:])
        else:
            raise ValueError(
                f"Expected action shape (6,) or (12,), got {action_arr.shape}"
            )

        mujoco.mj_step(self.model, self.data, nstep=self._n_substeps)
        self._step_count += 1

        terminated = bool(self.board.is_game_over())
        truncated = bool(self._step_count >= self._max_episode_steps)
        reward = 1.0 if terminated else 0.0

        obs = self._obs()
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, self._info()

    def render(self) -> np.ndarray | None:
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer as mj_viewer

                self._viewer = mj_viewer.launch_passive(self.model, self.data)
                with self._viewer.lock():
                    self._viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
                    _configure_free_camera(
                        self._viewer.cam,
                        {
                            "lookat": np.array([0.0, 0.0, 0.04], dtype=np.float64),
                            "distance": 0.72,
                            "elevation": -36.0,
                            "azimuth": 90.0,
                        },
                    )
            if self._viewer.is_running():
                self._viewer.sync()
            return None

        if self.render_mode == "rgb_array":
            if self._rgb_renderer is None:
                self._rgb_renderer = mujoco.Renderer(self.model, width=640, height=480)
                self._rgb_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
            self._rgb_renderer.update_scene(self.data, camera=self._side_cam_id)
            return self._rgb_renderer.render().copy()
        return None

    def close(self) -> None:
        for attr in ("_obs_renderer", "_rgb_renderer"):
            renderer = getattr(self, attr, None)
            if renderer is not None:
                with contextlib.suppress(Exception):
                    renderer.close()
                setattr(self, attr, None)
        if self._viewer is not None:
            with contextlib.suppress(Exception):
                self._viewer.close()
            self._viewer = None


def make_env(
    n_envs: int = 1,
    use_async_envs: bool = False,
    **kwargs: Any,
) -> dict[str, dict[int, gym.vector.VectorEnv]]:
    """LeRobot EnvHub entry point returning ``{suite_name: {task_id: vector_env}}``."""
    if n_envs < 1:
        raise ValueError(f"n_envs must be >= 1, got {n_envs}")
    factory = partial(ChessDualSO101Env, **kwargs)
    vector_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    return {"chess_dual": {0: vector_cls([factory] * n_envs)}}

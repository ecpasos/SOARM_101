"""LeRobot EnvHub environment: SO-ARM101 colored block sorting in MuJoCo.

Exposes ``sim_settings(task, **make_env_kwargs)`` and ``make_env(n_envs, use_async_envs, **kwargs)``
following HuggingFace LeRobot's EnvHub contract (`lerobot/docs/source/envhub.mdx`) with true
SO-101 twin units (arm joints in degrees, gripper in [0, 100], ``robot_type="so_follower"``).
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from so101_nexus.config import PhysicsConfig, SO101_JOINT_NAMES
from so101_nexus.constants import COLOR_MAP
from so101_nexus.lerobot_dataset import dataset_row_to_sim_qpos, sim_qpos_to_dataset_row
from so101_nexus.object_slots import ObjectSlot, compile_object_scene
from so101_nexus.objects import CubeObject
from so101_nexus.scene import MUJOCO_SCENE_OPTION_XML

SO101_MOTOR_NAMES: tuple[str, ...] = tuple(f"{joint}.pos" for joint in SO101_JOINT_NAMES)

DEFAULT_COLORS: tuple[str, ...] = ("red", "green", "blue")
DEFAULT_BIN_POSITIONS: dict[str, tuple[float, float]] = {
    "red": (0.255, 0.125),
    "green": (0.270, 0.0),
    "blue": (0.255, -0.125),
}
DEFAULT_REST_QPOS_DEG: tuple[float, ...] = (0.0, -75.0, 75.0, 50.0, 0.0, 35.0)
DEFAULT_OBS_WIDTH = 256
DEFAULT_OBS_HEIGHT = 256
DEFAULT_FPS = 50
DEFAULT_EPISODE_LENGTH = 1200

_PHYSICS_TIMESTEP_S = PhysicsConfig().timestep_s
_GROUND_RGBA = [0.90, 0.90, 0.88, 1.0]
_FLOOR_MARGIN = 0.0005


def _default_bin_positions(colors: Sequence[str]) -> dict[str, tuple[float, float]]:
    if tuple(colors) == DEFAULT_COLORS:
        return dict(DEFAULT_BIN_POSITIONS)
    if len(colors) == 1:
        return {colors[0]: (0.265, 0.0)}
    radius = 0.265
    half_span_rad = np.radians(min(42.0, 14.0 * (len(colors) - 1)))
    angles = np.linspace(half_span_rad, -half_span_rad, len(colors))
    return {
        color: (float(radius * np.cos(angle)), float(radius * np.sin(angle)))
        for color, angle in zip(colors, angles, strict=True)
    }


def _bin_rgba(color_name: str) -> list[float]:
    r, g, b, a = COLOR_MAP[color_name]
    if max(r, g, b) < 0.05:
        return [0.18, 0.18, 0.18, a]
    return [r * 0.72, g * 0.72, b * 0.72, a]


def _build_bins_xml(
    colors: Sequence[str],
    bin_positions: Mapping[str, tuple[float, float]],
    inner_half: float,
    wall_thickness: float,
    wall_height: float,
    floor_thickness: float,
) -> str:
    outer_half = inner_half + wall_thickness
    floor_half_z = floor_thickness / 2.0
    wall_half_z = wall_height / 2.0
    wall_center_z = floor_thickness + wall_half_z
    wall_offset = inner_half + wall_thickness / 2.0
    wall_t_half = wall_thickness / 2.0

    fragments: list[str] = []
    for color in colors:
        bx, by = bin_positions[color]
        r, g, b, a = _bin_rgba(color)
        rgba = f"{r:.4f} {g:.4f} {b:.4f} {a:.4f}"
        common = (
            f'rgba="{rgba}" contype="1" conaffinity="1" '
            'condim="4" friction="0.8 0.05 0.001"'
        )
        fragments.append(
            f'    <body name="bin_{color}" pos="{bx:.4f} {by:.4f} 0">\n'
            f'      <geom name="bin_{color}_floor" type="box" '
            f'pos="0 0 {floor_half_z:.4f}" '
            f'size="{outer_half:.4f} {outer_half:.4f} {floor_half_z:.4f}" {common}/>\n'
            f'      <geom name="bin_{color}_wall_px" type="box" '
            f'pos="{wall_offset:.4f} 0 {wall_center_z:.4f}" '
            f'size="{wall_t_half:.4f} {outer_half:.4f} {wall_half_z:.4f}" {common}/>\n'
            f'      <geom name="bin_{color}_wall_nx" type="box" '
            f'pos="-{wall_offset:.4f} 0 {wall_center_z:.4f}" '
            f'size="{wall_t_half:.4f} {outer_half:.4f} {wall_half_z:.4f}" {common}/>\n'
            f'      <geom name="bin_{color}_wall_py" type="box" '
            f'pos="0 {wall_offset:.4f} {wall_center_z:.4f}" '
            f'size="{inner_half:.4f} {wall_t_half:.4f} {wall_half_z:.4f}" {common}/>\n'
            f'      <geom name="bin_{color}_wall_ny" type="box" '
            f'pos="0 -{wall_offset:.4f} {wall_center_z:.4f}" '
            f'size="{inner_half:.4f} {wall_t_half:.4f} {wall_half_z:.4f}" {common}/>\n'
            f"    </body>\n"
        )
    return "".join(fragments)


def _configure_free_camera(cam: mujoco.MjvCamera, params: Mapping[str, Any]) -> None:
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = params["lookat"]
    cam.distance = float(params["distance"])
    cam.elevation = float(params["elevation"])
    cam.azimuth = float(params["azimuth"])


def sim_settings(task: str, **make_env_kwargs: Any) -> dict[str, Any]:
    """Declare SO-101 environment conventions for LeRobot (EnvHub contract)."""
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
            # Put "overhead" first so LocalVectorEnv.render() / lerobot-eval MP4s record it.
            "observation.images.overhead": (obs_h, obs_w, 3),
            "observation.images.wrist": (obs_h, obs_w, 3),
            "observation.state": (len(SO101_MOTOR_NAMES),),
            "action": (len(SO101_MOTOR_NAMES),),
        },
    }


class BinSortEnv(gym.Env):
    """SO-ARM101 tabletop environment for sorting colored blocks into matching bins.

    Actions and ``agent_pos`` use LeRobot's ``so_follower`` motor convention:
    body joints in degrees and ``gripper.pos`` in ``[0, 100]``.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": DEFAULT_FPS}

    def __init__(
        self,
        colors: Sequence[str] = DEFAULT_COLORS,
        bin_positions: Mapping[str, Sequence[float]] | None = None,
        block_half_size: float = 0.0125,
        block_mass: float = 0.015,
        bin_inner_half: float = 0.034,
        bin_wall_thickness: float = 0.004,
        bin_wall_height: float = 0.022,
        bin_floor_thickness: float = 0.004,
        observation_width: int = DEFAULT_OBS_WIDTH,
        observation_height: int = DEFAULT_OBS_HEIGHT,
        fps: int = DEFAULT_FPS,
        episode_length: int = DEFAULT_EPISODE_LENGTH,
        randomize_block_yaw: bool = True,
        terminate_on_success: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}; expected None or {self.metadata['render_modes']}"
            )
        color_tuple = tuple(colors)
        if not color_tuple:
            raise ValueError("colors must contain at least one color")
        if len(set(color_tuple)) != len(color_tuple):
            raise ValueError(f"colors must be unique, got {color_tuple!r}")
        for color in color_tuple:
            if color not in COLOR_MAP:
                raise ValueError(f"Unknown color {color!r}; valid colors: {list(COLOR_MAP)}")
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")

        self.colors = color_tuple
        self.block_half_size = float(block_half_size)
        self.block_mass = float(block_mass)
        self.bin_inner_half = float(bin_inner_half)
        self.bin_wall_thickness = float(bin_wall_thickness)
        self.bin_wall_height = float(bin_wall_height)
        self.bin_floor_thickness = float(bin_floor_thickness)
        self.obs_width = int(observation_width)
        self.obs_height = int(observation_height)
        self.fps = int(fps)
        self._max_episode_steps = int(episode_length)
        self.randomize_block_yaw = bool(randomize_block_yaw)
        self.terminate_on_success = bool(terminate_on_success)
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": self.fps}
        self._n_substeps = max(1, round(1.0 / (self.fps * _PHYSICS_TIMESTEP_S)))

        if bin_positions is None:
            resolved_bins = _default_bin_positions(self.colors)
        else:
            missing = set(self.colors) - set(bin_positions)
            if missing:
                raise ValueError(f"bin_positions missing colors {sorted(missing)}")
            resolved_bins = {
                c: (float(bin_positions[c][0]), float(bin_positions[c][1])) for c in self.colors
            }
        self.bin_positions: dict[str, tuple[float, float]] = resolved_bins

        objects = [
            CubeObject(half_size=self.block_half_size, mass=self.block_mass, color=c)
            for c in self.colors
        ]
        slot_names = [f"block_{c}" for c in self.colors]
        bins_xml = _build_bins_xml(
            colors=self.colors,
            bin_positions=self.bin_positions,
            inner_half=self.bin_inner_half,
            wall_thickness=self.bin_wall_thickness,
            wall_height=self.bin_wall_height,
            floor_thickness=self.bin_floor_thickness,
        )
        self.model, slots = compile_object_scene(
            objects,
            slot_names,
            _GROUND_RGBA,
            option_xml=MUJOCO_SCENE_OPTION_XML,
            model_name="so101_bin_sort",
            extra_bodies=bins_xml,
        )
        self.data = mujoco.MjData(self.model)
        self.model.vis.quality.offsamples = 4
        self.model.vis.quality.shadowsize = 4096
        self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), self.obs_width, 640)
        self.model.vis.global_.offheight = max(
            int(self.model.vis.global_.offheight), self.obs_height, 480
        )

        self._slots: dict[str, ObjectSlot] = dict(zip(self.colors, slots, strict=True))
        self._joint_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in SO101_JOINT_NAMES],
            dtype=np.int32,
        )
        self._actuator_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
                for n in SO101_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self._qpos_addrs = np.array(
            [self.model.jnt_qposadr[jid] for jid in self._joint_ids], dtype=np.int32
        )
        self._wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        if self._wrist_cam_id < 0:
            raise RuntimeError("SO-101 robot model does not define 'wrist_cam'")

        ctrl_range = self.model.actuator_ctrlrange[self._actuator_ids]
        jnt_range = self.model.jnt_range[self._joint_ids]
        self._target_low_rad = np.maximum(ctrl_range[:, 0], jnt_range[:, 0]).astype(np.float64)
        self._target_high_rad = np.minimum(ctrl_range[:, 1], jnt_range[:, 1]).astype(np.float64)
        self._gripper_limits_rad = (
            float(self._target_low_rad[-1]),
            float(self._target_high_rad[-1]),
        )

        self._motor_low = np.asarray(
            sim_qpos_to_dataset_row(
                self._target_low_rad, gripper_limits_rad=self._gripper_limits_rad
            ),
            dtype=np.float32,
        )
        self._motor_high = np.asarray(
            sim_qpos_to_dataset_row(
                self._target_high_rad, gripper_limits_rad=self._gripper_limits_rad
            ),
            dtype=np.float32,
        )

        image_space = spaces.Box(0, 255, (self.obs_height, self.obs_width, 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Dict({"overhead": image_space, "wrist": image_space}),
                "agent_pos": spaces.Box(low=self._motor_low, high=self._motor_high, dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(low=self._motor_low, high=self._motor_high, dtype=np.float32)

        self.task = "bin_sort"
        self.task_description = f"Pick up the {self.colors[0]} block and place it in the {self.colors[0]} bin."
        self._step_count = 0

        # Defer OpenGL / viewer allocation until reset()/render() so worker processes start cleanly.
        self._overhead_renderer: mujoco.Renderer | None = None
        self._wrist_renderer: mujoco.Renderer | None = None
        self._rgb_renderer: mujoco.Renderer | None = None
        self._viewer: Any | None = None
        self._overhead_cam = mujoco.MjvCamera()
        _configure_free_camera(
            self._overhead_cam,
            {
                "lookat": np.array([0.18, 0.0, 0.03], dtype=np.float64),
                "distance": 0.54,
                "elevation": -55.0,
                "azimuth": 180.0,
            },
        )
        self._side_cam = mujoco.MjvCamera()
        _configure_free_camera(
            self._side_cam,
            {
                "lookat": np.array([0.19, 0.0, 0.04], dtype=np.float64),
                "distance": 0.58,
                "elevation": -36.0,
                "azimuth": 135.0,
            },
        )

    def _ensure_obs_renderers(self) -> None:
        if self._overhead_renderer is None:
            self._overhead_renderer = mujoco.Renderer(
                self.model, width=self.obs_width, height=self.obs_height
            )
            self._overhead_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
        if self._wrist_renderer is None:
            self._wrist_renderer = mujoco.Renderer(
                self.model, width=self.obs_width, height=self.obs_height
            )
            self._wrist_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True

    def _motor_state(self) -> np.ndarray:
        qpos_rad = self.data.qpos[self._qpos_addrs]
        row = sim_qpos_to_dataset_row(qpos_rad, gripper_limits_rad=self._gripper_limits_rad)
        return np.asarray(row, dtype=np.float32)

    def _obs(self) -> dict[str, Any]:
        self._ensure_obs_renderers()
        assert self._overhead_renderer is not None
        assert self._wrist_renderer is not None

        self._overhead_renderer.update_scene(self.data, camera=self._overhead_cam)
        overhead_img = self._overhead_renderer.render().copy()

        self._wrist_renderer.update_scene(self.data, camera=self._wrist_cam_id)
        wrist_img = self._wrist_renderer.render().copy()

        return {
            "pixels": {"overhead": overhead_img, "wrist": wrist_img},
            "agent_pos": self._motor_state(),
        }

    def _block_pose(self, color: str) -> tuple[np.ndarray, np.ndarray]:
        slot = self._slots[color]
        pos = self.data.qpos[slot.qpos_addr : slot.qpos_addr + 3].copy()
        lin_vel = self.data.qvel[slot.dof_addr : slot.dof_addr + 3].copy()
        return pos, lin_vel

    def _is_block_in_bin(self, color: str) -> bool:
        pos, lin_vel = self._block_pose(color)
        bx, by = self.bin_positions[color]
        tol = max(0.005, self.bin_inner_half - 0.002)
        max_z = self.bin_floor_thickness + self.block_half_size + 0.015
        return bool(
            abs(float(pos[0]) - bx) <= tol
            and abs(float(pos[1]) - by) <= tol
            and 0.0 <= float(pos[2]) <= max_z
            and float(np.linalg.norm(lin_vel)) < 0.15
        )

    def _evaluate_task(self) -> tuple[bool, float, dict[str, float]]:
        sorted_flags = [self._is_block_in_bin(color) for color in self.colors]
        num_sorted = sum(sorted_flags)
        all_sorted = num_sorted == len(self.colors)

        next_color = next((c for c, done in zip(self.colors, sorted_flags, strict=True) if not done), None)
        if next_color is None:
            self.task_description = "All colored blocks are sorted into their matching bins."
        else:
            self.task_description = (
                f"Pick up the {next_color} block and place it in the {next_color} bin."
            )

        distance_progress = 0.0
        for color, in_bin in zip(self.colors, sorted_flags, strict=True):
            pos, _ = self._block_pose(color)
            bx, by = self.bin_positions[color]
            dist = float(np.hypot(pos[0] - bx, pos[1] - by))
            distance_progress += max(0.0, 1.0 - dist / 0.35)
            if in_bin:
                distance_progress += 1.0
        reward = distance_progress + (5.0 if all_sorted else 0.0)

        metrics = {
            "num_sorted": float(num_sorted),
            "blocks_total": float(len(self.colors)),
            "progress": float(num_sorted / len(self.colors)),
        }
        return all_sorted, float(reward), metrics

    def _sample_block_positions(self) -> list[tuple[float, float]]:
        rng = self.np_random
        outer_bin = self.bin_inner_half + self.bin_wall_thickness
        bin_clearance = outer_bin + self.block_half_size * 1.8
        block_sep = max(0.055, self.block_half_size * 4.2)

        placed: list[tuple[float, float]] = []
        for idx in range(len(self.colors)):
            candidate: tuple[float, float] | None = None
            for _ in range(300):
                x = float(rng.uniform(0.155, 0.200))
                y = float(rng.uniform(-0.115, 0.115))
                if any(
                    max(abs(x - bx), abs(y - by)) <= bin_clearance
                    for bx, by in self.bin_positions.values()
                ):
                    continue
                if all(np.hypot(x - px, y - py) >= block_sep for px, py in placed):
                    candidate = (x, y)
                    break
            if candidate is None:
                # Deterministic well-spaced fallback inside the spawn region
                fallback_y = float(np.linspace(-0.085, 0.085, max(len(self.colors), 2))[idx])
                candidate = (0.175, fallback_y)
            placed.append(candidate)
        return placed

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self._step_count = 0
        mujoco.mj_resetData(self.model, self.data)

        rest_rad = np.asarray(
            dataset_row_to_sim_qpos(
                np.asarray(DEFAULT_REST_QPOS_DEG, dtype=np.float64),
                gripper_limits_rad=self._gripper_limits_rad,
            ),
            dtype=np.float64,
        )
        rest_rad = np.clip(rest_rad, self._target_low_rad, self._target_high_rad)
        self.data.qpos[self._qpos_addrs] = rest_rad
        self.data.ctrl[self._actuator_ids] = rest_rad

        positions = self._sample_block_positions()
        for color, (bx, by) in zip(self.colors, positions, strict=True):
            slot = self._slots[color]
            self.data.qpos[slot.qpos_addr : slot.qpos_addr + 3] = [
                bx,
                by,
                self.block_half_size + _FLOOR_MARGIN,
            ]
            if self.randomize_block_yaw:
                yaw = float(self.np_random.uniform(0.0, 2.0 * np.pi))
                quat = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            else:
                quat = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[slot.qpos_addr + 3 : slot.qpos_addr + 7] = quat

        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=self._n_substeps * 5)

        all_sorted, _, metrics = self._evaluate_task()
        obs = self._obs()
        if self.render_mode == "human":
            self.render()
        return obs, {"is_success": all_sorted, "metrics": metrics}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        action_arr = np.asarray(action, dtype=np.float32)
        clipped_motor = np.clip(action_arr, self._motor_low, self._motor_high)
        target_rad = np.asarray(
            dataset_row_to_sim_qpos(clipped_motor, gripper_limits_rad=self._gripper_limits_rad),
            dtype=np.float64,
        )
        self.data.ctrl[self._actuator_ids] = np.clip(
            target_rad, self._target_low_rad, self._target_high_rad
        )
        mujoco.mj_step(self.model, self.data, nstep=self._n_substeps)
        self._step_count += 1

        all_sorted, reward, metrics = self._evaluate_task()
        terminated = bool(self.terminate_on_success and all_sorted)
        truncated = bool(self._step_count >= self._max_episode_steps)
        obs = self._obs()
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, {"is_success": all_sorted, "metrics": metrics}

    def render(self) -> np.ndarray | None:
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer

                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                with self._viewer.lock():
                    self._viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
                    _configure_free_camera(
                        self._viewer.cam,
                        {
                            "lookat": np.array([0.19, 0.0, 0.04], dtype=np.float64),
                            "distance": 0.58,
                            "elevation": -36.0,
                            "azimuth": 135.0,
                        },
                    )
            if self._viewer.is_running():
                self._viewer.sync()
            return None

        if self.render_mode == "rgb_array":
            if self._rgb_renderer is None:
                self._rgb_renderer = mujoco.Renderer(self.model, width=640, height=480)
                self._rgb_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
            self._rgb_renderer.update_scene(self.data, camera=self._side_cam)
            return self._rgb_renderer.render().copy()
        return None

    def close(self) -> None:
        for attr in ("_overhead_renderer", "_wrist_renderer", "_rgb_renderer"):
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
    """EnvHub entry point returning ``{suite_name: {task_id: vector_env}}``."""
    if n_envs < 1:
        raise ValueError(f"n_envs must be >= 1, got {n_envs}")
    factory = partial(BinSortEnv, **kwargs)
    vector_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    return {"bin_sort": {0: vector_cls([factory] * n_envs)}}

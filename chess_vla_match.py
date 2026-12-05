"""Two-arm SO-101 chess match runner: VLA self-play (LeRobot SmolVLA) & IK oracle.

Supports:
1. ``ChessIKOracle``: damped-least-squares inverse kinematics with smooth
   joint-space trajectories for picking, lifting, placing, capturing to trays,
   en passant, and castling.
2. ``VLAChessAgent``: independent per-player LeRobot VLA policy runners
   (defaulting to ``lerobot/smolvla_base`` or ``--policy.path``) with camera
   rename mapping (``overhead -> camera1``, ``<player>_wrist -> camera2``),
   6-DoF ``so_follower`` proprioception, and natural-language move instructions.
3. Optional LeRobot dataset recording of IK demonstrations for fine-tuning
   SmolVLA on chess manipulation.
"""

from __future__ import annotations

import argparse
import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chess
import mujoco
import numpy as np
from so101_nexus.lerobot_dataset import dataset_row_to_sim_qpos, sim_qpos_to_dataset_row

from chess_assets import (
    BLACK_ARM_POS,
    BOARD_TOP_Z,
    CAPTURE_TRAY_FLOOR_Z,
    WHITE_ARM_POS,
    square_to_world,
)
from chess_env import ChessDualSO101Env, SO101_MOTOR_NAMES

# ---------------------------------------------------------------------------
# Kinematics / IK Pick-and-Place Oracle
# ---------------------------------------------------------------------------

# Pinch center offset relative to `<prefix>gripperframe` in site-local coords:
# measured midpoint at 18% open is (+5.1 mm, 0, +5.0 mm); at 5% closed is (+10.0 mm, 0, 0).
_PINCH_OPEN_OFFSET = np.array([0.005, 0.0, 0.0], dtype=np.float64)
_PINCH_CLOSE_OFFSET = np.array([0.010, 0.0, 0.0], dtype=np.float64)

_GRIPPER_OPEN_PCT: float = 18.0
_GRIPPER_CLOSE_PCT: float = 5.0
_DIAGONAL_ANGLES_DEG: tuple[float, ...] = (-135.0, -45.0, 45.0, 135.0)
_SAFE_ROLL_CENTER_DEG: float = -65.0


class ChessIKOracle:
    """Deterministic IK pick-and-place controller for either SO-101 chess arm."""

    def __init__(self, env: ChessDualSO101Env) -> None:
        self.env = env
        self.model = env.model
        self._ik_data = mujoco.MjData(self.model)

    def _run_4dof_dls(
        self,
        arm: Any,
        target: np.ndarray,
        pinch_offset: np.ndarray,
        gripper_body_id: int,
        n_iters: int,
    ) -> tuple[float, float, np.ndarray]:
        desired_z = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        dof_cols = arm.dof_addrs[:4]
        is_hover = float(target[2]) > BOARD_TOP_Z + 0.065

        for _ in range(n_iters):
            mujoco.mj_forward(self.model, self._ik_data)
            site_pos = self._ik_data.site_xpos[arm.gripper_site_id]
            site_mat = self._ik_data.site_xmat[arm.gripper_site_id].reshape(3, 3)
            cur_pinch = site_pos + site_mat @ pinch_offset
            cur_z = site_mat[:, 2]

            pos_err_vec = target - cur_pinch
            rot_err_vec = np.cross(cur_z, desired_z)
            if cur_z[2] > -0.92:
                zw = 0.004
            elif is_hover:
                # Allow slight wrist tilt at high hover Z above near squares where wrist_flex nears +95 deg
                zw = 0.0003
            else:
                zw = 0.002
            err = np.concatenate([pos_err_vec, zw * rot_err_vec])

            mujoco.mj_jac(self.model, self._ik_data, jacp, jacr, cur_pinch, gripper_body_id)
            jac = np.vstack([jacp[:, dof_cols], zw * jacr[:, dof_cols]])
            lam = 0.003
            dq = jac.T @ np.linalg.solve(jac @ jac.T + (lam * lam) * np.eye(6), err)
            q_next = self._ik_data.qpos[arm.qpos_addrs[:4]] + 0.5 * dq
            self._ik_data.qpos[arm.qpos_addrs[:4]] = np.clip(q_next, arm.low_rad[:4], arm.high_rad[:4])

        mujoco.mj_forward(self.model, self._ik_data)
        site_pos = self._ik_data.site_xpos[arm.gripper_site_id]
        site_mat = self._ik_data.site_xmat[arm.gripper_site_id].reshape(3, 3)
        cur_pinch = site_pos + site_mat @ pinch_offset
        pos_err = float(np.linalg.norm(target - cur_pinch))
        zz = float(site_mat[2, 2])
        return pos_err, zz, site_mat

    def solve_arm_ik(
        self,
        player: str,
        target_pinch_pos: Sequence[float],
        *,
        wrist_roll_deg: float | None = None,
        seed_deg: Sequence[float] | None = None,
        pinch_offset: np.ndarray = _PINCH_OPEN_OFFSET,
    ) -> tuple[np.ndarray, float]:
        """Solve 5-DoF arm IK (in degrees) placing the jaw pinch center at ``target_pinch_pos``
        with the gripper axis pointing downward (``-Z``).

        When ``wrist_roll_deg`` is ``None``, automatically chooses a safe forward-facing
        ``wrist_roll`` inside ``[-120, -10]`` degrees that aligns the gripper jaws to an
        exact 45-degree chessboard diagonal so neighboring pieces are not clipped.

        Returns ``(joints_5_deg, pos_error_m)``.
        """
        arm = self.env.arms[player]
        target = np.asarray(target_pinch_pos, dtype=np.float64)
        gripper_body_id = int(self.model.site_bodyid[arm.gripper_site_id])

        # Compute shoulder_pan geometric seed in the arm's own local frame.
        # SO-101 shoulder body has a 180-deg Y flip, so +shoulder_pan rotates toward -Y_local.
        arm_pos = np.array(WHITE_ARM_POS if player == "white" else BLACK_ARM_POS, dtype=np.float64)
        delta = target - arm_pos
        if player == "black":
            dx_local = -delta[0]
            dy_local = -delta[1]
        else:
            dx_local = delta[0]
            dy_local = delta[1]
        pan_seed = -float(
            np.clip(
                np.arctan2(dy_local, max(0.04, dx_local - 0.0388)),
                arm.low_rad[0],
                arm.high_rad[0],
            )
        )

        nominal_gripper_rad = float(
            dataset_row_to_sim_qpos(
                [0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
                gripper_limits_rad=arm.gripper_limits_rad,
            )[-1]
        )

        initial_roll_deg = _SAFE_ROLL_CENTER_DEG if wrist_roll_deg is None else float(wrist_roll_deg)
        roll_rad = float(np.clip(np.radians(initial_roll_deg), arm.low_rad[4], arm.high_rad[4]))

        candidate_seeds: list[list[float]] = []
        if seed_deg is not None:
            s_rad = np.radians(seed_deg[:4]).tolist() + [roll_rad]
            candidate_seeds.append(s_rad)
        candidate_seeds.extend(
            [
                [pan_seed, -0.6, 0.6, 1.4, roll_rad],
                [pan_seed, 0.0, 0.2, 1.3, roll_rad],
                [pan_seed, 0.5, -0.4, 1.2, roll_rad],
                [pan_seed, 0.8, -0.8, 1.3, roll_rad],
            ]
        )

        best_score = 1e9
        best_pos_err = 1e9
        best_q_rad = np.zeros(5, dtype=np.float64)
        best_site_mat = np.eye(3, dtype=np.float64)

        for seed in candidate_seeds:
            mujoco.mj_resetData(self.model, self._ik_data)
            self._ik_data.qpos[arm.qpos_addrs[:5]] = np.clip(seed, arm.low_rad[:5], arm.high_rad[:5])
            self._ik_data.qpos[arm.qpos_addrs[5]] = nominal_gripper_rad

            pos_err, zz, site_mat = self._run_4dof_dls(arm, target, pinch_offset, gripper_body_id, 220)
            score = pos_err + (0.05 if zz > -0.90 else 0.0) + 0.001 * (1.0 + zz)
            if score < best_score:
                best_score = score
                best_pos_err = pos_err
                best_q_rad = self._ik_data.qpos[arm.qpos_addrs[:5]].copy()
                best_site_mat = site_mat.copy()

        if wrist_roll_deg is None:
            # Align jaw separation axis (-site_mat[:, 0]) to the nearest 45-deg board diagonal
            # while keeping wrist_roll in the safe forward range [-120, -10] deg so the
            # wrist camera mount stays clear of the shoulder/upper-arm links.
            cur_jaw_deg = float(np.degrees(np.arctan2(-best_site_mat[1, 0], -best_site_mat[0, 0])))
            best_roll_deg = _SAFE_ROLL_CENTER_DEG
            best_roll_dist = 1e9
            for diag in _DIAGONAL_ANGLES_DEG:
                delta_deg = ((diag - cur_jaw_deg + 180.0) % 360.0) - 180.0
                cand_roll = initial_roll_deg + delta_deg
                if -120.0 <= cand_roll <= -10.0:
                    dist = abs(cand_roll - _SAFE_ROLL_CENTER_DEG)
                    if dist < best_roll_dist:
                        best_roll_dist = dist
                        best_roll_deg = cand_roll
            tuned_roll_rad = float(np.clip(np.radians(best_roll_deg), arm.low_rad[4], arm.high_rad[4]))
            mujoco.mj_resetData(self.model, self._ik_data)
            self._ik_data.qpos[arm.qpos_addrs[:4]] = best_q_rad[:4]
            self._ik_data.qpos[arm.qpos_addrs[4]] = tuned_roll_rad
            self._ik_data.qpos[arm.qpos_addrs[5]] = nominal_gripper_rad
            best_pos_err, _, _ = self._run_4dof_dls(arm, target, pinch_offset, gripper_body_id, 50)
            best_q_rad = self._ik_data.qpos[arm.qpos_addrs[:5]].copy()

        return np.degrees(best_q_rad).astype(np.float32), best_pos_err

    def _interpolate_waypoints(
        self,
        waypoints: Sequence[tuple[np.ndarray, int]],
    ) -> list[np.ndarray]:
        """Convert ``[(target_motor_6, n_steps), ...]`` into smooth per-step 6-DoF actions."""
        actions: list[np.ndarray] = []
        if not waypoints:
            return actions
        prev = waypoints[0][0].copy()
        for target, n_steps in waypoints:
            for k in range(1, max(1, n_steps) + 1):
                alpha = 0.5 * (1.0 - np.cos(np.pi * k / max(1, n_steps)))
                cmd = (1.0 - alpha) * prev + alpha * target
                actions.append(cmd.astype(np.float32))
            prev = target.copy()
        return actions

    def plan_pick_and_place(
        self,
        player: str,
        piece_name: str,
        from_pos: Sequence[float],
        to_pos: Sequence[float],
        *,
        is_tray_place: bool = False,
    ) -> list[np.ndarray]:
        """Generate a full 50 Hz joint-space trajectory for picking ``piece_name`` at
        ``from_pos`` and placing it at ``to_pos``, starting and ending at ``rest_qpos``."""
        spec = self.env.piece_specs[piece_name]
        grasp_z_local = spec.dims.grasp_z_local
        hover_z = max(BOARD_TOP_Z + 0.080, BOARD_TOP_Z + grasp_z_local + 0.060)

        src_xy = np.asarray(from_pos[:2], dtype=np.float64)
        dst_xy = np.asarray(to_pos[:2], dtype=np.float64)
        src_surface_z = float(from_pos[2]) if len(from_pos) >= 3 else BOARD_TOP_Z
        pick_z = src_surface_z + grasp_z_local
        dst_surface_z = CAPTURE_TRAY_FLOOR_Z if is_tray_place else BOARD_TOP_Z
        place_z = dst_surface_z + grasp_z_local + 0.0012

        rest = self.env.rest_qpos_deg.copy()
        cur_state = self.env.arm_motor_state(player)

        q_pre_pick, _ = self.solve_arm_ik(
            player, [src_xy[0], src_xy[1], hover_z], pinch_offset=_PINCH_OPEN_OFFSET
        )
        pick_roll = float(q_pre_pick[4])
        q_pick_open, _ = self.solve_arm_ik(
            player,
            [src_xy[0], src_xy[1], pick_z],
            wrist_roll_deg=pick_roll,
            seed_deg=q_pre_pick,
            pinch_offset=_PINCH_OPEN_OFFSET,
        )
        q_pick_close, _ = self.solve_arm_ik(
            player,
            [src_xy[0], src_xy[1], pick_z],
            wrist_roll_deg=pick_roll,
            seed_deg=q_pick_open,
            pinch_offset=_PINCH_CLOSE_OFFSET,
        )
        q_lift, _ = self.solve_arm_ik(
            player,
            [src_xy[0], src_xy[1], hover_z],
            wrist_roll_deg=pick_roll,
            seed_deg=q_pick_close,
            pinch_offset=_PINCH_CLOSE_OFFSET,
        )

        q_pre_place, _ = self.solve_arm_ik(
            player, [dst_xy[0], dst_xy[1], hover_z], seed_deg=q_lift, pinch_offset=_PINCH_CLOSE_OFFSET
        )
        place_roll = float(q_pre_place[4])
        q_place, _ = self.solve_arm_ik(
            player,
            [dst_xy[0], dst_xy[1], place_z],
            wrist_roll_deg=place_roll,
            seed_deg=q_pre_place,
            pinch_offset=_PINCH_CLOSE_OFFSET,
        )
        q_place_open, _ = self.solve_arm_ik(
            player,
            [dst_xy[0], dst_xy[1], place_z],
            wrist_roll_deg=place_roll,
            seed_deg=q_place,
            pinch_offset=_PINCH_OPEN_OFFSET,
        )
        q_retreat, _ = self.solve_arm_ik(
            player,
            [dst_xy[0], dst_xy[1], hover_z],
            wrist_roll_deg=place_roll,
            seed_deg=q_place_open,
            pinch_offset=_PINCH_OPEN_OFFSET,
        )

        def cmd(q5: np.ndarray, grip: float) -> np.ndarray:
            return np.concatenate([q5, [np.float32(grip)]]).astype(np.float32)

        waypoints = [
            (cur_state, 1),
            (cmd(q_pre_pick, _GRIPPER_OPEN_PCT), 40),
            (cmd(q_pre_pick, _GRIPPER_OPEN_PCT), 8),
            (cmd(q_pick_open, _GRIPPER_OPEN_PCT), 26),
            (cmd(q_pick_open, _GRIPPER_OPEN_PCT), 4),
            (cmd(q_pick_close, _GRIPPER_CLOSE_PCT), 20),
            (cmd(q_pick_close, _GRIPPER_CLOSE_PCT), 6),
            (cmd(q_lift, _GRIPPER_CLOSE_PCT), 26),
            (cmd(q_pre_place, _GRIPPER_CLOSE_PCT), 32),
            (cmd(q_place, _GRIPPER_CLOSE_PCT), 24),
            (cmd(q_place, _GRIPPER_CLOSE_PCT), 5),
            (cmd(q_place_open, _GRIPPER_OPEN_PCT), 18),
            (cmd(q_place_open, _GRIPPER_OPEN_PCT), 5),
            (cmd(q_retreat, _GRIPPER_OPEN_PCT), 22),
            (rest, 36),
            (rest, 6),
        ]
        return self._interpolate_waypoints(waypoints)

    def execute_move(
        self,
        move_uci: str,
        *,
        recorder: LeRobotEpisodeRecorder | None = None,
    ) -> dict[str, Any]:
        """Execute a complete legal chess move (captures/castling/en passant included) via IK."""
        player = self.env.active_turn
        instruction = self.env.format_move_instruction(move_uci)
        self.env.set_turn(player, task_description=instruction)

        substeps = self.env.tracker.move_substeps(self.env.data, move_uci)
        moved_piece_name: str | None = None
        captured_piece_name: str | None = None
        total_steps = 0

        for sub in substeps:
            piece_name = sub["piece_name"]
            is_tray = sub["kind"] == "capture"
            if sub["kind"] == "move":
                moved_piece_name = piece_name
            elif sub["kind"] == "capture":
                captured_piece_name = piece_name

            # Re-read live piece pose right before executing substep
            pos, _, _ = self.env.tracker.piece_pose(self.env.data, piece_name)
            traj = self.plan_pick_and_place(
                player,
                piece_name,
                pos,
                sub["to_pos"],
                is_tray_place=is_tray,
            )
            use_fast_physics = recorder is None and self.env.render_mode is None
            for action in traj:
                if use_fast_physics:
                    self.env.step_physics(action)
                else:
                    obs_before = self.env.get_player_observation(player) if recorder else None
                    _, _, _, _, _ = self.env.step(action)
                    if recorder is not None and obs_before is not None:
                        recorder.add_frame(obs_before, action, instruction)
                total_steps += 1

        self.env.commit_move(
            move_uci,
            moved_piece_name=moved_piece_name,
            captured_piece_name=captured_piece_name,
        )
        synced, mismatches = self.env.tracker.check_physical_sync(self.env.data)
        return {
            "move_uci": move_uci,
            "player": player,
            "instruction": instruction,
            "steps": total_steps,
            "synced": synced,
            "mismatches": mismatches,
        }


# ---------------------------------------------------------------------------
# Move Planner (python-chess)
# ---------------------------------------------------------------------------

_PIECE_VALUES: dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.2,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

_CENTER_SQUARES = {chess.E4, chess.D4, chess.E5, chess.D5}
_EXTENDED_CENTER = {chess.C3, chess.D3, chess.E3, chess.F3, chess.C6, chess.D6, chess.E6, chess.F6}


class ChessMovePlanner:
    """Selects legal moves for White and Black using ``python-chess``."""

    def __init__(
        self,
        strategy: str = "heuristic",
        *,
        scripted_moves: Sequence[str] = (),
        seed: int = 0,
    ) -> None:
        self.strategy = strategy
        self.scripted_moves = list(scripted_moves)
        self._script_idx = 0
        self._rng = random.Random(seed)

    def _eval_board(self, board: chess.Board) -> float:
        if board.is_checkmate():
            return -1000.0 if board.turn == chess.WHITE else 1000.0
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.0
        score = 0.0
        for sq, piece in board.piece_map().items():
            val = _PIECE_VALUES[piece.piece_type]
            if sq in _CENTER_SQUARES:
                val += 0.25
            elif sq in _EXTENDED_CENTER:
                val += 0.10
            score += val if piece.color == chess.WHITE else -val
        return score

    def choose_move(self, board: chess.Board) -> str:
        legal = list(board.legal_moves)
        if not legal:
            raise RuntimeError("No legal moves available")

        if self._script_idx < len(self.scripted_moves):
            uci = self.scripted_moves[self._script_idx]
            self._script_idx += 1
            move = chess.Move.from_uci(uci)
            if move in legal:
                return uci

        if self.strategy == "random":
            return self._rng.choice(legal).uci()

        # 2-ply minimax with tiny tie-break noise
        maximizing = board.turn == chess.WHITE
        best_val = -1e9 if maximizing else 1e9
        best_moves: list[chess.Move] = []

        for mv in legal:
            board.push(mv)
            if board.is_checkmate():
                board.pop()
                return mv.uci()
            # 1-ply opponent best reply
            opp_legal = list(board.legal_moves)
            if not opp_legal:
                val = self._eval_board(board)
            else:
                if maximizing:
                    val = min(
                        self._eval_after(board, omv)
                        for omv in opp_legal[:24]
                    )
                else:
                    val = max(
                        self._eval_after(board, omv)
                        for omv in opp_legal[:24]
                    )
            board.pop()

            if (maximizing and val > best_val + 1e-6) or (not maximizing and val < best_val - 1e-6):
                best_val = val
                best_moves = [mv]
            elif abs(val - best_val) <= 1e-6:
                best_moves.append(mv)

        return self._rng.choice(best_moves).uci()

    def _eval_after(self, board: chess.Board, mv: chess.Move) -> float:
        board.push(mv)
        v = self._eval_board(board)
        board.pop()
        return v


# ---------------------------------------------------------------------------
# VLA Policy Agent (LeRobot SmolVLA / ACT / PreTrainedPolicy)
# ---------------------------------------------------------------------------


def _default_so101_stats() -> dict[str, dict[str, np.ndarray]]:
    """Fallback normalization stats for un-finetuned base VLAs (e.g. smolvla_base)."""
    mean = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 50.0], dtype=np.float32)
    std = np.array([60.0, 60.0, 60.0, 60.0, 90.0, 35.0], dtype=np.float32)
    return {
        "observation.state": {"mean": mean, "std": std},
        "action": {"mean": mean, "std": std},
    }


class VLAChessAgent:
    """Independent per-player VLA policy runner using LeRobot (e.g. ``lerobot/smolvla_base``)."""

    def __init__(
        self,
        player: str,
        *,
        policy_path: str = "lerobot/smolvla_base",
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        if player not in ("white", "black"):
            raise ValueError(f"player must be 'white' or 'black', got {player!r}")
        self.player = player
        self.policy_path = policy_path
        self.rename_map: dict[str, str] = {
            "observation.images.overhead": "observation.images.camera1",
            f"observation.images.{player}_wrist": "observation.images.camera2",
        }

        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = resolved_device

        cfg = PreTrainedConfig.from_pretrained(policy_path, local_files_only=local_files_only)
        cfg.device = resolved_device

        policy_cls = get_policy_class(cfg.type)
        try:
            self.policy = policy_cls.from_pretrained(
                policy_path, config=cfg, local_files_only=local_files_only
            )
        except OSError:
            # Allow config-only instantiation when running offline against config-only cache
            self.policy = policy_cls(cfg)
        self.policy.to(resolved_device)
        self.policy.eval()

        try:
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                cfg,
                pretrained_path=policy_path,
                preprocessor_overrides={
                    "device_processor": {"device": resolved_device},
                    "rename_observations_processor": {"rename_map": self.rename_map},
                },
            )
        except Exception:
            self.preprocessor, self.postprocessor = make_pre_post_processors(
                cfg,
                dataset_stats=_default_so101_stats(),
                preprocessor_overrides={
                    "device_processor": {"device": resolved_device},
                    "rename_observations_processor": {"rename_map": self.rename_map},
                },
            )
        self._torch = torch

    def reset(self) -> None:
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def select_action(self, obs: dict[str, Any], task_description: str) -> np.ndarray:
        """Compute one 6-DoF ``so_follower`` action from raw env observation and task prompt."""
        torch = self._torch
        pixels = obs["pixels"]
        overhead = pixels["overhead"]
        wrist_key = f"{self.player}_wrist" if f"{self.player}_wrist" in pixels else "wrist"
        wrist = pixels[wrist_key]

        def to_img_tensor(img: np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
            return t

        state = torch.from_numpy(np.asarray(obs["agent_pos"], dtype=np.float32))
        batch: dict[str, Any] = {
            "observation.images.overhead": to_img_tensor(overhead),
            f"observation.images.{self.player}_wrist": to_img_tensor(wrist),
            "observation.state": state,
            "task": task_description,
        }
        batch = self.preprocessor(batch)
        with torch.inference_mode():
            action = self.policy.select_action(batch)
        action = self.postprocessor(action)
        action_np = action.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return action_np


# ---------------------------------------------------------------------------
# Optional LeRobot Dataset Recorder
# ---------------------------------------------------------------------------


class LeRobotEpisodeRecorder:
    """Records 50 Hz SO-101 chess episodes in LeRobotDataset format for SmolVLA fine-tuning."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        *,
        fps: int = 50,
        obs_height: int = 256,
        obs_width: int = 256,
    ) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        features = {
            "observation.images.overhead": {
                "dtype": "video",
                "shape": (obs_height, obs_width, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.images.wrist": {
                "dtype": "video",
                "shape": (obs_height, obs_width, 3),
                "names": ["height", "width", "channel"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (len(SO101_MOTOR_NAMES),),
                "names": list(SO101_MOTOR_NAMES),
            },
            "action": {
                "dtype": "float32",
                "shape": (len(SO101_MOTOR_NAMES),),
                "names": list(SO101_MOTOR_NAMES),
            },
        }
        self.dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=fps,
            features=features,
            root=str(root),
            robot_type="so_follower",
            use_videos=True,
        )

    def add_frame(self, player_obs: dict[str, Any], action: np.ndarray, task: str) -> None:
        wrist = player_obs["pixels"]["wrist"]
        frame = {
            "observation.images.overhead": player_obs["pixels"]["overhead"],
            "observation.images.wrist": wrist,
            "observation.state": np.asarray(player_obs["agent_pos"], dtype=np.float32),
            "action": np.asarray(action, dtype=np.float32),
            "task": task,
        }
        self.dataset.add_frame(frame)

    def save_episode(self) -> None:
        self.dataset.save_episode()

    def finalize(self) -> None:
        self.dataset.finalize()


# ---------------------------------------------------------------------------
# Move Completion Check & Turn-Based Match Loop
# ---------------------------------------------------------------------------


def _is_move_physically_complete(
    env: ChessDualSO101Env,
    player: str,
    piece_name: str,
    target_pos: Sequence[float],
    *,
    pos_tol_m: float = 0.014,
) -> bool:
    pos, _, vel = env.tracker.piece_pose(env.data, piece_name)
    xy_err = float(np.hypot(pos[0] - target_pos[0], pos[1] - target_pos[1]))
    speed = float(np.linalg.norm(vel))
    motor_state = env.arm_motor_state(player)
    gripper_released = float(motor_state[-1]) >= 12.0
    arm_parked = env.is_arm_at_rest(player, tol_deg=12.0)
    return xy_err <= pos_tol_m and speed < 0.05 and gripper_released and arm_parked


def run_vla_turn(
    env: ChessDualSO101Env,
    agent: VLAChessAgent,
    move_uci: str,
    *,
    max_steps_per_move: int = 250,
    video_frames: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run one VLA closed-loop turn at 50 Hz until physical completion or step timeout."""
    player = env.active_turn
    assert player == agent.player
    instruction = env.format_move_instruction(move_uci)
    env.set_turn(player, task_description=instruction)
    agent.reset()

    substeps = env.tracker.move_substeps(env.data, move_uci)
    target_sub = next((s for s in substeps if s["kind"] == "move"), substeps[-1])
    piece_name = target_sub["piece_name"]
    target_pos = target_sub["to_pos"]

    completed = False
    steps = 0
    obs = env.get_player_observation(player)
    for _ in range(max_steps_per_move):
        action = agent.select_action(obs, instruction)
        _, _, _, _, _ = env.step(action)
        obs = env.get_player_observation(player)
        steps += 1
        if video_frames is not None:
            frame = env.render()
            if frame is not None:
                video_frames.append(frame)
        if _is_move_physically_complete(env, player, piece_name, target_pos):
            completed = True
            break

    # Park arm safely before handing control to opponent
    env.park_arm(player, n_control_steps=20)
    return {
        "move_uci": move_uci,
        "player": player,
        "instruction": instruction,
        "steps": steps,
        "completed": completed,
    }


def run_match(
    *,
    mode: str = "ik",
    policy_path: str = "lerobot/smolvla_base",
    black_policy_path: str | None = None,
    planner_strategy: str = "heuristic",
    scripted_moves: Sequence[str] = (),
    max_turns: int = 8,
    max_steps_per_move: int = 250,
    render_mode: str | None = None,
    video_path: str | None = None,
    record_dir: str | None = None,
    record_repo_id: str = "local/so101_chess",
    seed: int = 0,
) -> dict[str, Any]:
    """Run a turn-based dual-arm chess match in IK, VLA, or dataset-recording mode."""
    env = ChessDualSO101Env(render_mode=render_mode)
    env.reset(seed=seed)

    planner = ChessMovePlanner(planner_strategy, scripted_moves=scripted_moves, seed=seed)
    ik_oracle = ChessIKOracle(env)

    white_agent: VLAChessAgent | None = None
    black_agent: VLAChessAgent | None = None
    if mode == "vla":
        white_agent = VLAChessAgent("white", policy_path=policy_path)
        black_agent = VLAChessAgent("black", policy_path=black_policy_path or policy_path)

    recorder: LeRobotEpisodeRecorder | None = None
    if record_dir is not None:
        recorder = LeRobotEpisodeRecorder(
            repo_id=record_repo_id,
            root=record_dir,
            fps=env.fps,
            obs_height=env.obs_height,
            obs_width=env.obs_width,
        )

    video_frames: list[np.ndarray] | None = [] if (video_path and render_mode == "rgb_array") else None
    turn_logs: list[dict[str, Any]] = []

    try:
        for turn_idx in range(max_turns):
            if env.board.is_game_over():
                break
            move_uci = planner.choose_move(env.board)
            player = env.active_turn

            if mode in ("ik", "record"):
                res = ik_oracle.execute_move(move_uci, recorder=recorder)
                if recorder is not None:
                    recorder.save_episode()
                if video_frames is not None:
                    frame = env.render()
                    if frame is not None:
                        video_frames.append(frame)
            elif mode == "vla":
                agent = white_agent if player == "white" else black_agent
                assert agent is not None
                res = run_vla_turn(
                    env,
                    agent,
                    move_uci,
                    max_steps_per_move=max_steps_per_move,
                    video_frames=video_frames,
                )
                # Advance logical board state after turn (in pure VLA mode, sync from physical
                # board if moved, or push planned move so game progression continues cleanly)
                substeps = env.tracker.move_substeps(env.data, move_uci)
                moved = next((s["piece_name"] for s in substeps if s["kind"] == "move"), None)
                env.commit_move(move_uci, moved_piece_name=moved)
            else:
                raise ValueError(f"Unsupported mode {mode!r}; expected 'ik', 'vla', or 'record'")

            res["turn"] = turn_idx + 1
            res["fen"] = env.fen
            turn_logs.append(res)
            print(
                f"[Turn {turn_idx + 1:02d}] {player.upper():5s} | {move_uci:5s} | "
                f"steps={res['steps']:3d} | {res['instruction']}"
            )
    finally:
        if recorder is not None:
            recorder.finalize()
        if video_frames:
            import imageio.v3 as iio

            Path(video_path).parent.mkdir(parents=True, exist_ok=True)
            iio.imwrite(video_path, np.stack(video_frames, axis=0), fps=env.fps)
        env.close()

    return {
        "turns": turn_logs,
        "final_fen": env.fen,
        "game_over": env.board.is_game_over(),
        "outcome": str(env.board.outcome()) if env.board.is_game_over() else None,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual SO-101 Arm Chess Self-Play")
    parser.add_argument("--mode", choices=["ik", "vla", "record"], default="ik")
    parser.add_argument("--policy.path", dest="policy_path", default="lerobot/smolvla_base")
    parser.add_argument("--black-policy.path", dest="black_policy_path", default=None)
    parser.add_argument("--planner", choices=["heuristic", "scripted", "random"], default="heuristic")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-steps-per-move", type=int, default=100)
    parser.add_argument("--render-mode", choices=["none", "rgb_array", "human"], default="none")
    parser.add_argument("--video-path", default=None)
    parser.add_argument("--record-dir", default=None)
    parser.add_argument("--record-repo-id", default="local/so101_chess")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    args = _parse_args()
    rm = None if args.render_mode == "none" else args.render_mode
    summary = run_match(
        mode=args.mode,
        policy_path=args.policy_path,
        black_policy_path=args.black_policy_path,
        planner_strategy=args.planner,
        max_turns=args.max_turns,
        max_steps_per_move=args.max_steps_per_move,
        render_mode=rm,
        video_path=args.video_path,
        record_dir=args.record_dir,
        record_repo_id=args.record_repo_id,
        seed=args.seed,
    )
    print("Match finished:", summary["final_fen"], "turns:", len(summary["turns"]))

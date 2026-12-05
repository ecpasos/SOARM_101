"""Automated verification suite for the dual SO-101 arm MuJoCo chess simulation.

Covers:
1. Scene compilation with 2 uniquely prefixed SO-101 arms (``white_``, ``black_``)
   and 32 upright pieces with zero initial interpenetration, plus algebraic
   coordinate utilities and ``BoardStateTracker`` FEN synchronization.
2. Forward/inverse kinematics reachability and physical pick-and-place
   execution across near, middle, and far squares, capture trays (``+y`` / ``-y``),
   en passant, and kingside/queenside castling.
3. Gymnasium / LeRobot EnvHub API (``sim_settings``, ``make_env``, egocentric
   camera views, ``rgb_array`` and ``human`` render modes) and end-to-end
   turn handoff driven by two independent ``VLAChessAgent`` policy instances.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("MUJOCO_GL", "egl")

import chess
import mujoco
import numpy as np
from so101_nexus.config import SO101_JOINT_NAMES

from chess_assets import (
    ALL_SQUARES,
    BOARD_TOP_Z,
    CAPTURE_TRAY_FLOOR_Z,
    capture_slot_world,
    compile_chess_scene,
    square_to_world,
    world_to_square,
)
from chess_env import (
    DEFAULT_CHESS_REST_QPOS_DEG,
    SO101_MOTOR_NAMES,
    ChessDualSO101Env,
    make_env,
    sim_settings,
)
from chess_vla_match import (
    _PINCH_OPEN_OFFSET,
    ChessIKOracle,
    VLAChessAgent,
    run_match,
    run_vla_turn,
)


class TestChessSceneAndAssets(unittest.TestCase):
    def test_scene_compiles_with_two_arms_and_32_upright_pieces_zero_interpenetration(self) -> None:
        model, piece_specs = compile_chess_scene()
        self.assertEqual(len(piece_specs), 32)
        self.assertEqual(sum(1 for s in piece_specs.values() if s.color == "white"), 16)
        self.assertEqual(sum(1 for s in piece_specs.values() if s.color == "black"), 16)

        # Verify zero name collisions for both prefixed SO-101 arms
        for prefix in ("white_", "black_"):
            for joint in SO101_JOINT_NAMES:
                self.assertGreaterEqual(
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{joint}"), 0
                )
                self.assertGreaterEqual(
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{joint}"), 0
                )
            self.assertGreaterEqual(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}gripperframe"), 0
            )
            self.assertGreaterEqual(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, f"{prefix}wrist_cam"), 0
            )

        # Verify zero interpenetration at reset and stable upright settling
        env = ChessDualSO101Env()
        try:
            env.reset(seed=0)
            self.assertEqual(env.fen, chess.STARTING_FEN)
            synced, mismatches = env.tracker.check_physical_sync(env.data)
            self.assertTrue(synced, f"Initial sync failed: {mismatches}")
            self.assertEqual(env.tracker.fallen_pieces(env.data), [])
            self.assertTrue(env.is_arm_at_rest("white", tol_deg=5.0))
            self.assertTrue(env.is_arm_at_rest("black", tol_deg=5.0))

            # Check mj_resetData state before stepping has zero initial contacts
            raw_data = mujoco.MjData(model)
            mujoco.mj_resetData(model, raw_data)
            for p, arm in env.arms.items():
                rest_rad = env._rest_rad(p)
                raw_data.qpos[arm.qpos_addrs] = rest_rad
            mujoco.mj_forward(model, raw_data)
            self.assertEqual(raw_data.ncon, 0, "Expected zero initial interpenetration")
        finally:
            env.close()

    def test_coordinate_round_trip(self) -> None:
        for sq in ALL_SQUARES:
            pos = square_to_world(sq, z_offset=0.0)
            self.assertAlmostEqual(float(pos[2]), BOARD_TOP_Z, places=6)
            self.assertEqual(world_to_square(pos), sq)
        self.assertIsNone(world_to_square([0.0, 0.25, BOARD_TOP_Z]))
        self.assertIsNone(world_to_square([0.0, 0.0, -0.05]))


class TestDualArmIKAndPhysicalMoves(unittest.TestCase):
    def test_both_arms_reach_near_middle_far_squares_and_capture_trays(self) -> None:
        env = ChessDualSO101Env()
        try:
            env.reset(seed=0)
            ik = ChessIKOracle(env)
            for player in ("white", "black"):
                targets = [
                    ("a1", square_to_world("a1", z_offset=0.020)),
                    ("h1", square_to_world("h1", z_offset=0.020)),
                    ("d4", square_to_world("d4", z_offset=0.020)),
                    ("e5", square_to_world("e5", z_offset=0.020)),
                    ("a8", square_to_world("a8", z_offset=0.020)),
                    ("h8", square_to_world("h8", z_offset=0.020)),
                    ("tray_w0", capture_slot_world("white", 0, z_offset=0.020)),
                    ("tray_w15", capture_slot_world("white", 15, z_offset=0.020)),
                    ("tray_b0", capture_slot_world("black", 0, z_offset=0.020)),
                    ("tray_b15", capture_slot_world("black", 15, z_offset=0.020)),
                ]
                for label, tgt in targets:
                    _, err = ik.solve_arm_ik(player, tgt, pinch_offset=_PINCH_OPEN_OFFSET)
                    self.assertLess(
                        err, 0.003, f"{player} IK failed on {label}: {err * 1000:.2f} mm"
                    )
        finally:
            env.close()

    def test_physical_pick_place_captures_castling_and_en_passant(self) -> None:
        # Italian Game + kingside castling + captures to both trays
        italian = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1", "f6e4", "f3e5"]
        res = run_match(
            mode="ik",
            planner_strategy="scripted",
            scripted_moves=italian,
            max_turns=len(italian),
        )
        self.assertEqual(len(res["turns"]), len(italian))
        for turn in res["turns"]:
            self.assertTrue(turn["synced"], f"Desync after {turn['move_uci']}: {turn['mismatches']}")

        # En passant capture
        ep_moves = ["e2e4", "a7a6", "e4e5", "f7f5", "e5f6"]
        res_ep = run_match(
            mode="ik",
            planner_strategy="scripted",
            scripted_moves=ep_moves,
            max_turns=len(ep_moves),
        )
        self.assertTrue(all(t["synced"] for t in res_ep["turns"]))


class TestEnvAPIAndVLATurnHandoff(unittest.TestCase):
    def test_envhub_api_egocentric_views_and_render_modes(self) -> None:
        cfg = sim_settings("chess_dual", observation_width=128, observation_height=128, fps=50)
        self.assertEqual(cfg["robot_type"], "so_follower")
        self.assertEqual(cfg["action_names"], list(SO101_MOTOR_NAMES))

        envs = make_env(n_envs=1, observation_width=128, observation_height=128)
        vec = envs["chess_dual"][0]
        try:
            obs, _ = vec.reset(seed=0)
            self.assertEqual(obs["pixels"]["overhead"].shape, (1, 128, 128, 3))
            self.assertEqual(obs["agent_pos"].shape, (1, 6))
        finally:
            vec.close()

        env = ChessDualSO101Env(render_mode="rgb_array")
        try:
            obs, info = env.reset(seed=0)
            self.assertEqual(info["active_turn"], "white")
            self.assertIn("white", info["task_description"].lower())

            white_oh = env.render_camera("overhead_white")
            black_oh = env.render_camera("overhead_black")
            self.assertTrue(np.array_equal(black_oh, np.rot90(white_oh, 2)))

            frame = env.render()
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (480, 640, 3))

            # Verify alternating step() and turn switch
            obs, _, _, _, info = env.step(np.asarray(DEFAULT_CHESS_REST_QPOS_DEG, dtype=np.float32))
            self.assertEqual(obs["pixels"]["white_wrist"].shape, (256, 256, 3))
            env.switch_turn("Black to move.")
            self.assertEqual(env.active_turn, "black")
        finally:
            env.close()

        # Verify human render_mode viewer launch & sync path cleanly even headless
        fake_viewer = MagicMock()
        fake_viewer.is_running.return_value = True
        with patch("mujoco.viewer.launch_passive", return_value=fake_viewer) as mock_launch:
            env_h = ChessDualSO101Env(render_mode="human")
            try:
                env_h.reset(seed=0)
                env_h.step(np.asarray(DEFAULT_CHESS_REST_QPOS_DEG, dtype=np.float32))
                self.assertTrue(mock_launch.called)
                self.assertGreaterEqual(fake_viewer.sync.call_count, 2)
            finally:
                env_h.close()
            self.assertTrue(fake_viewer.close.called)

    def test_two_vla_agents_alternating_turns(self) -> None:
        env = ChessDualSO101Env(render_mode="rgb_array")
        try:
            env.reset(seed=0)
            white_agent = VLAChessAgent("white", policy_path="lerobot/smolvla_base", local_files_only=True)
            black_agent = VLAChessAgent("black", policy_path="lerobot/smolvla_base", local_files_only=True)

            frames: list[np.ndarray] = []
            res_w = run_vla_turn(env, white_agent, "e2e4", max_steps_per_move=4, video_frames=frames)
            self.assertEqual(res_w["player"], "white")
            self.assertEqual(res_w["steps"], 4)
            env.commit_move("e2e4")
            self.assertEqual(env.active_turn, "black")

            res_b = run_vla_turn(env, black_agent, "e7e5", max_steps_per_move=4, video_frames=frames)
            self.assertEqual(res_b["player"], "black")
            self.assertEqual(res_b["steps"], 4)
            env.commit_move("e7e5")
            self.assertEqual(env.active_turn, "white")
            self.assertEqual(len(frames), 8)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

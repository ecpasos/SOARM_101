# SO-ARM101 Colored Block Sorting (LeRobot EnvHub + MuJoCo)

A MuJoCo tabletop environment for **HuggingFace LeRobot** ([EnvHub](lerobot/docs/source/envhub.mdx)) where an **SO-ARM101** robot picks up colored blocks (`red`, `green`, `blue` by default) and sorts them into matching 3D open-top bins.

The environment exposes SO-101 hardware-twin conventions (`robot_type: "so_follower"`, `shoulder_pan.pos ... gripper.pos` in degrees and `[0, 100]` gripper travel), RGB cameras (`overhead` and `wrist`), dynamic language instructions (`task_description`), and interactive MuJoCo 3D viewing (`render_mode="human"`), so it works directly with LeRobot's built-in CLI tools (`lerobot-eval`, `lerobot-rollout`, `lerobot-record`, `lerobot-teleoperate`, `lerobot-train`, `lerobot-replay`, and `lerobot-env-server`).

## Project Structure

- [env.py](env.py) — LeRobot EnvHub entry point (`BinSortEnv`, `sim_settings`, `make_env`)
- [requirements.txt](requirements.txt) — Runtime simulator dependencies (`gymnasium`, `mujoco`, `numpy`, `so101-nexus`)
- [lerobot/](lerobot/) — Cloned HuggingFace `lerobot` repository (editable-installed in `.venv`)

## Environment Details

| Item | Specification |
| --- | --- |
| Suite / Task ID | `bin_sort` / `0` |
| Control mode | `position` (absolute SO-101 joint targets) |
| State & action features | `shoulder_pan.pos`, `shoulder_lift.pos`, `elbow_flex.pos`, `wrist_flex.pos`, `wrist_roll.pos` (deg), `gripper.pos` (`[0, 100]`) |
| Cameras | `observation.images.overhead` (`256x256x3`), `observation.images.wrist` (`256x256x3`) |
| Control rate | `50` Hz default (configurable via `fps` in `make_env_kwargs`) |
| Episode limit | `1200` steps default (configurable via `episode_length` in `make_env_kwargs`) |
| Language instruction | Dynamically updates to the next unsorted block: `"Pick up the <color> block and place it in the <color> bin."` |
| Success & metrics | `info["is_success"]` when all blocks rest inside their matching bins; `info["metrics"]` tracks `num_sorted`, `blocks_total`, `progress` |

## Commands (Using LeRobot CLI Tools)

Run commands with `.venv/bin/lerobot-*` from `/home/epasos/so101-sim`.

### 1. Evaluate a Policy & View in MuJoCo (`lerobot-eval`)

Evaluate a checkpoint (or `--policy.type=act` / `--policy.type=smolvla` with feature specs) and open the interactive MuJoCo 3D viewer (`render_mode="human"` requires `--eval.use_async_envs=false --eval.batch_size=1`):

```bash
.venv/bin/lerobot-eval \
  --env.type=envhub \
  --env.hub_path=. \
  --env.trust_remote_code=true \
  --env.make_env_kwargs='{"render_mode": "human"}' \
  --policy.path=<your-policy-dir-or-hub-id> \
  --eval.use_async_envs=false \
  --eval.batch_size=1 \
  --eval.n_episodes=5
```

For fast headless batched evaluation (automatically saves rollout MP4s under `outputs/eval/.../videos/`):

```bash
.venv/bin/lerobot-eval \
  --env.type=envhub \
  --env.hub_path=. \
  --env.trust_remote_code=true \
  --policy.path=<your-policy-dir-or-hub-id> \
  --eval.n_episodes=10 \
  --eval.batch_size=2
```

### 2. Run a Policy on the Simulated Robot (`lerobot-rollout`)

Drive the simulation behind LeRobot's `SimRobot` interface (`--robot.type=sim`), optionally opening both Rerun camera streams (`--display_data=true`) and the MuJoCo 3D viewer (`"render_mode": "human"`):

```bash
.venv/bin/lerobot-rollout \
  --strategy.type=base \
  --robot.type=sim \
  --robot.env.type=envhub \
  --robot.env.hub_path=. \
  --robot.env.trust_remote_code=true \
  --robot.env.make_env_kwargs='{"render_mode": "human"}' \
  --policy.path=<your-policy-dir-or-hub-id> \
  --fps=50 \
  --display_data=true
```

### 3. VLA Setup (`lerobot/smolvla_base`) vs Lightweight Policies (`act` / `diffusion`)

- **VLA (`smolvla`)**: Our `observation.images.overhead` and `observation.images.wrist` cameras map directly to `lerobot/smolvla_base`'s camera inputs via `--rename_map`:

  ```bash
  --rename_map='{"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
  ```

  - Fine-tune with `lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=<your-dataset> --rename_map='{"observation.images.overhead": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' ...` (GPU recommended for training a 450M VLA).
  - Evaluate / deploy a fine-tuned SmolVLA checkpoint with `lerobot-eval` or `lerobot-rollout` using the same `--rename_map`.

- **Faster CPU / small-compute alternatives (`act`, `diffusion`)**: Action Chunking with Transformers (`--policy.type=act`) and Diffusion Policy (`--policy.type=diffusion`) train and infer much faster on a laptop CPU if you want quick iteration before scaling up to SmolVLA.

### 4. Teleoperate & Record Datasets (`lerobot-teleoperate`, `lerobot-record`)

Because `env.py` declares `so_follower` units (`shoulder_pan.pos ... gripper.pos`), an SO-101 leader arm plugs directly into `lerobot-teleoperate` and `lerobot-record` and opens the MuJoCo 3D viewer:

```bash
.venv/bin/lerobot-teleoperate \
  --robot.type=sim \
  --robot.env.type=envhub \
  --robot.env.hub_path=. \
  --robot.env.trust_remote_code=true \
  --robot.env.make_env_kwargs='{"render_mode": "human"}' \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM0 \
  --teleop.id=my_leader \
  --fps=50 \
  --display_data=true
```

To record demonstrations to disk (use `--dataset.reset_time_s=0` since simulation resets automatically):

```bash
.venv/bin/lerobot-record \
  --robot.type=sim \
  --robot.env.type=envhub \
  --robot.env.hub_path=. \
  --robot.env.trust_remote_code=true \
  --robot.env.make_env_kwargs='{"render_mode": "human"}' \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM0 \
  --teleop.id=my_leader \
  --fps=50 \
  --dataset.repo_id=<user>/so101_bin_sort \
  --dataset.single_task="Pick up the colored blocks and place them in their matching bins." \
  --dataset.num_episodes=20 \
  --dataset.reset_time_s=0
```

### 5. Serve Remotely (`lerobot-env-server`)

```bash
.venv/bin/lerobot-env-server --envhub=. --trust_remote_code=true
```

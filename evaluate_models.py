from pathlib import Path
import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import loadmat

from helpers.generate_trajectory import (
    generate_student_trajectory,
    generate_teacher_trajectory,
)
from helpers.model_loader import load_student_from_save, load_teacher_components
from helpers.position_features import make_position_features


ROOT = Path.cwd()
DATA_PATH = ROOT / "data" / "NavierStokes_V1e-5_N1200_T20.mat"

TRAIN_SIZE = 1000
TEST_SIZE = 200
GRID_SIZE = 64


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--model-type",
        choices=["teacher", "student"],
        required=True,
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DATA_PATH,
    )
    return parser.parse_args()


args = parse_args()

u_all = loadmat(args.data_path)["u"].astype(np.float32)
u_test = u_all[TRAIN_SIZE : TRAIN_SIZE + TEST_SIZE]
u_test = np.transpose(u_test, (0, 3, 1, 2))
u_test_jax = jnp.asarray(u_test)

pos = make_position_features(GRID_SIZE, GRID_SIZE)

if args.model_type == "teacher":
    model, _, _ = load_teacher_components(args.model_dir)

    def rollout(w0):
        return generate_teacher_trajectory(
            model, w0, u_test.shape[1], pos
        )

else:
    model, _ = load_student_from_save(args.model_dir)

    def rollout(w0):
        return generate_student_trajectory(
            model, w0, u_test.shape[1], pos
        )


single_rollout = jax.jit(rollout)
batch_rollout = jax.jit(jax.vmap(rollout))

# Compile first so execution timings do not include JAX compilation.
jax.block_until_ready(single_rollout(u_test_jax[0, 0]))
jax.block_until_ready(batch_rollout(u_test_jax[:, 0]))

t0 = time.perf_counter()
single_trajectory = single_rollout(u_test_jax[0, 0])
jax.block_until_ready(single_trajectory)
single_trajectory_time = time.perf_counter() - t0

t0 = time.perf_counter()
trajectories = batch_rollout(u_test_jax[:, 0])
jax.block_until_ready(trajectories)
batch_time = time.perf_counter() - t0

prediction = np.asarray(trajectories)[..., 0]
diff_norms = np.linalg.norm(
    (prediction - u_test).reshape(TEST_SIZE, u_test.shape[1], -1),
    axis=2,
)
target_norms = np.linalg.norm(
    u_test.reshape(TEST_SIZE, u_test.shape[1], -1),
    axis=2,
)
normalized_mse = diff_norms / target_norms
normalized_mse_per_step = np.mean(normalized_mse, axis=0)
normalized_mse_per_trajectory = np.mean(normalized_mse, axis=1)

model_name = args.model_dir.name if args.model_type == "student" else "teacher"

args.results_dir.mkdir(parents=True, exist_ok=True)
results_path = args.results_dir / f"{model_name}.json"

results = {
    "model_type": args.model_type,
    "model_name": model_name,
    "normalized_mse_per_step": normalized_mse_per_step.tolist(),
    "normalized_mse_per_trajectory": normalized_mse_per_trajectory.tolist(),
    "single_trajectory_time": single_trajectory_time,
    "batch_200_time": batch_time,
    "batch_time_per_trajectory": batch_time / TEST_SIZE,
}

with open(results_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
print("saved =", results_path)

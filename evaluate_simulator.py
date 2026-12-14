from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat


ROOT = Path.cwd()
DATA_PATH = ROOT / "data" / "NavierStokes_V1e-5_N1200_T20.mat"
SOLVER_PATH = ROOT / "fourierflow_v020" / "fourierflow" / "builders" / "synthetic" / "ns_2d.py"
RESULTS_DIR = ROOT / "results" / "simulators"

TRAIN_SIZE = 1000
TEST_SIZE = 200
GRID_SIZE = 64


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", type=int, default=GRID_SIZE)
    parser.add_argument("--delta-t", type=float, default=1e-4)

    parser.add_argument(
        "--solver-path",
        type=Path,
        default=SOLVER_PATH,
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DATA_PATH,
    )

    return parser.parse_args()

args = parse_args()

if args.resolution <= 0:
    raise ValueError("resolution must be positive")
if args.delta_t <= 0:
    raise ValueError("delta-t must be positive")

simulator_resolution = args.resolution

spec = spec_from_file_location("ns_2d", args.solver_path)
ns_2d = module_from_spec(spec)
spec.loader.exec_module(ns_2d)

u_all = loadmat(args.data_path)["u"].astype(np.float32)
u_test = u_all[TRAIN_SIZE : TRAIN_SIZE + TEST_SIZE]
u_test = np.transpose(u_test, (0, 3, 1, 2))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device =", device)


def resize_initial_conditions(w0):
    if simulator_resolution == GRID_SIZE:
        return w0
    return F.interpolate(
        w0.unsqueeze(1),
        size=(simulator_resolution, simulator_resolution),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)


def simulate(w0):
    future, _ = ns_2d.solve_navier_stokes_2d(
        w0=w0,
        visc=1e-5,
        T=19.0,
        delta_t=args.delta_t,
        record_steps=19,
        force="li",
    )
    return future


def resize_future_frames(future):
    if simulator_resolution == GRID_SIZE:
        return future
    future_tensor = torch.from_numpy(future).permute(0, 3, 1, 2)
    return F.interpolate(
        future_tensor,
        size=(GRID_SIZE, GRID_SIZE),
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1).numpy()


# Measure one complete 20-frame trajectory.
w0_single = torch.tensor(u_test[0, 0], device=device).unsqueeze(0)
w0_single = resize_initial_conditions(w0_single)
if device.type == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
simulate(w0_single)
if device.type == "cuda":
    torch.cuda.synchronize()
single_trajectory_time = time.perf_counter() - t0

# Simulate all 200 test trajectories concurrently.
w0_batch = torch.tensor(u_test[:, 0], device=device)
w0_batch = resize_initial_conditions(w0_batch)
if device.type == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()
future = simulate(w0_batch)
if device.type == "cuda":
    torch.cuda.synchronize()
batch_time = time.perf_counter() - t0

future = resize_future_frames(future)
trajectory = np.concatenate([u_test[:, 0, ..., None], future], axis=-1)
prediction = np.transpose(trajectory, (0, 3, 1, 2))
diff_norms = np.linalg.norm(
    (prediction - u_test).reshape(TEST_SIZE, u_test.shape[1], -1), axis=2
)
target_norms = np.linalg.norm(
    u_test.reshape(TEST_SIZE, u_test.shape[1], -1), axis=2
)
normalized_mse = diff_norms / target_norms
normalized_mse_per_step = np.mean(normalized_mse, axis=0)
normalized_mse_per_trajectory = np.mean(normalized_mse, axis=1)

results = {
    "device": str(device),
    "dataset_resolution": GRID_SIZE,
    "simulator_resolution": simulator_resolution,
    "delta_t": args.delta_t,
    "single_trajectory_time": single_trajectory_time,
    "batch_200_time": batch_time,
    "batch_time_per_trajectory": batch_time / TEST_SIZE,
    "normalized_mse_per_step": normalized_mse_per_step.tolist(),
    "normalized_mse_per_trajectory": normalized_mse_per_trajectory.tolist(),
}

args.results_dir.mkdir(parents=True, exist_ok=True)
results_path = args.results_dir / (
    f"simulator_resolution{simulator_resolution}_dt{args.delta_t:g}.json"
)

with open(results_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
print("saved =", results_path)

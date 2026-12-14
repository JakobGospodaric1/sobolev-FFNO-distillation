from pathlib import Path
import time
import gc

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import loadmat

from helpers.model_loader import load_teacher_components, load_student_from_save


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "NavierStokes_V1e-5_N1200_T20.mat"
MODELS_DIR = ROOT / "models"

# Evaluate all held-out simulation trajectories (dataset indices 1000 through 1199).
TRAIN_SIZE = 1000
TEST_SIZE = 200
COLUMN_BATCH_SIZE = 16
EPSILON = 1e-12

STUDENT_LAYERS = [3, 6, 12]
STUDENT_GROUPS = [
    "students_baseline",
    "students_sobolev_matched_time",
    "students_sobolev_100k",
    "students_sobolev_adaptive_matched_time",
    "students_sobolev_adaptive_100k",
]


def make_next_frame_function(model, model_type, position_features, shape):
    # One prediction from the shared simulation frame; positions and parameters are fixed.
    def next_frame(input_flat):
        frame = input_flat.reshape(shape)[..., None]
        if model_type == "teacher":
            prediction = model.predict_next(frame[None, ...], position_features)[0]
        else:
            model_input = jnp.concatenate([frame, position_features], axis=-1)
            prediction = model(model_input)
        return prediction.reshape(-1)

    return next_frame


def make_jacobian_function(next_frame, shape, batch_size):
    # Build once per model. The input frame is an argument so JAX reuses the
    # compiled function across all test trajectories instead of recompiling each one.
    num_pixels = int(np.prod(shape))

    @jax.jit
    def compute_columns(input_flat, indices):
        # Every coordinate direction is included: this computes the full Jacobian.
        directions = jax.nn.one_hot(indices, num_pixels, dtype=input_flat.dtype)
        return jax.vmap(lambda direction: jax.jvp(
            next_frame, (input_flat,), (direction,),
        )[1])(directions)

    def compute_jacobian(input_frame):
        input_flat = jnp.asarray(input_frame, dtype=jnp.float32).reshape(-1)
        jacobian = np.empty((num_pixels, num_pixels), dtype=np.float32)
        for start in range(0, num_pixels, batch_size):
            stop = min(start + batch_size, num_pixels)
            # Pad the last batch with zero directions to keep the compiled shape fixed.
            indices = jnp.arange(batch_size) + start
            columns = np.asarray(compute_columns(input_flat, indices))
            jacobian[:, start:stop] = columns[:stop - start].T
        if not np.isfinite(jacobian).all():
            raise ValueError("Jacobian contains NaN or infinity; losses would be invalid.")
        return jacobian

    return compute_jacobian


def jacobian_losses(student_jacobian, teacher_jacobian):
    # Accumulate on CPU in float64 for accurate sums of all matrix entries.
    difference = student_jacobian.astype(np.float64) - teacher_jacobian
    squared_error = np.sum(difference ** 2)
    teacher_squared_norm = np.sum(teacher_jacobian.astype(np.float64) ** 2)
    return {
        "relative_squared_frobenius_error": float(squared_error / (teacher_squared_norm + EPSILON)),
        "jacobian_mse": float(squared_error / difference.size),
        "teacher_squared_frobenius_norm": float(teacher_squared_norm),
    }


def main():
    print("JAX devices:", jax.devices(), flush=True)
    if jax.default_backend() != "gpu":
        raise RuntimeError("Run this script on a GPU node with GPU-enabled JAX.")

    # Each model receives the same penultimate simulation frame for each trajectory.
    u_all = loadmat(DATA_PATH)["u"]
    if u_all.shape[0] < TRAIN_SIZE + TEST_SIZE:
        raise ValueError("Dataset does not contain all 200 test trajectories.")
    input_frames = u_all[TRAIN_SIZE:TRAIN_SIZE + TEST_SIZE, :, :, -2].astype(np.float32)
    del u_all
    shape = input_frames[0].shape
    num_pixels = int(np.prod(shape))
    print(f"Averaging over {TEST_SIZE} test trajectories", flush=True)
    print("Jacobian: one-step prediction with respect to the penultimate simulation frame", flush=True)

    # Keep teacher Jacobians in CPU RAM, avoiding recomputation for every student.
    # At 64 x 64 with 200 trajectories this uses 12.5 GiB; no files are written.
    print("\nComputing teacher Jacobians", flush=True)
    start = time.perf_counter()
    teacher, make_position_features, _ = load_teacher_components(MODELS_DIR / "teacher")
    position_features = make_position_features(*shape)
    next_frame = make_next_frame_function(teacher, "teacher", position_features, shape)
    compute_jacobian = make_jacobian_function(next_frame, shape, COLUMN_BATCH_SIZE)
    teacher_jacobians = np.empty((TEST_SIZE, num_pixels, num_pixels), dtype=np.float32)
    for index, input_frame in enumerate(input_frames):
        teacher_jacobians[index] = compute_jacobian(input_frame)
    print(f"Teacher completed in {time.perf_counter() - start:.1f} seconds", flush=True)
    del teacher, next_frame, compute_jacobian
    jax.clear_caches()
    gc.collect()

    # Average per-trajectory losses, not Jacobian matrices or a ratio of pooled sums.
    for group in STUDENT_GROUPS:
        for layers in STUDENT_LAYERS:
            name = f"student_hidden64_modes16_layers{layers}"
            print(f"\n{group}/{name}", flush=True)
            start = time.perf_counter()
            student, _ = load_student_from_save(MODELS_DIR / group / name)
            next_frame = make_next_frame_function(student, "student", position_features, shape)
            compute_jacobian = make_jacobian_function(next_frame, shape, COLUMN_BATCH_SIZE)
            relative_errors = []
            mse_losses = []
            for index, input_frame in enumerate(input_frames):
                student_jacobian = compute_jacobian(input_frame)
                losses = jacobian_losses(student_jacobian, teacher_jacobians[index])
                relative_errors.append(losses["relative_squared_frobenius_error"])
                mse_losses.append(losses["jacobian_mse"])
                del student_jacobian
            print(f"  Mean relative squared Frobenius error: {np.mean(relative_errors):.8g}", flush=True)
            print(f"  Mean Jacobian MSE: {np.mean(mse_losses):.8g}", flush=True)
            print(f"  Time: {time.perf_counter() - start:.1f} seconds", flush=True)
            del student, next_frame, compute_jacobian
            jax.clear_caches()
            gc.collect()

    print("\nFinished comparing all 15 students with the teacher.", flush=True)


if __name__ == "__main__":
    main()

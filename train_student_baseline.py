from pathlib import Path
import json
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from helpers.model_loader import build_student, load_teacher_components
from helpers.simple_gaussian_rf_2d import sample_gaussian_rf_2d
from helpers.generate_trajectory import generate_teacher_trajectory, make_next_step_pairs
from helpers.training import init_optimizer_state, make_learning_rate_schedule, make_optimizer, make_pair_train_step

import argparse


ROOT = Path(__file__).resolve().parent
TEACHER_DIR = ROOT / "models" / "teacher"

# Training constants
LR = 0.0025
WEIGHT_DECAY = 1e-4
TOTAL_STEPS = 100000
GRAD_CLIP = 0.1

# Trajectory setup
GRID_SIZE = 64
TRAJECTORY_LENGTH = 20

# Student architecture
STUDENT_HIDDEN_CHANNELS = 64
STUDENT_N_MODES = 16
STUDENT_N_LAYERS = 24

# Procedural initial-condition setup
GRF_ALPHA = 2.5
GRF_TAU = 7.0

# Logging / output
LOG_EVERY = 100
SAVE_MODEL_NAME = "model.eqx"
SAVE_CONFIG_NAME = "model_config.json"

WARMUP_STEPS = 500

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=TOTAL_STEPS)
    parser.add_argument(
        "--student-hidden-channels",
        type=int,
        default=STUDENT_HIDDEN_CHANNELS,
    )
    parser.add_argument(
        "--student-n-modes",
        type=int,
        default=STUDENT_N_MODES,
    )
    parser.add_argument(
        "--student-n-layers",
        type=int,
        default=STUDENT_N_LAYERS,
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(ROOT / "models" / "students_baseline")
    )
    return parser.parse_args()


def main():
    # Parse command-line arguments
    args = parse_args()

    total_steps = args.total_steps
    student_hidden_channels = args.student_hidden_channels
    student_n_modes = args.student_n_modes
    student_n_layers = args.student_n_layers
    student_save_dir = Path(args.save_dir)

    # Generate the save folder name from num of hidden channels, modes, and layers
    SAVE_DIR = student_save_dir / f"student_hidden{student_hidden_channels}_modes{student_n_modes}_layers{student_n_layers}"

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    teacher, make_position_features, teacher_export_config = load_teacher_components(TEACHER_DIR)
    pos_teacher = make_position_features(GRID_SIZE, GRID_SIZE)
    pos_student = pos_teacher

    student = build_student(
        jax.random.key(0),
        hidden_channels=student_hidden_channels,
        n_modes=student_n_modes,
        n_layers=student_n_layers,
    )

    lr_schedule = make_learning_rate_schedule(LR, WARMUP_STEPS, total_steps)
    optimizer = make_optimizer(lr_schedule, WEIGHT_DECAY, GRAD_CLIP)


    opt_state = init_optimizer_state(student, optimizer)
    train_step = make_pair_train_step(optimizer, pos_student)

    #loss jax array
    loss_history = jnp.empty((total_steps,), dtype=jnp.float32)

    @eqx.filter_jit
    def full_step(student, opt_state, teacher, key, pos_teacher):
        w0 = sample_gaussian_rf_2d(
            key,
            GRID_SIZE,
            alpha=GRF_ALPHA,
            tau=GRF_TAU,
        )
        teacher_traj = generate_teacher_trajectory(
            teacher,
            w0,
            TRAJECTORY_LENGTH + 1,
            pos_teacher,
        )
        x_pairs, y_pairs = make_next_step_pairs(teacher_traj)
        return train_step(student, opt_state, x_pairs, y_pairs)

    print(f"Starting training with {total_steps} steps, hidden_channels={student_hidden_channels}, n_modes={student_n_modes}, n_layers={student_n_layers}")

    master_key = jax.random.key(0)

    t0 = time.perf_counter()

    for step in range(total_steps):
        master_key, step_key = jax.random.split(master_key)
        student, opt_state, loss = full_step(
            student,
            opt_state,
            teacher,
            step_key,
            pos_teacher,
        )
        loss_history = loss_history.at[step].set(loss)

    total_elapsed = time.perf_counter() - t0

    #transfer loss to cpu
    loss_history_cpu = jax.device_get(loss_history)

    print(f"Training completed in {total_elapsed:.2f} seconds. With {total_steps} steps done. Last loss: {loss_history_cpu[-1]:.6f}")

    #save the model
    eqx.tree_serialise_leaves(SAVE_DIR / SAVE_MODEL_NAME, student)

    save_config = {
        "student": {
            "hidden_channels": student_hidden_channels,
            "n_modes": student_n_modes,
            "n_layers": student_n_layers,
        },
        "save_model_name": SAVE_MODEL_NAME,
        "time_elapsed": total_elapsed,
        "last_loss": float(loss_history_cpu[-1]),
        "loss_history": loss_history_cpu.tolist(),
        "num_steps": step + 1,
    }

    with open(SAVE_DIR / SAVE_CONFIG_NAME, "w", encoding="utf-8") as f:
        json.dump(save_config, f, indent=2)


if __name__ == "__main__":
    main()

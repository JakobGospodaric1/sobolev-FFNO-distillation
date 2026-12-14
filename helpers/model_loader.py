from pathlib import Path
import importlib.util
import json

import equinox as eqx
import jax
import jax.numpy as jnp
from helpers.position_features import make_position_features


ROOT = Path(__file__).resolve().parent
EXPORT_DIR = ROOT / "ns_zongyi_4_markov_24_layers_jax_final"

#This are the normalization values directly from teacher model
TEACHER_MEAN = (-2.5847808e-7, 0.5, 0.5)
TEACHER_STD = (1.0881419, 0.29322538, 0.29322538)

class NormalizedStudent(eqx.Module):
    core: eqx.Module
    mean: tuple = eqx.field(static=True)
    std: tuple = eqx.field(static=True)

    def __call__(self, x):
        mean = jnp.asarray(self.mean, dtype=x.dtype)
        std = jnp.asarray(self.std, dtype=x.dtype)

        x_normalized = (x - mean) / std
        y_normalized = self.core(x_normalized)
        return y_normalized * std[0] + mean[0]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_teacher_components(export_dir=EXPORT_DIR):
    teacher_module = load_module(
        "jax_teacher_model_local_script",
        Path(export_dir) / "jax_teacher_model.py",
    )
    teacher, export_config = teacher_module.load_teacher(export_dir)
    return teacher, make_position_features, export_config

def build_student(
    key=None,
    *,
    in_channels=3,
    hidden_channels=64,
    out_channels=1,
    n_modes=16,
    n_layers=24,
):
    from foundax.architectures.ffno import FFNO2d

    if key is None:
        key = jax.random.key(0)

    core = FFNO2d(
    in_channels=in_channels,
    hidden_channels=hidden_channels,
    out_channels=out_channels,
    n_modes=n_modes,
    n_layers=n_layers,
    key=key,
)

    return NormalizedStudent(
        core=core,
        mean=TEACHER_MEAN,
        std=TEACHER_STD,
    )


def load_student_from_save(save_dir):
    save_dir = Path(save_dir)
    config_files = sorted(save_dir.glob('*_config.json'))
    if not config_files:
        raise FileNotFoundError(f'No *_config.json found in {save_dir}')
    if len(config_files) > 1:
        raise RuntimeError(f'Multiple config files found in {save_dir}: {config_files}')

    with open(config_files[0], 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    student_cfg = cfg['student']
    template = build_student(
        jax.random.key(0),
        hidden_channels=student_cfg['hidden_channels'],
        n_modes=student_cfg['n_modes'],
        n_layers=student_cfg['n_layers'],
    )
    student = eqx.tree_deserialise_leaves(
        save_dir / cfg['save_model_name'],
        template,
    )
    return student, cfg

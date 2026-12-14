from pathlib import Path
import importlib.util
import json
import sys
import types

import equinox as eqx
import jax
import jax.numpy as jnp
import torch
import yaml


ROOT = Path(__file__).resolve().parent
REPO_DIR = ROOT / "fourierflow_v020"
PKG_DIR = REPO_DIR / "fourierflow"

MODEL_DIR = ROOT / "experiments" / "ns_zongyi_4" / "markov" / "24_layers"

CHECKPOINT_PATH = (
    MODEL_DIR
    / "checkpoints"
    / "trial-0-20210824-090408-965745"
    / "epoch=100-step=100999-valid_loss=0.02243.ckpt"
)

CONFIG_PATH = (
    MODEL_DIR
    / "wandb"
    / "run-20210824_090409-trial-0-20210824-090408-965745"
    / "files"
    / "config.yaml"
)

EXPORT_DIR = ROOT / "models" / "teacher"

class JAXWNLinear(eqx.Module):
    weight_g: jax.Array
    weight_v: jax.Array
    bias: jax.Array

    def __call__(self, x):
        norm = jnp.linalg.norm(self.weight_v, axis=1, keepdims=True) + 1e-12
        weight = self.weight_v * (self.weight_g / norm)
        return jnp.einsum("...i,oi->...o", x, weight) + self.bias


class JAXFeedForward(eqx.Module):
    layers: tuple

    def __call__(self, x):
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < last:
                x = jax.nn.relu(x)
        return x


class JAXSpectralConv2d(eqx.Module):
    fw_y: jax.Array
    fw_x: jax.Array
    backcast_ff: JAXFeedForward
    n_modes: int = eqx.field(static=True)
    mode: str = eqx.field(static=True)

    def forward_fourier(self, x):
        x = jnp.transpose(x, (0, 3, 1, 2))
        batch, channels, height, width = x.shape

        x_ft_y = jnp.fft.rfft(x, axis=-1, norm="ortho")
        out_ft_y = jnp.zeros(
            (batch, channels, height, width // 2 + 1),
            dtype=x_ft_y.dtype,
        )
        out_ft_y = out_ft_y.at[:, :, :, : self.n_modes].set(
            jnp.einsum(
                "bixy,ioy->boxy",
                x_ft_y[:, :, :, : self.n_modes],
                self.fw_y,
            )
        )
        xy = jnp.fft.irfft(out_ft_y, n=width, axis=-1, norm="ortho")

        x_ft_x = jnp.fft.rfft(x, axis=-2, norm="ortho")
        out_ft_x = jnp.zeros(
            (batch, channels, height // 2 + 1, width),
            dtype=x_ft_x.dtype,
        )
        out_ft_x = out_ft_x.at[:, :, : self.n_modes, :].set(
            jnp.einsum(
                "bixy,iox->boxy",
                x_ft_x[:, :, : self.n_modes, :],
                self.fw_x,
            )
        )
        xx = jnp.fft.irfft(out_ft_x, n=height, axis=-2, norm="ortho")

        return jnp.transpose(xx + xy, (0, 2, 3, 1))

    def __call__(self, x):
        if self.mode != "no-fourier":
            x = self.forward_fourier(x)
        backcast = self.backcast_ff(x)
        return backcast, None


class JAXSimpleBlock(eqx.Module):
    in_proj: JAXWNLinear
    spectral_layers: tuple
    out1: JAXWNLinear
    out2: JAXWNLinear
    next_input: str = eqx.field(static=True)
    avg_outs: bool = eqx.field(static=True)

    def __call__(self, x):
        x = self.in_proj(x)
        backcast = None
        for layer in self.spectral_layers:
            backcast, _ = layer(x)
            if self.next_input == "subtract":
                x = x - backcast
            elif self.next_input == "add":
                x = x + backcast
            else:
                raise ValueError(f"Unsupported next_input={self.next_input}")

        forecast = self.out2(self.out1(backcast))
        if self.avg_outs:
            forecast = forecast / len(self.spectral_layers)
        return forecast


class JAXNormalizer(eqx.Module):
    count: jax.Array
    one: jax.Array
    sum: jax.Array
    sum_squared: jax.Array
    std_epsilon: jax.Array

    def mean(self):
        safe = jnp.maximum(self.count, self.one)
        return self.sum / safe

    def std(self):
        safe = jnp.maximum(self.count, self.one)
        mean = self.mean()
        std = jnp.sqrt(self.sum_squared / safe - mean**2)
        return jnp.maximum(std, self.std_epsilon)

    def normalize(self, x):
        return (x - self.mean()) / self.std()

    def inverse(self, x, channel=0):
        return x * self.std()[channel] + self.mean()[channel]


class JAXTeacher(eqx.Module):
    conv: JAXSimpleBlock
    normalizer: JAXNormalizer

    def predict_next(self, current_frame, pos_feats):
        x = jnp.concatenate([current_frame, pos_feats], axis=-1)
        x = self.normalizer.normalize(x)
        out = self.conv(x)
        return self.normalizer.inverse(out, channel=0)


def load_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def install_legacy_import_stubs():
    # The old checkpoint and source files reference modules from the original
    # FourierFlow training environment, which are unnecessary for conversion.
    fourierflow_pkg = types.ModuleType("fourierflow")
    callbacks_pkg = types.ModuleType("fourierflow.callbacks")
    checkpoint_pkg = types.ModuleType("fourierflow.callbacks.model_checkpoint")

    class CustomModelCheckpoint:
        pass

    checkpoint_pkg.CustomModelCheckpoint = CustomModelCheckpoint
    sys.modules["fourierflow"] = fourierflow_pkg
    sys.modules["fourierflow.callbacks"] = callbacks_pkg
    sys.modules["fourierflow.callbacks.model_checkpoint"] = checkpoint_pkg
    sys.modules["fourierflow.modules"] = types.ModuleType("fourierflow.modules")
    sys.modules["fourierflow.experiments"] = types.ModuleType(
        "fourierflow.experiments"
    )
    sys.modules["fourierflow.registries"] = types.ModuleType(
        "fourierflow.registries"
    )
    sys.modules["fourierflow.viz"] = types.ModuleType("fourierflow.viz")

    class SimpleRegistry:
        registry = {}

        @classmethod
        def register(cls, name):
            def decorator(subclass):
                cls.registry[name] = subclass
                return subclass

            return decorator

    class ModuleRegistry(SimpleRegistry, torch.nn.Module):
        pass

    class ExperimentRegistry(SimpleRegistry, torch.nn.Module):
        def __init__(
            self,
            optimizer=None,
            scheduler=None,
            scheduler_config=None,
            *args,
            **kwargs,
        ):
            super().__init__()
            self.optimizer = optimizer
            self.scheduler = scheduler
            self.scheduler_config = scheduler_config
            self.current_epoch = 1
            self.global_step = 0
            self.logger = None

        def log(self, *args, **kwargs):
            return None

    registries = sys.modules["fourierflow.registries"]
    registries.Module = ModuleRegistry
    registries.Experiment = ExperimentRegistry

    hilbert = types.ModuleType("fourierflow.modules.hilbert")
    hilbert.linearize = lambda *args, **kwargs: (_ for _ in ()).throw(
        NotImplementedError()
    )
    sys.modules["fourierflow.modules.hilbert"] = hilbert
    sys.modules["fourierflow.viz"].log_navier_stokes_heatmap = (
        lambda *args, **kwargs: None
    )


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        run_config = yaml.safe_load(file)

    conv_config = dict(run_config["experiment"]["value"]["conv"])
    conv_config.pop("type", None)
    conv_defaults = {
        "linear_out": False,
        "share_weight": False,
        "avg_outs": False,
        "next_input": "subtract",
        "share_fork": False,
        "factor": 2,
        "norm_locs": [],
        "group_width": 16,
        "ff_weight_norm": False,
        "n_ff_layers": 2,
        "gain": 1,
        "layer_norm": False,
        "use_fork": False,
        "mode": "full",
        "dropout": 0.0,
        "in_dropout": 0.0,
    }
    full_conv_config = {**conv_defaults, **conv_config}

    install_legacy_import_stubs()
    load_module(
        "fourierflow.modules.linear",
        PKG_DIR / "modules" / "linear.py",
    )
    load_module(
        "fourierflow.modules.loss",
        PKG_DIR / "modules" / "loss.py",
    )
    position_module = load_module(
        "fourierflow.modules.position",
        PKG_DIR / "modules" / "position.py",
    )
    normalizer_module = load_module(
        "fourierflow.modules.normalizer",
        PKG_DIR / "modules" / "normalizer.py",
    )
    parallel_module = load_module(
        "fourierflow.modules.fourier_2d_factorized_parallel",
        PKG_DIR / "modules" / "fourier_2d_factorized_parallel.py",
    )

    modules = sys.modules["fourierflow.modules"]
    modules.Normalizer = normalizer_module.Normalizer
    modules.fourier_encode = position_module.fourier_encode

    experiment_module = load_module(
        "fourierflow.experiments.fourier_2d_single",
        PKG_DIR / "experiments" / "fourier_2d_single.py",
    )

    torch_conv = parallel_module.SimpleBlock2dFactorizedParallel(
        **full_conv_config
    )
    torch_experiment = experiment_module.Fourier2DSingleExperiment(
        conv=torch_conv,
        n_steps=run_config["experiment"]["value"]["n_steps"],
        max_accumulations=run_config["experiment"]["value"][
            "max_accumulations"
        ],
        noise_std=run_config["experiment"]["value"]["noise_std"],
        optimizer=None,
        scheduler=None,
        scheduler_config=None,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    torch_experiment.load_state_dict(checkpoint["state_dict"], strict=False)
    state_dict = checkpoint["state_dict"]

    def to_jax(value):
        if torch.is_tensor(value):
            return jnp.asarray(value.detach().cpu().numpy())
        return jnp.asarray(value)

    def make_jax_linear(prefix):
        return JAXWNLinear(
            weight_g=to_jax(state_dict[f"{prefix}.weight_g"]),
            weight_v=to_jax(state_dict[f"{prefix}.weight_v"]),
            bias=to_jax(state_dict[f"{prefix}.bias"]),
        )

    def make_jax_feedforward(prefix):
        layers = []
        index = 0
        while f"{prefix}.layers.{index}.0.weight_g" in state_dict:
            layers.append(make_jax_linear(f"{prefix}.layers.{index}.0"))
            index += 1
        return JAXFeedForward(tuple(layers))

    def make_jax_spectral(layer_index):
        fw_y = to_jax(
            torch.view_as_complex(
                state_dict[
                    f"conv.spectral_layers.{layer_index}.fourier_weight.0"
                ].contiguous()
            )
        )
        fw_x = to_jax(
            torch.view_as_complex(
                state_dict[
                    f"conv.spectral_layers.{layer_index}.fourier_weight.1"
                ].contiguous()
            )
        )
        return JAXSpectralConv2d(
            fw_y=fw_y,
            fw_x=fw_x,
            backcast_ff=make_jax_feedforward(
                f"conv.spectral_layers.{layer_index}.backcast_ff"
            ),
            n_modes=full_conv_config["modes"],
            mode=full_conv_config["mode"],
        )

    jax_teacher = JAXTeacher(
        conv=JAXSimpleBlock(
            in_proj=make_jax_linear("conv.in_proj"),
            spectral_layers=tuple(
                make_jax_spectral(index)
                for index in range(full_conv_config["n_layers"])
            ),
            out1=make_jax_linear("conv.out.0"),
            out2=make_jax_linear("conv.out.1"),
            next_input=full_conv_config["next_input"],
            avg_outs=full_conv_config["avg_outs"],
        ),
        normalizer=JAXNormalizer(
            count=to_jax(state_dict["normalizer.count"]),
            one=to_jax(state_dict["normalizer.one"]),
            sum=to_jax(state_dict["normalizer.sum"]),
            sum_squared=to_jax(state_dict["normalizer.sum_squared"]),
            std_epsilon=to_jax(state_dict["normalizer.std_epsilon"]),
        ),
    )

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    export_config = {
        "conv_config": full_conv_config,
        "normalizer_size": int(full_conv_config["input_dim"]),
        "checkpoint_name": CHECKPOINT_PATH.name,
    }

    with open(EXPORT_DIR / "config_jax.json", "w", encoding="utf-8") as file:
        json.dump(export_config, file, indent=2)

    eqx.tree_serialise_leaves(EXPORT_DIR / "teacher.eqx", jax_teacher)

    print("saved config =", EXPORT_DIR / "config_jax.json")
    print("saved model  =", EXPORT_DIR / "teacher.eqx")


if __name__ == "__main__":
    main()

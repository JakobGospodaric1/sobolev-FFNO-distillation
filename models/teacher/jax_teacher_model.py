from pathlib import Path
import json

import equinox as eqx
import jax
import jax.numpy as jnp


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
        out_ft_y = jnp.zeros((batch, channels, height, width // 2 + 1), dtype=x_ft_y.dtype)
        out_ft_y = out_ft_y.at[:, :, :, : self.n_modes].set(
            jnp.einsum("bixy,ioy->boxy", x_ft_y[:, :, :, : self.n_modes], self.fw_y)
        )
        xy = jnp.fft.irfft(out_ft_y, n=width, axis=-1, norm="ortho")

        x_ft_x = jnp.fft.rfft(x, axis=-2, norm="ortho")
        out_ft_x = jnp.zeros((batch, channels, height // 2 + 1, width), dtype=x_ft_x.dtype)
        out_ft_x = out_ft_x.at[:, :, : self.n_modes, :].set(
            jnp.einsum("bixy,iox->boxy", x_ft_x[:, :, : self.n_modes, :], self.fw_x)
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
        pos_feats = jnp.broadcast_to(pos_feats, current_frame.shape[:-1] + (2,))
        x = jnp.concatenate([current_frame, pos_feats], axis=-1)
        x = self.normalizer.normalize(x)
        out = self.conv(x)
        return self.normalizer.inverse(out, channel=0)


def dummy_linear(in_features, out_features):
    return JAXWNLinear(
        weight_g=jnp.zeros((out_features, 1), dtype=jnp.float32),
        weight_v=jnp.zeros((out_features, in_features), dtype=jnp.float32),
        bias=jnp.zeros((out_features,), dtype=jnp.float32),
    )


def make_feedforward(dim, factor, n_layers):
    layers = []
    for i in range(n_layers):
        in_dim = dim if i == 0 else dim * factor
        out_dim = dim if i == n_layers - 1 else dim * factor
        layers.append(dummy_linear(in_dim, out_dim))
    return JAXFeedForward(tuple(layers))


def make_spectral_layer(width, factor, n_ff_layers, n_modes, mode):
    return JAXSpectralConv2d(
        fw_y=jnp.zeros((width, width, n_modes), dtype=jnp.complex64),
        fw_x=jnp.zeros((width, width, n_modes), dtype=jnp.complex64),
        backcast_ff=make_feedforward(width, factor, n_ff_layers),
        n_modes=n_modes,
        mode=mode,
    )


def make_teacher_template(conv_config):
    width = conv_config["width"]
    input_dim = conv_config["input_dim"]
    factor = conv_config["factor"]
    n_ff_layers = conv_config["n_ff_layers"]
    n_modes = conv_config["modes"]
    n_layers = conv_config["n_layers"]
    mode = conv_config["mode"]

    return JAXTeacher(
        conv=JAXSimpleBlock(
            in_proj=dummy_linear(input_dim, width),
            spectral_layers=tuple(
                make_spectral_layer(width, factor, n_ff_layers, n_modes, mode)
                for _ in range(n_layers)
            ),
            out1=dummy_linear(width, 128),
            out2=dummy_linear(128, 1),
            next_input=conv_config["next_input"],
            avg_outs=conv_config["avg_outs"],
        ),
        normalizer=JAXNormalizer(
            count=jnp.asarray(0.0, dtype=jnp.float32),
            one=jnp.asarray(1.0, dtype=jnp.float32),
            sum=jnp.zeros((input_dim,), dtype=jnp.float32),
            sum_squared=jnp.zeros((input_dim,), dtype=jnp.float32),
            std_epsilon=jnp.full((input_dim,), 1e-8, dtype=jnp.float32),
        ),
    )


def load_teacher(export_dir):
    export_dir = Path(export_dir)
    with open(export_dir / "config_jax.json", "r", encoding="utf-8") as f:
        export_config = json.load(f)
    template = make_teacher_template(export_config["conv_config"])
    teacher = eqx.tree_deserialise_leaves(export_dir / "teacher.eqx", template)
    return teacher, export_config



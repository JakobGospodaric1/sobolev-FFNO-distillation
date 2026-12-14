import jax
import jax.numpy as jnp


def sample_gaussian_rf_2d(key, size, alpha=2.5, tau=7.0):
    n_dims = 2
    sigma = tau ** (0.5 * (2 * alpha - n_dims))
    k_max = size // 2

    ks = jnp.concatenate([
        jnp.arange(0, k_max, dtype=jnp.float32),
        jnp.arange(-k_max, 0, dtype=jnp.float32),
    ])
    k_y = jnp.broadcast_to(ks[None, :], (size, size))
    k_x = k_y.T

    sqrt_eig = (size ** 2) * jnp.sqrt(2.0) * sigma * (
        (4 * (jnp.pi ** 2) * (k_x ** 2 + k_y ** 2) + tau ** 2) ** (-alpha / 2.0)
    )
    sqrt_eig = sqrt_eig.at[0, 0].set(0.0)

    key_r, key_i = jax.random.split(key)
    coeff_real = jax.random.normal(key_r, (size, size), dtype=jnp.float32) * sqrt_eig
    coeff_imag = jax.random.normal(key_i, (size, size), dtype=jnp.float32) * sqrt_eig
    coeff = coeff_real + 1j * coeff_imag

    return jnp.fft.ifftn(coeff, axes=(-2, -1), norm="backward").real.astype(jnp.float32)

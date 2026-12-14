import jax.numpy as jnp


def make_position_features(height, width):
    ticks_y = jnp.linspace(0.0, 1.0, height, dtype=jnp.float32)
    ticks_x = jnp.linspace(0.0, 1.0, width, dtype=jnp.float32)
    grid_x = jnp.broadcast_to(ticks_y[:, None], (height, width))
    grid_y = jnp.broadcast_to(ticks_x[None, :], (height, width))
    return jnp.stack([grid_x, grid_y], axis=-1)

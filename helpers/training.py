import equinox as eqx
import jax
import jax.numpy as jnp
import optax

###############################
#This is the mean squared error loss, normalized by the target norm
def norm_mse_loss(preds, targets):
    num_examples = preds.shape[0]

    diff_norms = jnp.linalg.norm(
        (preds - targets).reshape(num_examples, -1),
        axis=1,
    )
    target_norms = jnp.linalg.norm(
        targets.reshape(num_examples, -1),
        axis=1,
    )

    return jnp.mean(diff_norms / target_norms)
################################

#Normal non-sobolev training stuff

def predict_one_pair(model, x_hw1, pos_feats_hw2):
    inp = jnp.concatenate([x_hw1, pos_feats_hw2], axis=-1)
    return model(inp)


def predict_batch(model, x_batch, pos_feats_hw2):
    return jax.vmap(lambda x: predict_one_pair(model, x, pos_feats_hw2))(x_batch)

def make_optimizer(learning_rate, weight_decay, grad_clip):
    return optax.chain(
        optax.clip_by_global_norm(grad_clip),
        optax.adamw(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        ),
    )

def init_optimizer_state(model, optimizer):
    return optimizer.init(eqx.filter(model, eqx.is_array))


def make_pair_train_step(optimizer, pos_feats_hw2):
    @eqx.filter_value_and_grad
    def loss_only(model, x_batch, y_batch):
        preds = predict_batch(model, x_batch, pos_feats_hw2)
        return norm_mse_loss(preds, y_batch)

    def train_step(model, opt_state, x_batch, y_batch):
        loss, grads = loss_only(model, x_batch, y_batch)
        updates, opt_state = optimizer.update(
            grads,
            opt_state,
            eqx.filter(model, eqx.is_array),
        )
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    return train_step

#This sets up the learning rate: first linear warmup, then cosine decay to zero. This is as in FFNO paper
def make_learning_rate_schedule(
    peak_learning_rate,
    warmup_steps,
    total_steps,
):
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=peak_learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=0.0,
    )

##################################
#Sobolev stuff
def sobolev_pair_loss(
    model,
    x_batch,
    y_batch,
    v_batch,
    teacher_jvps,
    pos_student_hw2,
    sobolev_weight,
):
    def student_value_and_jvp(x, v):
        prediction, tangent = jax.jvp(
            lambda z: predict_one_pair(model, z, pos_student_hw2),
            (x,),
            (v,),
        )
        return prediction, tangent

    predictions, student_jvps = jax.vmap(student_value_and_jvp)(
        x_batch,
        v_batch,
    )

    value_loss = norm_mse_loss(predictions, y_batch)

    jvp_loss = jnp.mean((student_jvps - teacher_jvps) ** 2)

    # Return the separate terms as auxiliary values for logging.
    total_loss = value_loss + sobolev_weight * jvp_loss
    return total_loss, (value_loss, jvp_loss)

def make_pair_train_step_sobolev(optimizer, pos_feats_hw2, sobolev_weight):
    @eqx.filter_value_and_grad(has_aux=True)
    def loss_only(model, x_batch, y_batch, v_batch, teacher_jvps):
        return sobolev_pair_loss(
            model,
            x_batch,
            y_batch,
            v_batch,
            teacher_jvps,
            pos_feats_hw2,
            sobolev_weight,
        )

    def train_step(model, opt_state, x_batch, y_batch, v_batch, teacher_jvps):
        (total_loss, (value_loss, jvp_loss)), grads = loss_only(
            model, x_batch, y_batch, v_batch, teacher_jvps
        )

        updates, opt_state = optimizer.update(
            grads,
            opt_state,
            eqx.filter(model, eqx.is_array),
        )

        model = eqx.apply_updates(model, updates)

        return model, opt_state, value_loss, jvp_loss

    return train_step

##################################
#Adaptive Sobolev stuff
def make_pair_train_step_sobolev_adaptive(optimizer, pos_feats_hw2):
    @eqx.filter_value_and_grad(has_aux=True)
    def loss_only(model, x_batch, y_batch, v_batch, teacher_jvps, sobolev_weight):
        return sobolev_pair_loss(
            model, x_batch, y_batch, v_batch, teacher_jvps,
            pos_feats_hw2, sobolev_weight,
        )

    # Receive the current lambda on each call, rather than fixing it at setup.
    def train_step(
        model, opt_state, x_batch, y_batch, v_batch,
        teacher_jvps, sobolev_weight,
    ):
        (_, (value_loss, jvp_loss)), grads = loss_only(
            model, x_batch, y_batch, v_batch, teacher_jvps, sobolev_weight,
        )
        updates, opt_state = optimizer.update(
            grads, opt_state, eqx.filter(model, eqx.is_array),
        )
        model = eqx.apply_updates(model, updates)
        return model, opt_state, value_loss, jvp_loss

    return train_step
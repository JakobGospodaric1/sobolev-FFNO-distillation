import jax
import jax.numpy as jnp


def generate_teacher_trajectory(teacher, w0, trajectory_length, pos_teacher):
    current_teacher = w0[None, :, :, None]
    teacher_frames = [current_teacher[0]]

    for _ in range(trajectory_length - 1):
        next_frame = teacher.predict_next(current_teacher, pos_teacher)
        teacher_frames.append(next_frame[0])
        current_teacher = next_frame

    return jnp.stack(teacher_frames, axis=0).astype(jnp.float32)


def generate_student_trajectory(student, w0, trajectory_length, pos_student):
    current_student = w0[:, :, None]
    student_frames = [current_student]

    for _ in range(trajectory_length - 1):
        inp = jnp.concatenate([current_student, pos_student], axis=-1)
        next_frame = student(inp)
        student_frames.append(next_frame)
        current_student = next_frame

    return jnp.stack(student_frames, axis=0).astype(jnp.float32)


def make_next_step_pairs(trajectory):
    x_pairs = trajectory[:-1]
    y_pairs = trajectory[1:]
    return x_pairs, y_pairs

##################################
#Sobolev stuff

#This function predicts the next step, it is needed as a separate function because jax.jvp requires a function that takes a single argument
def teacher_predict_one_pair(teacher, x_hw1, pos_teacher):
    return teacher.predict_next(x_hw1[None, ...], pos_teacher)[0]

#This function generates the rollout trajectory and the jvps for the trajectory
def generate_teacher_trajectory_sobolev(teacher, w0, trajectory_length, pos_teacher, v_batch):
    current_teacher = w0[None, :, :, None]
    teacher_frames = [current_teacher[0]]
    teacher_jvps = []

    for step in range(trajectory_length - 1):
        x_hw1 = current_teacher[0]
        v_hw1 = v_batch[step]

        next_frame, tangent = jax.jvp(
            lambda z: teacher_predict_one_pair(teacher, z, pos_teacher),
            (x_hw1,),
            (v_hw1,),
        )

        teacher_frames.append(next_frame)
        teacher_jvps.append(tangent)
        current_teacher = next_frame[None, ...]

    return (
        jnp.stack(teacher_frames, axis=0).astype(jnp.float32),
        jnp.stack(teacher_jvps, axis=0).astype(jnp.float32),
    )
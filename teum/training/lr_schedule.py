"""Learning rate schedule utilities."""

import tensorflow as tf


def build_lr_schedule(initial_learning_rate, decay_steps, decay_rate):
    """Build an inverse time decay learning rate schedule.

    Args:
        initial_learning_rate: Initial learning rate value.
        decay_steps: Number of steps for each decay period.
        decay_rate: Rate of decay.

    Returns:
        tf.keras.optimizers.schedules.InverseTimeDecay schedule.
    """
    return tf.keras.optimizers.schedules.InverseTimeDecay(
        initial_learning_rate=initial_learning_rate,
        decay_steps=decay_steps,
        decay_rate=decay_rate,
    )

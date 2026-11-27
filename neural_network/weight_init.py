import numpy as np


def xavier_uniform(fan_in, fan_out):
    """
    Initialize weights using Xavier (Glorot) uniform initialization.

    Samples weights from a uniform distribution between -limit and +limit.

    Args:
        fan_in (int): Number of input units to the layer.
        fan_out (int): Number of output units to the layer.

    Returns:
        np.ndarray: Initialized weight matrix of shape (fan_in, fan_out).
    """
    limit = np.sqrt(6 / (fan_in + fan_out))

    weights = np.random.uniform(
        low=-limit,
        high=limit,
        size=(fan_in, fan_out)
    )
    return weights


def xavier_normal(fan_in, fan_out):
    """
    Initialize weights using Xavier (Glorot) normal initialization.

    Samples weights from a normal distribution with zero mean and
    standard deviation sqrt(2 / (fan_in + fan_out)).

    Args:
        fan_in (int): Number of input units to the layer.
        fan_out (int): Number of output units to the layer.

    Returns:
        np.ndarray: Initialized weight matrix of shape (fan_in, fan_out).
    """
    std = np.sqrt(2 / (fan_in + fan_out))

    weights = np.random.normal(
        loc=0.0,
        scale=std,
        size=(fan_in, fan_out)
    )
    return weights


def he_normal(fan_in, fan_out):
    """
    Initialize weights using He normal initialization.

    Samples weights from a normal distribution with zero mean and
    standard deviation sqrt(2 / fan_in).

    Args:
        fan_in (int): Number of input units to the layer.
        fan_out (int): Number of output units to the layer.

    Returns:
        np.ndarray: Initialized weight matrix of shape (fan_in, fan_out).
    """
    std = np.sqrt(2 / fan_in)

    weights = np.random.normal(
        loc=0.0,
        scale=std,
        size=(fan_in, fan_out)
    )
    return weights


def he_uniform(fan_in, fan_out):
    """
    Initialize weights using He uniform initialization.

    Samples weights from a uniform distribution between -limit and +limit,
    where limit is sqrt(6 / fan_in).

    Args:
        fan_in (int): Number of input units to the layer.
        fan_out (int): Number of output units to the layer.

    Returns:
        np.ndarray: Initialized weight matrix of shape (fan_in, fan_out).
    """
    limit = np.sqrt(6 / fan_in)

    weights = np.random.uniform(
        low=-limit,
        high=limit,
        size=(fan_in, fan_out)
    )
    return weights
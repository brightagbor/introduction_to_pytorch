import math
import torch

def xavier_uniform(fan_in: int, fan_out: int) -> torch.Tensor:
    """
    Initialize weights using Xavier (Glorot) uniform initialization.
    
    Samples weights from a uniform distribution between -limit and +limit.
    
    Args:
        fan_in (int): Number of input units to the layer.
        fan_out (int): Number of output units to the layer.
        
    Returns:
        torch.Tensor: Initialized weight matrix of shape (fan_in, fan_out).
    """
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    
    # torch.empty allocates memory, .uniform_ fills it in-place
    weights = torch.empty(fan_in, fan_out).uniform_(-limit, limit)
    return weights


def xavier_normal(fan_in: int, fan_out: int) -> torch.Tensor:
    """
    Initialize weights using Xavier (Glorot) normal initialization.
    
    Samples weights from a normal distribution with zero mean and
    standard deviation sqrt(2 / (fan_in + fan_out)).
    
    Args:
        fan_in (int): Number of input units to the layer.
        fan_out (int): Number of output units to the layer.
        
    Returns:
        torch.Tensor: Initialized weight matrix of shape (fan_in, fan_out).
    """
    std = math.sqrt(2.0 / (fan_in + fan_out))
    
    # .normal_ fills the tensor in-place with a normal distribution
    weights = torch.empty(fan_in, fan_out).normal_(mean=0.0, std=std)
    return weights


def he_normal(fan_in: int, fan_out: int) -> torch.Tensor:
    """
    Initialize weights using He (Kaiming) normal initialization.
    
    Samples weights from a normal distribution with zero mean and
    standard deviation sqrt(2 / fan_in).
    
    Args:
        fan_in (int): Number of input units to the layer.
        fan_out (int): Number of output units to the layer.
        
    Returns:
        torch.Tensor: Initialized weight matrix of shape (fan_in, fan_out).
    """
    std = math.sqrt(2.0 / fan_in)
    
    weights = torch.empty(fan_in, fan_out).normal_(mean=0.0, std=std)
    return weights


def he_uniform(fan_in: int, fan_out: int) -> torch.Tensor:
    """
    Initialize weights using He (Kaiming) uniform initialization.
    
    Samples weights from a uniform distribution between -limit and +limit,
    where limit is sqrt(6 / fan_in).
    
    Args:
        fan_in (int): Number of input units to the layer.
        fan_out (int): Number of output units to the layer.
        
    Returns:
        torch.Tensor: Initialized weight matrix of shape (fan_in, fan_out).
    """
    limit = math.sqrt(6.0 / fan_in)
    
    weights = torch.empty(fan_in, fan_out).uniform_(-limit, limit)
    return weights
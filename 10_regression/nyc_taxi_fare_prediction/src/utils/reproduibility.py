import os
import random 
import numpy as np
import torch

def set_seed(seed=42):
    """
    Configure random number generators for reproducible experimentation
    
    Args:
        seed: Global random seed
    
    """

    os.environ["PYTHONHASHED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Request deterministic algorithms where supported
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark = False

    # Raise an eror if an operation has no deterministic implementation
    torch.use_deterministic_algorithms(True)



def get_device():
    """
    Select the available computation device.
    
    Returns:
        CUDA device when available, otherwise CPU.
    
    """

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")
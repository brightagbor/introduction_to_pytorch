import torch
import torch.nn.functional as F

# Standard Activations (Using native, fused PyTorch kernels)
def linear(x: torch.Tensor) -> torch.Tensor:
    """Identity function."""
    return x

def binary_step(x: torch.Tensor, threshold: float = 0.0) -> torch.Tensor:
    """Binary step (Note: Gradient is 0 almost everywhere)."""
    return torch.where(x > threshold, torch.ones_like(x), torch.zeros_like(x))

def sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable sigmoid."""
    return torch.sigmoid(x)

def tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x)

def relu(x: torch.Tensor) -> torch.Tensor:
    return F.relu(x)

def leaky_relu(x: torch.Tensor, alpha: float = 0.01) -> torch.Tensor:
    return F.leaky_relu(x, negative_slope=alpha)

def prelu(x: torch.Tensor, alpha: float = 0.25) -> torch.Tensor:
    """PReLU with a scalar alpha. (Use nn.PReLU if alpha needs to be learnable)."""
    return torch.where(x > 0, x, alpha * x)

def elu(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return F.elu(x, alpha=alpha)

def selu(x: torch.Tensor) -> torch.Tensor:
    """Scaled ELU (uses hardcoded optimal alpha and scale internally)."""
    return F.selu(x)

def softplus(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable softplus."""
    return F.softplus(x)

def softsign(x: torch.Tensor) -> torch.Tensor:
    return x / (1.0 + torch.abs(x))

def relu6(x: torch.Tensor) -> torch.Tensor:
    """ReLU6 (Clamped ReLU)."""
    return torch.clamp(x, 0.0, 6.0)

def celu(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return F.celu(x, alpha=alpha)

def hard_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return F.hardsigmoid(x)

def hard_swish(x: torch.Tensor) -> torch.Tensor:
    return F.hardswish(x)

def mish(x: torch.Tensor) -> torch.Tensor:
    return F.mish(x)


# GELU and Swish Variants
def gelu_exact(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU using the true Gaussian CDF."""
    return F.gelu(x, approximate='none')

def gelu_approx(x: torch.Tensor) -> torch.Tensor:
    """Approximate GELU using Tanh (faster, standard in Transformers)."""
    return F.gelu(x, approximate='tanh')

# Standard alias
gelu = gelu_approx

def swish(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Swish activation. If beta=1.0, it is exactly SiLU."""
    if beta == 1.0:
        return F.silu(x)
    return x * torch.sigmoid(beta * x)


# Gated Linear Units (GLU variants)
def glu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Standard GLU: a * sigmoid(b)"""
    return a * torch.sigmoid(b)

def swiglu(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """SwiGLU: SiLU(gate) * value"""
    return F.silu(gate) * value

def geglu(gate: torch.Tensor, value: torch.Tensor, approximate: str = 'tanh') -> torch.Tensor:
    """GeGLU: GELU(gate) * value"""
    return F.gelu(gate, approximate=approximate) * value

def reglu(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """ReGLU: ReLU(gate) * value"""
    return F.relu(gate) * value


# Custom / Mathematical Activations
def squared_relu(x: torch.Tensor) -> torch.Tensor:
    """Squared ReLU."""
    # .square() is a dedicated, slightly faster kernel than ** 2
    return F.relu(x).square()

def erf_approx(x: torch.Tensor) -> torch.Tensor:
    """
    Gaussian Error Function. 
    Note: PyTorch's native torch.erf is exact, highly optimized in C++/CUDA, 
    and faster/more accurate than manual rational approximations.
    """
    return torch.erf(x)


# Softmax and Jacobian
def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax."""
    return F.softmax(x, dim=dim)

def softmax_jacobian(x: torch.Tensor) -> torch.Tensor:
    """
    Computes the Jacobian matrix of the softmax function for a 1D input.
    J = diag(s) - outer(s, s)
    """
    s = F.softmax(x, dim=-1)
    return torch.diag(s) - torch.outer(s, s)
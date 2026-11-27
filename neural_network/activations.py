import numpy as np

def linear(x):

    """

    Implementation of the linear forward function

    x: input weighted sum

    x = f(x)

    """

    return np.asarray(x)

def linear_backward(x):

    """Implementation of the derivative of the linear forward function

    x: upstream gradients.

    """

    x = np.array(x, dtype=np.float64)

    return np.ones_like(x, dtype=np.float64)

def binary_step(x, threshold=0.0):

    """

    Implementation of the binary step function

    x: input weighted sum

    """

    x = np.asarray(x)

    return np.where(x > threshold, 1.0, 0.0)

def binary_step_backward(x, threshold=0.0):

    """

    Implementation of the binary step function derivative

    x: upstream gradients

    """

    x = np.asarray(x, dtype=np.float64)

    derivative = np.zeros_like(x)

    # NOTE: derivative is undefined at the threshold

    derivative = np.where(

        x == threshold, np.nan, derivative

    )

    return derivative

def sigmoid(x):

    """

    Implementation of the stable version of the sigmoid forward function

    x: input weighted sum   

    """

    x = np.asarray(x, dtype=np.float64)

    result = np.empty_like(x)

    # Create a mask for x >= 0 and x<0

    positive_mask = x >= 0

    negative_values = x < 0

    # For positive values

    result[positive_mask] = 1 / (1 + np.exp(-x[positive_mask]))

    # For negative values

    exp_x = np.exp(x[negative_values])

    result[negative_values] = exp_x / (1 + exp_x)

    return result

def sigmoid_backward(x):

    """Implementation of the derivative of the sigmoid forward function

    x: upstream gradients

    """

    s = sigmoid(x)

    return s * (1.0 - s)

def tanh(x):

    """

    Implementation of the stable version of the tanh forward function

    x: input weighted sum

    """

    x = np.asarray(x, dtype=np.float64)

    tanh = 2.0 * sigmoid(2.0 * x) - 1.0

    return tanh

def tanh_backward(x):

    """

    Implementation of the derivative of the tanh function

    x: upstream gradients

    """

    x = np.asarray(x, dtype=np.float64)

    tanh_square = tanh(x)**2

    return (1 - tanh_square)

def relu(x):

    """

    Implementation of the relu forward function

    x: input weighted sum

    """

    x = np.asarray(x, dtype=np.float64)

    return np.maximum(0.0, x)

def relu_backward(x):

    """

    Implementation of the derivative of relu activation function

    x: upstream gradients

    """

    x = np.asarray(x, dtype=np.float64)

    return np.where(x > 0.0, 1, 0.0)

def leaky_relu(x, alpha=0.01):
    """
    Compute the leaky relu activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.where(x < 0.0, alpha*x, x)

def leaky_relu_backward(x, alpha=0.01):
    """
    Compute the backward-pass derivative or input gradient for leaky_relu.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
    
    Notes:
        At non-differentiable boundary points, this implementation uses the stated piecewise convention.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.where(x < 0.0, alpha, 1.0)

def prelu(x, alpha=0.25):
    """
    Compute the prelu activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.where(

        x > 0, x, alpha * x

    )

# Its derivative

def prelu_backward(x, alpha=0.25):
    """
    Compute the backward-pass derivative or input gradient for prelu.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
    
    Notes:
        At non-differentiable boundary points, this implementation uses the stated piecewise convention.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.where(

        x > 0, 1.0, alpha

    )

def prelu_backward(x):
    """
    Compute the backward-pass derivative or input gradient for prelu_alpha.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.where(

        x < 0,

        x,

        0.0

    )

def elu(x, alpha=1.0):
    """
    Compute the elu activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asanyarray(x, dtype=np.float64)

    output = np.where(

        x > 0, x, alpha*np.expm1(x)

    )

    return output

def elu_backward(x, alpha=1.0):
    """
    Compute the backward-pass derivative or input gradient for elu.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
    
    Notes:
        At non-differentiable boundary points, this implementation uses the stated piecewise convention.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.where(

        x > 0, 1, alpha * np.exp(x)

    )

SELU_ALPHA = 1.6732632423543772

SELU_LAMBDA = 1.0507009873554805

def selu(x, alpha=SELU_ALPHA, scale=SELU_LAMBDA):
    """
    Compute the selu activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
        scale: SELU scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    elu_output = alpha * np.expm1(x)

    output = scale * np.where(

        x > 0, x, elu_output

    )

    return output

# Derivative of SELU

def selu_backward(x, alpha=SELU_ALPHA, scale=SELU_LAMBDA):
    """
    Compute the backward-pass derivative or input gradient for selu.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
        scale: SELU scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
    
    Notes:
        At non-differentiable boundary points, this implementation uses the stated piecewise convention.
        """

    x = np.asarray(x, dtype=np.float64)

    return scale * np.where(

        x > 0, 1, alpha * np.exp(x)

    )

def softplus(x):
    """
    Compute the softplus activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    #np.loagaddexp(0, x) == log(exp(0) + exp(x))

    # This is numerically stable

    return np.logaddexp(0.0, x)

def softplus_backward(x):
    """
    Compute the backward-pass derivative or input gradient for softplus.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    return sigmoid(x)

def softsign(x):
    """
    Compute the softsign activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return x/(1.0 + np.abs(x))

def softsign_backward(x):
    """
    Compute the backward-pass derivative or input gradient for softsign.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return 1.0 / (1.0 + np.abs(x))**2

def erf_approx(x):
    """
    Approximate the Gaussian error function using a numerically stable closed-form approximation.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    a = 8.0 * (np.pi - 3.0) / (3.0 * np.pi * (4.0 - np.pi))

    x_squared = x**2

    first_component = (4.0/np.pi + (a * x_squared))

    second_component = (1 + (a * x_squared))

    exponent = -x_squared * (first_component/second_component)

    return np.sign(x) * np.sqrt(

        np.maximum(0.0, 1.0 - np.exp(exponent)))

# def gelu_exact(x):

#     x = np.asarray(x, dtype=np.float64)

#     return 0.5 * x * (

#         1.0 + erf_approx(x / np.sqrt(2.0))

#     )

# # Derivative of ELU

# def gelu_exact_backward(x):

#     x = np.asarray(x, dtype=np.float64)

#     x_squared = x**2

#     phi_exponent = -x_squared / 2

#     phi = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(phi_exponent)

#     Phi = 0.5 * (1 + erf_approx(x / np.sqrt(2.0)))

#     return Phi + (x * phi)

def gelu(x):
    """
    Compute the gelu activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    x_cube = x**3

    c = np.sqrt(2.0 / np.pi)

    u = c * (x + 0.044715 * x_cube)

    output = (x / 2.0) * (1.0 + np.tanh(u))

    return output

def gelu_backward(x):
    """
    Compute the backward-pass derivative or input gradient for gelu.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    x_squared = x**2

    x_cube = x**3

    c = np.sqrt(2.0 / np.pi)

    u = c * (x + 0.044715 * x_cube)

    a = 1.0 + np.tanh(u)

    b = 1.0 - (np.tanh(u))**2

    d = c * (1 + 0.134145 * x_squared)

    output = 0.5 * a + 0.5 * x * b * d

    return output

def swish(x, beta=1.0):
    """
    Compute the swish activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
        beta: Swish scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return x * sigmoid(beta * x)

def swish_backward(x, beta=1.0):
    """
    Compute the backward-pass derivative or input gradient for swish.
    
    Args:
        x: Input array or tensor-like values.
        beta: Swish scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    s = sigmoid(beta * x)

    return s + beta * x * s * (1.0 - s)

def mish(x):
    """
    Compute the mish activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return x * np.tanh(softplus(x))

def mish_backward(x):
    """
    Compute the backward-pass derivative or input gradient for mish.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    a = np.tanh(softplus(x))

    b = x * sigmoid(x)

    tanh_squared = a**2

    output = a + b * (1 - tanh_squared)

    return output

def hard_sigmoid(x):
    """
    Compute the hard sigmoid activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.clip(

        (x + 3.0) / 6.0, 0.0, 1

    )

def hard_sigmoid_backward(x):
    """
    Compute the backward-pass derivative or input gradient for hard_sigmoid.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
    
    Notes:
        At non-differentiable boundary points, this implementation uses the stated piecewise convention.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.where(

        (x > -3.0) & (x < 3.0),

        1.0 / 6.0,

        0.0

    )

def hard_swish(x):
    """
    Compute the hard swish activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return x * hard_sigmoid(x)

def hard_swish_backward(x):
    """
    Compute the backward-pass derivative or input gradient for hard_swish.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
    
    Notes:
        At non-differentiable boundary points, this implementation uses the stated piecewise convention.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.where(

        x <= -3.0, 0.0, np.where(

            x < 3.0,

            (2.0 * x + 3.0)  / 6.0,

            1.0

        )

    )

def relu6(x):
    """
    Compute the relu6 activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return np.clip(

        x,

        0.0,

        6.0

    )

def celu(x, alpha=1.0):
    """
    Compute the celu activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    if alpha <= 0:

        raise ValueError("alpha must be positive")

    return np.where(

        x > 0,

        x,

        alpha * np.expm1(x / alpha)

    )

def celu_backward(x, alpha=1.0):
    """
    Compute the backward-pass derivative or input gradient for celu.
    
    Args:
        x: Input array or tensor-like values.
        alpha: Negative-slope or scaling parameter.
    
    Returns:
        NumPy array containing the computed output or gradient.
    
    Notes:
        At non-differentiable boundary points, this implementation uses the stated piecewise convention.
        """

    x = np.asarray(x, dtype=np.float64)

    if alpha <= 0:

        raise ValueError("alpha must be positive")

    return np.where(

        x > 0,

        1.0,

        np.exp(x / alpha)

    )

def gelu_exact(x):
    """
    Compute the gelu exact activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return 0.5 * x * (

        1.0 + erf_approx(x / np.sqrt(2.0))

    )

def gelu_exact_backward(x):
    """
    Compute the backward-pass derivative or input gradient for gelu_exact.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    x_squared = x**2

    phi_exponent = -x_squared / 2

    phi = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(phi_exponent)

    Phi = 0.5 * (1 + erf_approx(x / np.sqrt(2.0)))

    return Phi + (x * phi)

def gelu_approx(x):
    """
    Compute the gelu approx activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    x_cube = x**3

    c = np.sqrt(2.0 / np.pi)

    u = c * (x + 0.044715 * x_cube)

    output = (x / 2.0) * (1.0 + np.tanh(u))

    return output

def gelu_approx_backward(x):
    """
    Compute the backward-pass derivative or input gradient for gelu_approx.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    x_squared = x**2

    x_cube = x**3

    c = np.sqrt(2.0 / np.pi)

    u = c * (x + 0.044715 * x_cube)

    a = 1.0 + np.tanh(u)

    b = 1.0 - (np.tanh(u))**2

    d = c * (1 + 0.134145 * x_squared)

    output = 0.5 * a + 0.5 * x * b * d

    return output

def glu(a, b):
    """
    Compute the glu activation or helper function.
    
    Args:
        a: Input array or tensor-like values.
        b: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    return a * sigmoid(b)

def glu_backward(a, b, grad_output):
    """
    Compute gradients with respect to both inputs of the gated linear unit.
    
    Args:
        a: Input array or tensor-like values.
        b: Input array or tensor-like values.
        grad_output: Gradient propagated from the next layer.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    s = sigmoid(b)

    grad_a = grad_output * s

    grad_b =  grad_output * a * s * (1.0 - s)

    return grad_a, grad_b

def swiglu(gate, value):
    """
    Compute the swiglu activation or helper function.
    
    Args:
        gate: Input array or tensor-like values.
        value: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    # Swish(A) x (B)

    # gate = A, value = B

    return swish(gate) * value

def swiglu_backward(gate, value, grad_output):
    """
    Compute gradients with respect to the gate and value inputs of SWIGLU.
    
    Args:
        gate: Input array or tensor-like values.
        value: Input array or tensor-like values.
        grad_output: Gradient propagated from the next layer.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    # dY/dA

    grad_gate = grad_output * value * swish_backward(gate)

    grad_value = grad_output * swish(gate)

    return grad_gate, grad_value

def geglu(gate, value):
    """
    Compute the geglu activation or helper function.
    
    Args:
        gate: Input array or tensor-like values.
        value: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    # gate = A, value =B, gate_output

    return (gate * gelu_approx(gate))*value

def geglu_backward(gate, value, grad_output):
    """
    Compute gradients with respect to the gate and value inputs of GEGLU.
    
    Args:
        gate: Input array or tensor-like values.
        value: Input array or tensor-like values.
        grad_output: Gradient propagated from the next layer.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    grad_gate = (grad_output * value * gelu_approx_backward(gate))

    grad_value = (grad_output * gelu_approx(gate))

    return grad_gate, grad_value

def reglu(gate, value):
    """
    Compute the reglu activation or helper function.
    
    Args:
        gate: Input array or tensor-like values.
        value: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    return relu(gate) * value

def reglu_backward(gate, value, grad_output):
    """
    Compute gradients with respect to the gate and value inputs of REGLU.
    
    Args:
        gate: Input array or tensor-like values.
        value: Input array or tensor-like values.
        grad_output: Gradient propagated from the next layer.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    grad_gate = (grad_output * value * (gate > 0))

    grad_value = (grad_output * relu(gate))

    return grad_gate, grad_value

def squared_relu(x):
    """
    Compute the squared relu activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    return relu(x)**2

def squared_relu_backward(x):
    """
    Compute the backward-pass derivative or input gradient for squared_relu.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asanyarray(x, dtype=np.float64)

    return np.where(x > 0.0, 2.0 * x, 0.0)

def softmax(x, axis=-1):
    """
    Compute the softmax stable activation or helper function.
    
    Args:
        x: Input array or tensor-like values.
        axis: Axis along which the operation is applied.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    x = np.asarray(x, dtype=np.float64)

    max_x = np.max(x, axis=axis, keepdims=True)

    exp_x = np.exp(x - max_x)

    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

### Numpy Implementation of Softmax  Jacobian Derivative

def softmax_jacobian(x):
    """
    Compute the Jacobian matrix of the softmax function for a one-dimensional input.
    
    Args:
        x: Input array or tensor-like values.
    
    Returns:
        NumPy array containing the computed output or gradient.
        """

    s = softmax(x)

    return np.diag(s) - np.outer(s, s)


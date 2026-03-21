import numpy as np


class Adam:
    """Adam optimizer implemented from scratch using only NumPy."""

    def __init__(self, parameters, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, max_grad_norm=1.0):
        """
        Args:
            parameters: list of (param_array, name_string) tuples from model.parameters()
            lr: learning rate
            beta1: exponential decay rate for first moment
            beta2: exponential decay rate for second moment
            eps: small constant for numerical stability
            max_grad_norm: maximum gradient norm for clipping
        """
        self.parameters = parameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.max_grad_norm = max_grad_norm
        self.t = 0

        # Initialize first and second moment estimates as zeros
        self.m = [np.zeros_like(param) for param, _ in self.parameters]
        self.v = [np.zeros_like(param) for param, _ in self.parameters]

    def step(self, gradients):
        """
        Perform a single optimization step.

        Args:
            gradients: list of (grad_array, name_string) tuples from model.gradients(),
                       matching parameters order
        """
        # --- Gradient clipping ---
        global_norm = np.sqrt(sum(np.sum(grad ** 2) for grad, _ in gradients))

        if global_norm > self.max_grad_norm:
            clip_coef = self.max_grad_norm / global_norm
            grads = [grad * clip_coef for grad, _ in gradients]
        else:
            grads = [grad for grad, _ in gradients]

        # --- Adam update ---
        self.t += 1

        for i, (param, _name) in enumerate(self.parameters):
            grad = grads[i]

            # Update biased first moment estimate
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad

            # Update biased second raw moment estimate
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grad ** 2

            # Bias-corrected moment estimates
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            # Update parameters in-place so the model sees the changes
            param[:] = param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

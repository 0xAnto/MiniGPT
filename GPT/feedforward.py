import numpy as np


class FeedForward:
    """2-layer MLP feed-forward network for a from-scratch GPT (NumPy only)."""

    def __init__(self, d_model):
        self.d_model = d_model
        d_ff = 4 * d_model

        # Xavier uniform initialization
        limit1 = np.sqrt(6.0 / (d_model + d_ff))
        self.W1 = np.random.uniform(-limit1, limit1, (d_model, d_ff))
        self.b1 = np.zeros(d_ff)

        limit2 = np.sqrt(6.0 / (d_ff + d_model))
        self.W2 = np.random.uniform(-limit2, limit2, (d_ff, d_model))
        self.b2 = np.zeros(d_model)

        # Gradient placeholders
        self.dW1 = None
        self.dW2 = None
        self.db1 = None
        self.db2 = None

        # Cache for backward pass
        self._x = None
        self._hidden = None
        self._activated = None

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: input array of shape (seq_len, d_model)

        Returns:
            output array of shape (seq_len, d_model)
        """
        self._x = x
        self._hidden = x @ self.W1 + self.b1
        self._activated = np.maximum(0, self._hidden)
        output = self._activated @ self.W2 + self.b2
        return output

    def backward(self, dout):
        """
        Backward pass.

        Args:
            dout: upstream gradient of shape (seq_len, d_model)

        Returns:
            dx: gradient w.r.t. input, shape (seq_len, d_model)
        """
        # Projection layer gradients
        self.dW2 = self._activated.T @ dout
        self.db2 = dout.sum(axis=0)

        # Backprop through projection
        dactivated = dout @ self.W2.T

        # ReLU backward
        dhidden = dactivated * (self._hidden > 0)

        # Expansion layer gradients
        self.dW1 = self._x.T @ dhidden
        self.db1 = dhidden.sum(axis=0)

        # Input gradient
        dx = dhidden @ self.W1.T
        return dx

    def parameters(self):
        """Returns list of (param_array, name) tuples."""
        return [
            (self.W1, "W1"),
            (self.b1, "b1"),
            (self.W2, "W2"),
            (self.b2, "b2"),
        ]

    def gradients(self):
        """Returns list of (grad_array, name) tuples matching parameters."""
        return [
            (self.dW1, "W1"),
            (self.db1, "b1"),
            (self.dW2, "W2"),
            (self.db2, "b2"),
        ]

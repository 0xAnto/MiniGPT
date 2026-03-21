import numpy as np


class LayerNorm:
    """Layer normalization with learnable scale (gamma) and shift (beta)."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        self.eps = eps
        self.gamma = np.ones(d_model)
        self.beta = np.zeros(d_model)
        # Gradients
        self.dgamma = None
        self.dbeta = None
        # Cache for backward
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (seq_len, d_model) -> (seq_len, d_model)"""
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        self.x_norm = (x - mean) / np.sqrt(var + self.eps)
        self._cache = (x, mean, var)
        return self.gamma * self.x_norm + self.beta

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """dout: (seq_len, d_model) -> dx: (seq_len, d_model)"""
        x, mean, var = self._cache
        N = x.shape[-1]
        std_inv = 1.0 / np.sqrt(var + self.eps)

        # Parameter gradients
        self.dgamma = np.sum(dout * self.x_norm, axis=0)
        self.dbeta = np.sum(dout, axis=0)

        # Input gradient
        dx_norm = dout * self.gamma
        dvar = np.sum(dx_norm * (x - mean) * -0.5 * std_inv**3, axis=-1, keepdims=True)
        dmean = np.sum(dx_norm * -std_inv, axis=-1, keepdims=True) + dvar * np.mean(-2.0 * (x - mean), axis=-1, keepdims=True)
        dx = dx_norm * std_inv + dvar * 2.0 * (x - mean) / N + dmean / N
        return dx

    def parameters(self):
        return [(self.gamma, 'gamma'), (self.beta, 'beta')]

    def gradients(self):
        return [(self.dgamma, 'gamma'), (self.dbeta, 'beta')]

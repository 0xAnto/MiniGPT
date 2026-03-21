import numpy as np


class Attention:
    """Single-head scaled dot-product attention with causal masking."""

    def __init__(self, d_model, head_dim):
        self.d_model = d_model
        self.head_dim = head_dim

        # Xavier uniform initialization
        limit_qkv = np.sqrt(6.0 / (d_model + head_dim))
        self.W_q = np.random.uniform(-limit_qkv, limit_qkv, (d_model, head_dim))
        self.W_k = np.random.uniform(-limit_qkv, limit_qkv, (d_model, head_dim))
        self.W_v = np.random.uniform(-limit_qkv, limit_qkv, (d_model, head_dim))

        self.b_q = np.zeros(head_dim)
        self.b_k = np.zeros(head_dim)
        self.b_v = np.zeros(head_dim)

        # Gradient storage
        self.dW_q = None
        self.dW_k = None
        self.dW_v = None
        self.db_q = None
        self.db_k = None
        self.db_v = None

    def forward(self, x):
        """
        Args:
            x: input of shape (seq_len, d_model)
        Returns:
            output of shape (seq_len, head_dim)
        """
        self.x = x
        seq_len = x.shape[0]

        # Linear projections
        self.Q = x @ self.W_q + self.b_q  # (seq_len, head_dim)
        self.K = x @ self.W_k + self.b_k  # (seq_len, head_dim)
        self.V = x @ self.W_v + self.b_v  # (seq_len, head_dim)

        # Scaled dot-product scores
        scale = np.sqrt(self.head_dim)
        self.scores = (self.Q @ self.K.T) / scale  # (seq_len, seq_len)

        # Causal mask: set upper triangle to -1e9
        mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        self.scores[mask] = -1e9

        # Numerically stable softmax
        scores_max = np.max(self.scores, axis=-1, keepdims=True)
        exp_scores = np.exp(self.scores - scores_max)
        self.weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)  # (seq_len, seq_len)

        # Weighted sum of values
        output = self.weights @ self.V  # (seq_len, head_dim)

        return output

    def backward(self, dout):
        """
        Args:
            dout: gradient of loss w.r.t. output, shape (seq_len, head_dim)
        Returns:
            dx: gradient of loss w.r.t. input x, shape (seq_len, d_model)
        """
        seq_len = dout.shape[0]
        scale = np.sqrt(self.head_dim)

        # Backprop through weights @ V
        dweights = dout @ self.V.T     # (seq_len, seq_len)
        dV = self.weights.T @ dout     # (seq_len, head_dim)

        # Backprop through softmax
        # dscore_i = weight_i * (dweight_i - sum(dweight * weights))
        sum_dw_w = np.sum(dweights * self.weights, axis=-1, keepdims=True)  # (seq_len, 1)
        dscores = self.weights * (dweights - sum_dw_w)  # (seq_len, seq_len)

        # Apply causal mask to dscores (zero out upper triangle)
        mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        dscores[mask] = 0.0

        # Scale
        dscores = dscores / scale

        # Backprop through Q @ K.T
        dQ = dscores @ self.K          # (seq_len, head_dim)
        dK = dscores.T @ self.Q        # (seq_len, head_dim)

        # Parameter gradients
        self.dW_q = self.x.T @ dQ      # (d_model, head_dim)
        self.dW_k = self.x.T @ dK      # (d_model, head_dim)
        self.dW_v = self.x.T @ dV      # (d_model, head_dim)
        self.db_q = np.sum(dQ, axis=0)  # (head_dim,)
        self.db_k = np.sum(dK, axis=0)  # (head_dim,)
        self.db_v = np.sum(dV, axis=0)  # (head_dim,)

        # Input gradient
        dx = dQ @ self.W_q.T + dK @ self.W_k.T + dV @ self.W_v.T  # (seq_len, d_model)

        return dx

    def parameters(self):
        """Returns list of (param_array, name_string) tuples."""
        return [
            (self.W_q, "W_q"),
            (self.W_k, "W_k"),
            (self.W_v, "W_v"),
            (self.b_q, "b_q"),
            (self.b_k, "b_k"),
            (self.b_v, "b_v"),
        ]

    def gradients(self):
        """Returns list of (grad_array, name_string) tuples matching parameters."""
        return [
            (self.dW_q, "W_q"),
            (self.dW_k, "W_k"),
            (self.dW_v, "W_v"),
            (self.db_q, "b_q"),
            (self.db_k, "b_k"),
            (self.db_v, "b_v"),
        ]

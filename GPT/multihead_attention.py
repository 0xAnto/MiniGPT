import numpy as np
from GPT.attention import Attention


class MultiHeadAttention:
    """Multi-head attention: runs n_heads parallel attention heads, concatenates, projects."""

    def __init__(self, d_model, n_heads):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.heads = [Attention(d_model, self.head_dim) for _ in range(n_heads)]

        limit = np.sqrt(6.0 / (d_model + d_model))
        self.W_o = np.random.uniform(-limit, limit, (d_model, d_model))
        self.b_o = np.zeros(d_model)
        self.dW_o = None
        self.db_o = None

    def forward(self, x):
        """x: (seq_len, d_model) -> (seq_len, d_model)"""
        head_outputs = [head.forward(x) for head in self.heads]
        self.concat = np.concatenate(head_outputs, axis=-1)
        return self.concat @ self.W_o + self.b_o

    def backward(self, dout):
        """dout: (seq_len, d_model) -> dx: (seq_len, d_model)"""
        self.dW_o = self.concat.T @ dout
        self.db_o = dout.sum(axis=0)
        dconcat = dout @ self.W_o.T

        dhead_outputs = np.split(dconcat, self.n_heads, axis=-1)

        dx = np.zeros_like(self.heads[0].x)
        for head, dhead in zip(self.heads, dhead_outputs):
            dx += head.backward(dhead)
        return dx

    def parameters(self):
        params = []
        for i, head in enumerate(self.heads):
            for param, name in head.parameters():
                params.append((param, f"head{i}_{name}"))
        params.append((self.W_o, "W_o"))
        params.append((self.b_o, "b_o"))
        return params

    def gradients(self):
        grads = []
        for i, head in enumerate(self.heads):
            for grad, name in head.gradients():
                grads.append((grad, f"head{i}_{name}"))
        grads.append((self.dW_o, "W_o"))
        grads.append((self.db_o, "b_o"))
        return grads

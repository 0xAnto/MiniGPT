import numpy as np


class Embedding:
    """Token + positional embedding layer (NumPy only)."""

    def __init__(self, vocab_size, d_model, max_seq_len):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Learnable parameters
        self.token_embed = np.random.normal(0, 0.02, (vocab_size, d_model))
        self.pos_embed = np.random.normal(0, 0.02, (max_seq_len, d_model))

        # Gradient accumulators
        self.dtoken_embed = np.zeros_like(self.token_embed)
        self.dpos_embed = np.zeros_like(self.pos_embed)

        # Cache for backward
        self._input_ids = None
        self._positions = None

    def forward(self, input_ids):
        """
        Args:
            input_ids: 1D integer array of shape (seq_len,).

        Returns:
            output: array of shape (seq_len, d_model).
        """
        self._input_ids = input_ids
        self._positions = np.arange(len(input_ids))

        output = self.token_embed[input_ids] + self.pos_embed[self._positions]
        return output

    def backward(self, dout):
        """
        Args:
            dout: upstream gradient of shape (seq_len, d_model).

        Embedding backward is scatter-add: accumulate upstream gradients
        into the rows that were looked up during forward.
        """
        self.dtoken_embed = np.zeros_like(self.token_embed)
        np.add.at(self.dtoken_embed, self._input_ids, dout)

        self.dpos_embed = np.zeros_like(self.pos_embed)
        np.add.at(self.dpos_embed, self._positions, dout)

    def parameters(self):
        """Returns list of (param_array, name) tuples."""
        return [
            (self.token_embed, "token_embed"),
            (self.pos_embed, "pos_embed"),
        ]

    def gradients(self):
        """Returns list of (grad_array, name) tuples matching parameters()."""
        return [
            (self.dtoken_embed, "token_embed"),
            (self.dpos_embed, "pos_embed"),
        ]

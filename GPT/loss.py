import numpy as np


class CrossEntropyLoss:
    """Softmax + cross-entropy loss for character-level GPT (NumPy only)."""

    def forward(self, logits, targets):
        """
        Compute cross-entropy loss with numerically stable softmax.

        Args:
            logits: (seq_len, vocab_size) raw model output
            targets: (seq_len,) integer indices of correct characters

        Returns:
            Scalar loss value.
        """
        # Numerically stable softmax per row
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

        # Cache for backward
        self.probs = probs
        self.targets = targets

        seq_len = logits.shape[0]

        # Cross-entropy: -mean of log(prob of correct class)
        correct_probs = probs[np.arange(seq_len), targets]
        loss = -np.mean(np.log(np.clip(correct_probs, 1e-8, 1.0)))

        return loss

    def backward(self):
        """
        Compute gradient of loss w.r.t. logits.

        Returns:
            dlogits: (seq_len, vocab_size)
        """
        seq_len = self.probs.shape[0]

        dlogits = self.probs.copy()
        dlogits[np.arange(seq_len), self.targets] -= 1
        dlogits /= seq_len

        return dlogits

import numpy as np
from GPT.embedding import Embedding
from GPT.transformer_block import TransformerBlock
from GPT.layernorm import LayerNorm


class MiniGPT:
    """Full GPT model: embedding -> N transformer blocks -> layer norm -> output projection."""

    def __init__(self, vocab_size, d_model=16, n_heads=1, n_layers=1, context_length=32):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.context_length = context_length

        self.embedding = Embedding(vocab_size, d_model, context_length)
        self.blocks = [TransformerBlock(d_model, n_heads) for _ in range(n_layers)]
        self.final_ln = LayerNorm(d_model)

        # Output projection (not tied to embedding)
        limit = np.sqrt(6.0 / (d_model + vocab_size))
        self.W_proj = np.random.uniform(-limit, limit, (d_model, vocab_size))
        self.b_proj = np.zeros(vocab_size)
        self.dW_proj = None
        self.db_proj = None

    def forward(self, input_ids):
        """input_ids: (seq_len,) -> logits: (seq_len, vocab_size)"""
        x = self.embedding.forward(input_ids)

        for block in self.blocks:
            x = block.forward(x)

        x = self.final_ln.forward(x)

        self.ln_out = x
        logits = x @ self.W_proj + self.b_proj
        return logits

    def backward(self, dlogits):
        """dlogits: (seq_len, vocab_size) -> updates all parameter gradients"""
        # Output projection backward
        self.dW_proj = self.ln_out.T @ dlogits
        self.db_proj = dlogits.sum(axis=0)
        dx = dlogits @ self.W_proj.T

        # Final layer norm backward
        dx = self.final_ln.backward(dx)

        # Transformer blocks backward (reverse order)
        for block in reversed(self.blocks):
            dx = block.backward(dx)

        # Embedding backward
        self.embedding.backward(dx)

    def parameters(self):
        params = []
        for p, n in self.embedding.parameters():
            params.append((p, f"emb_{n}"))
        for i, block in enumerate(self.blocks):
            for p, n in block.parameters():
                params.append((p, f"block{i}_{n}"))
        for p, n in self.final_ln.parameters():
            params.append((p, f"final_ln_{n}"))
        params.append((self.W_proj, "W_proj"))
        params.append((self.b_proj, "b_proj"))
        return params

    def gradients(self):
        grads = []
        for g, n in self.embedding.gradients():
            grads.append((g, f"emb_{n}"))
        for i, block in enumerate(self.blocks):
            for g, n in block.gradients():
                grads.append((g, f"block{i}_{n}"))
        for g, n in self.final_ln.gradients():
            grads.append((g, f"final_ln_{n}"))
        grads.append((self.dW_proj, "W_proj"))
        grads.append((self.db_proj, "b_proj"))
        return grads

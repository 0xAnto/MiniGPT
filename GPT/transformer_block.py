import numpy as np
from GPT.layernorm import LayerNorm
from GPT.multihead_attention import MultiHeadAttention
from GPT.feedforward import FeedForward


class TransformerBlock:
    """Single Transformer block: pre-norm architecture with residual connections."""

    def __init__(self, d_model, n_heads):
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = LayerNorm(d_model)
        self.ff = FeedForward(d_model)

    def forward(self, x):
        """x: (seq_len, d_model) -> (seq_len, d_model)"""
        self.x_input = x

        # Pre-norm attention + residual
        x_norm1 = self.ln1.forward(x)
        attn_out = self.attn.forward(x_norm1)
        self.x_after_attn = x + attn_out

        # Pre-norm FFN + residual
        x_norm2 = self.ln2.forward(self.x_after_attn)
        ff_out = self.ff.forward(x_norm2)
        output = self.x_after_attn + ff_out

        return output

    def backward(self, dout):
        """dout: (seq_len, d_model) -> dx: (seq_len, d_model)"""
        # Second residual: output = x_after_attn + ff(ln2(x_after_attn))
        dx_after_attn = dout.copy()  # straight-through path
        dff_input = dout.copy()       # through FF path
        dln2_out = self.ff.backward(dff_input)
        dx_after_attn += self.ln2.backward(dln2_out)

        # First residual: x_after_attn = x_input + attn(ln1(x_input))
        dx_input = dx_after_attn.copy()  # straight-through path
        dattn_input = dx_after_attn.copy()  # through attention path
        dln1_out = self.attn.backward(dattn_input)
        dx_input += self.ln1.backward(dln1_out)

        return dx_input

    def parameters(self):
        params = []
        for p, n in self.ln1.parameters():
            params.append((p, f"ln1_{n}"))
        for p, n in self.attn.parameters():
            params.append((p, f"attn_{n}"))
        for p, n in self.ln2.parameters():
            params.append((p, f"ln2_{n}"))
        for p, n in self.ff.parameters():
            params.append((p, f"ff_{n}"))
        return params

    def gradients(self):
        grads = []
        for g, n in self.ln1.gradients():
            grads.append((g, f"ln1_{n}"))
        for g, n in self.attn.gradients():
            grads.append((g, f"attn_{n}"))
        for g, n in self.ln2.gradients():
            grads.append((g, f"ln2_{n}"))
        for g, n in self.ff.gradients():
            grads.append((g, f"ff_{n}"))
        return grads

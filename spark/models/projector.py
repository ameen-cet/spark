import torch
import torch.nn as nn

def init_layer(layer):
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, 'bias'):
        if layer.bias is not None:
            layer.bias.data.fill_(0.)


def init_bn(bn):
    bn.bias.data.fill_(0.)
    bn.weight.data.fill_(1.)

class Projector(nn.Module):
    """speech_only variant: adds a final LayerNorm (output_norm) so projected
    audio tokens start out at roughly the same L2-norm scale as the decoder's
    text token embeddings, instead of the unconstrained scale linear2 alone
    would produce (measured at ~15.6 vs. text embeddings' ~2.7-3.2 -- a ~5-6x
    mismatch). output_norm's weight is initialized to target_norm/sqrt(d_out)
    so the average output norm starts near target_norm rather than the
    sqrt(d_out) a default-initialized LayerNorm would produce.
    """

    def __init__(self, d_in: int = 1024, d_out: int = 128, target_norm: float = 3.0):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.linear1 = nn.Linear(d_in, d_out, bias=False)
        self.linear2 = nn.Linear(d_out, d_out, bias=False)
        self.layer_norm = nn.LayerNorm(d_out)
        self.output_norm = nn.LayerNorm(d_out)
        self.init_weights(target_norm)

    def init_weights(self, target_norm: float = 3.0):
        init_layer(self.linear1)
        init_layer(self.linear2)
        init_bn(self.layer_norm)
        self.output_norm.bias.data.fill_(0.)
        self.output_norm.weight.data.fill_(target_norm / (self.d_out ** 0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.layer_norm(x)
        x = nn.functional.gelu(x)
        x = self.linear2(x)
        x = self.output_norm(x)
        return x
"""Two-layer LSTM forecaster: 7 previous days (one 48-slot vector per day) -> next 48 slots.

LoadLSTM is the reference model. forward_many runs the same arithmetic for many homes
at once, each with its own weights, so a federated round does not need a Python loop
over homes. tests/ checks that both give the same output.
"""
import torch
from torch import nn


class LoadLSTM(nn.Module):
    def __init__(self, slots: int = 48, hidden_size: int = 32, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=slots, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, slots)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, days, 48)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


SHAPES = [tuple(p.shape) for p in LoadLSTM().parameters()]
SIZES = [torch.Size(s).numel() for s in SHAPES]
DIM = sum(SIZES)


def init_vector(seed: int) -> torch.Tensor:
    """Initial weights as one flat vector of DIM numbers."""
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    v = torch.cat([p.detach().flatten() for p in LoadLSTM().parameters()])
    torch.set_rng_state(state)
    return v


def unflatten(w: torch.Tensor) -> list:
    """(homes, DIM) -> list of weight tensors with a leading home axis."""
    return [t.reshape((len(w),) + s) for t, s in zip(w.split(SIZES, dim=1), SHAPES)]


def _lstm_layer(x, w_ih, w_hh, b_ih, b_hh):
    homes, batch, steps, _ = x.shape
    wx = torch.bmm(x.reshape(homes, batch * steps, -1), w_ih.transpose(1, 2))
    wx = wx.reshape(homes, batch, steps, -1) + (b_ih + b_hh)[:, None, None]
    h = c = x.new_zeros(homes, batch, w_hh.shape[-1])
    w_hh, out = w_hh.transpose(1, 2), []
    for t in range(steps):
        i, f, g, o = torch.baddbmm(wx[:, :, t], h, w_hh).chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        out.append(h)
    return torch.stack(out, 2)


def forward_many(p: list, x: torch.Tensor) -> torch.Tensor:
    """x: (homes, batch, 7, 48) -> (homes, batch, 48); p comes from unflatten."""
    h = _lstm_layer(_lstm_layer(x, *p[0:4]), *p[4:8])[:, :, -1]
    return torch.baddbmm(p[9][:, None], h, p[8].transpose(1, 2))


@torch.no_grad()
def predict(w: torch.Tensor, x: torch.Tensor, chunk: int = 100) -> torch.Tensor:
    """w: (DIM,) one shared model, or (homes, DIM) one model per home."""
    if w.dim() == 1:
        w = w.expand(len(x), -1)
    return torch.cat([forward_many(unflatten(w[i:i + chunk]), x[i:i + chunk]) for i in range(0, len(x), chunk)])

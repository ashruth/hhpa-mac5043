"""Two-layer LSTM forecaster: 7 previous days (one 48-slot vector per day) -> next 48 slots."""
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

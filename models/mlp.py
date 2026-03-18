import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim, num_classes, hidden_dim=128, num_layers=2):
        super().__init__()
        if num_layers == 1:
            layers = [nn.Linear(in_dim, num_classes)]
        else:
            layers = [
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, num_classes),
            ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

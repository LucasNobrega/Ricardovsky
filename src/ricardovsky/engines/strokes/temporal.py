"""Torch-only experimental modules. Imported on demand by the engine."""
import torch
from torch import nn

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


class Graph(nn.Module):
    """Spatial graph convolution on COCO joints followed by temporal convolutions."""
    def __init__(self, inputs, width):
        super().__init__()
        self.in_channels = inputs
        adj = torch.zeros(17, 17)
        for a, b in BONES:
            adj[a, b] = adj[b, a] = 1
        self.register_buffer("neighbors", adj / adj.sum(1, keepdim=True), persistent=False)
        self.mix = nn.Conv2d(10, 8, 1)
        self.project = nn.Conv1d(17 * 8 + inputs - 85, width, 1)

    def forward(self, x):
        joints = x[:, :85].reshape(len(x), 17, 5, -1)
        nearby = torch.einsum("ij,bjct->bict", self.neighbors, joints)
        h = self.mix(torch.cat([joints, nearby], 2).transpose(1, 2)).relu()
        return self.project(torch.cat([h.flatten(1, 2), x[:, 85:]], 1))


class MultiScale(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.paths = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d, padding=d)
                                   for d in (1, dilation * 2))
        self.mix = nn.Sequential(nn.Conv1d(width * 2, width, 1), nn.BatchNorm1d(width), nn.ReLU())

    def forward(self, x):
        return x + self.mix(torch.cat([layer(x) for layer in self.paths], 1))


class Heads(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.detect = nn.Conv1d(width, 1, 1)
        self.kind = nn.Conv1d(width, classes - 1, 1)
        self.contact = nn.Conv1d(width, 1, 1)

    def forward(self, x):
        return torch.cat([self.detect(x), self.kind(x), self.contact(x)], 1)


def logits(out, multi):
    if not multi:
        return out
    # P(stroke type) = P(stroke) * P(type | stroke)
    return torch.cat([torch.zeros_like(out[:, :1]), out[:, :1] + out[:, 1:-1].log_softmax(1)], 1)


def pretrain(net, examples, steps, width, rng, crop):
    """Masked joint reconstruction using only the optimizer's training sequences."""
    encoder = net[:-1]
    decoder = nn.Conv1d(width, 34, 1)
    opt = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=.001)
    for _ in range(steps):
        x = rng.choice(examples)[0]
        a = rng.randrange(max(1, len(x) - crop + 1))
        batch = torch.from_numpy(x[a:a+crop].T.copy())[None]
        if batch.size(2) < 2:
            continue
        f = batch[:, :85].unflatten(1, (17, 5))
        target = f[:, :, :2].clone()
        mask = (torch.rand_like(f[:, :, 2]) < .2) & (f[:, :, 2] > 0)
        if not mask.any():
            continue
        f.masked_fill_(mask.unsqueeze(2), 0)
        batch[:, 85:] = 0  # no shortcuts via derived geometry
        pred = decoder(encoder(batch)).unflatten(1, (17, 2))
        loss = ((pred - target).square().sum(2))[mask].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

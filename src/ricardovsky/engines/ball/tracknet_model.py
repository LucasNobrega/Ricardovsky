"""TrackNetV3's network and its weights file (torch): imported only when a detection runs."""
import hashlib
import urllib.request
from pathlib import Path

import torch
from torch import nn

SEQ = 4  # frames per input, the last one being the frame the heatmap is for


class Conv(nn.Sequential):
    def __init__(self, i, o):
        super().__init__()
        self.conv, self.bn, self.relu = nn.Conv2d(i, o, 3, padding="same", bias=False), nn.BatchNorm2d(o), nn.ReLU()


class Block(nn.Sequential):  # 2 or 3 convs; the attribute names match the checkpoint
    def __init__(self, i, o, n):
        super().__init__()
        for k in range(n):
            self.add_module(f"conv_{k + 1}", Conv(i if k == 0 else o, o))


class TrackNetV3(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.down_block_1, self.down_block_2 = Block(3 * (SEQ + 1), d, 2), Block(d, 2 * d, 2)
        self.down_block_3, self.bottleneck = Block(2 * d, 4 * d, 3), Block(4 * d, 8 * d, 3)
        self.up_block_1, self.up_block_2 = Block(12 * d, 4 * d, 3), Block(6 * d, 2 * d, 2)
        self.up_block_3, self.predictor = Block(3 * d, d, 2), nn.Conv2d(d, SEQ, 1)

    def forward(self, x):
        return torch.sigmoid(self.logits(x))[:, -1]  # trained on the last frame only

    def logits(self, x):
        pool, up = nn.functional.max_pool2d, nn.functional.interpolate
        x1 = self.down_block_1(x)
        x2 = self.down_block_2(pool(x1, 2))
        x3 = self.down_block_3(pool(x2, 2))
        x = self.bottleneck(pool(x3, 2))
        x = self.up_block_1(torch.cat([up(x, scale_factor=2), x3], 1))
        x = self.up_block_2(torch.cat([up(x, scale_factor=2), x2], 1))
        x = self.up_block_3(torch.cat([up(x, scale_factor=2), x1], 1))
        return self.predictor(x)


def load(weights):
    """The network on the GPU if there is one, in eval mode, with its weights, as wide as they are (TLD-0045)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(weights, map_location=dev, weights_only=True)
    model = TrackNetV3(state["predictor.weight"].shape[1]).to(dev).eval()
    model.load_state_dict(state)
    return model, dev


def heatmaps(model, inputs):
    with torch.no_grad():  # fp32: fp16 is slower on the GTX 1060 (Pascal)
        return model(torch.stack(inputs)).cpu().numpy()


def fetch(path, url, sha256):
    """The weights as a plain tensor file at path, downloaded (pinned, checked) and converted once.
    The published checkpoint also pickles a training log (mmengine, numpy); torch's weights-only loader reads it
    with each of those names bound to an inert stub, so no code from the file runs and only the tensors are kept."""
    path = Path(path)
    if path.is_file():
        return path
    raw = path.with_suffix(".download")
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, raw)
    if hashlib.sha256(raw.read_bytes()).hexdigest() != sha256:
        raw.unlink()
        raise ValueError("the downloaded ball weights do not match their checksum")
    torch.save(tensors(raw), path)
    raw.unlink()
    return path


def tensors(raw):
    class Inert:
        def __init__(self, *a, **k): pass
        def __call__(self, *a, **k): return Inert()
        def __setstate__(self, s): pass
    names = torch.serialization.get_unsafe_globals_in_checkpoint(raw)
    with torch.serialization.safe_globals([(Inert, n) if n.split(".")[-1][0].isupper() or n.endswith(("ndarray", "dtype"))
                                           else (Inert(), n) for n in names]):
        state = torch.load(raw, map_location="cpu", weights_only=True)["state_dict"]
    return {k.removeprefix("module."): v for k, v in state.items() if isinstance(v, torch.Tensor)}

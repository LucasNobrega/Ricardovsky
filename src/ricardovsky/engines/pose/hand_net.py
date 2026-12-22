"""MediaPipe's hand landmarker with its two networks on CUDA, in batches: a palm detector, then 21 landmarks per palm.
MediaPipe's own Python package runs them on one core each, 57 ms per crop. The weights are read from its .task file, and
the steps around the networks follow its graph, so both find the same hands."""
import struct
import zipfile
from math import atan2, cos, pi, sin

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PALM, HAND, BATCH = 192, 224, 16  # the networks' input sides, pixels; pictures at a time
SCORE, PRESENCE, OVERLAP, HANDS = .3, .4, .3, 2  # GripEstimator.model's options, MediaPipe's overlap, hands per crop


class Table:
    """One flatbuffer table. Field numbers are those of TensorFlow Lite's schema.fbs."""

    def __init__(self, data, at):
        self.data, self.start = data, at
        self.fields = at - struct.unpack_from("<i", data, at)[0]
        self.size = struct.unpack_from("<H", data, self.fields)[0]

    def at(self, i):
        p = 4 + 2 * i
        shift = struct.unpack_from("<H", self.data, self.fields + p)[0] if p < self.size else 0
        return shift and self.start + shift

    def number(self, i, kind="i", default=0):
        return struct.unpack_from("<" + kind, self.data, self.at(i))[0] if self.at(i) else default

    def follow(self, at):
        return at + struct.unpack_from("<I", self.data, at)[0]

    def table(self, i):
        return Table(self.data, self.follow(self.at(i)))

    def array(self, i, kind="<i4"):
        if not self.at(i):
            return np.zeros(0, kind)
        at = self.follow(self.at(i))
        return np.frombuffer(self.data, kind, struct.unpack_from("<I", self.data, at)[0], at + 4)

    def tables(self, i):
        at = self.follow(self.at(i))
        return [Table(self.data, self.follow(at + 4 + 4 * k)) for k in range(struct.unpack_from("<I", self.data, at)[0])]


def same(x, kernel, stride):
    """TensorFlow's SAME padding, (picture, padding): the odd pixel goes to the right and the bottom, which torch's own
    padding can't do. An even padding is left to the operator: no copy of the picture."""
    pads = [max((-(-n // s) - 1) * s + k - n, 0) for n, k, s in zip(x.shape[2:], kernel, stride)]
    if not any(p % 2 for p in pads):
        return x, [p // 2 for p in pads]
    return F.pad(x, [n for p in pads[::-1] for n in (p // 2, p - p // 2)]), 0


class Net:
    """The operators of one .tflite file as torch calls. Pictures are channels first inside."""

    def __init__(self, data, device):
        model = Table(data, struct.unpack_from("<I", data, 0)[0])
        codes = [max(c.number(0, "b"), c.number(3)) for c in model.tables(1)]
        graph, buffers = model.tables(2)[0], model.tables(4)
        tensors, self.known, self.steps = graph.tables(0), {}, []
        self.inputs, self.outputs = graph.array(1).tolist(), graph.array(2).tolist()
        for i, t in enumerate(tensors):
            raw = buffers[t.number(2, "I")].array(0, "u1").tobytes()
            if raw:
                kind = {0: "<f4", 1: "<f2", 2: "<i4"}[t.number(1, "b")]
                self.known[i] = torch.from_numpy(np.frombuffer(raw, kind).reshape(t.array(0)).copy())
        for op in graph.tables(3):
            code, ins, outs = codes[op.number(0, "I")], op.array(1).tolist(), op.array(2).tolist()
            if code == 6:  # DEQUANTIZE: the weights are stored in half precision
                self.known[outs[0]] = self.known[ins[0]].float()
            else:
                self.steps.append((self.step(code, op, ins, tensors[outs[0]].array(0).tolist()),
                                   [i for i in ins if i not in self.known], outs[0]))
        self.known.update({i: v.to(device) for i, v in self.known.items()})  # in place: the steps read this dict

    def conv(self, o, ins, deep):
        """CONV_2D and, one filter per channel, DEPTHWISE_CONV_2D."""
        w = self.known[ins[1]].permute(*(3, 0, 1, 2) if deep else (0, 3, 1, 2)).contiguous()  # 2x faster than a view
        self.known[ins[1]] = w
        kernel, stride, pad = w.shape[2:], (o.number(2), o.number(1)), o.number(0, "b") == 0
        act, groups = self.active(o.number(4 if deep else 3, "b")), len(w) if deep else 1

        def run(x):
            x, p = same(x, kernel, stride) if pad else (x, 0)
            return act(F.conv2d(x, self.known[ins[1]], self.known[ins[2]], stride, p, groups=groups))
        return run

    def step(self, code, op, ins, shape):
        """One operator as a function of its unknown inputs."""
        known = self.known
        o = op.table(4) if op.at(4) else None
        simple = {14: torch.sigmoid, 40: lambda x: x.mean((2, 3)),  # LOGISTIC, MEAN over the picture, RESHAPE
                  22: lambda x: (x.permute(0, 2, 3, 1) if x.dim() == 4 else x).reshape(len(x), *shape[1:])}
        if code in simple:
            return simple[code]
        if code in (3, 4):
            return self.conv(o, ins, code == 4)
        if code == 0:  # ADD
            act = self.active(o.number(0, "b"))
            return lambda x, y: act(x + y)
        if code == 54:  # PRELU
            known[ins[1]] = known[ins[1]].flatten()
            return lambda x: F.prelu(x, known[ins[1]])
        if code == 17:  # MAX_POOL_2D
            kernel, stride = (o.number(4), o.number(3)), (o.number(2), o.number(1))
            return lambda x: F.max_pool2d(x, kernel, stride)  # an even picture: no padding
        if code == 34:  # PAD, rows of (before, after) for batch, height, width, channels
            p = known[ins[1]].tolist()
            return lambda x: F.pad(x, [*p[2], *p[1], *p[3]])
        if code == 23:  # RESIZE_BILINEAR
            size, corners = known[ins[1]].tolist(), bool(o.number(2, "b"))
            return lambda x: F.interpolate(x, size, mode="bilinear", align_corners=corners)
        if code == 2:  # CONCATENATION, of the anchors' rows
            return lambda *x: torch.cat(x, o.number(0))
        if code == 9:  # FULLY_CONNECTED
            return lambda x: F.linear(x.flatten(1), known[ins[1]], known[ins[2]])
        raise ValueError(f"Hand model: unknown operator {code}")

    @staticmethod
    def active(kind):
        return {0: lambda x: x, 1: F.relu, 3: F.relu6}[kind]

    def __call__(self, x):
        values = {self.inputs[0]: x}
        for run, ins, out in self.steps:
            values[out] = run(*(values[i] for i in ins))
        return [values[i] for i in self.outputs]


def anchors():
    """The centres of the palm detector's 2,016 boxes: 2 per cell of 24 x 24, then 6 per cell of 12 x 12."""
    grids = []
    for n, k in (24, 2), (12, 6):
        y, x = np.mgrid[:n, :n]
        grids.append(np.repeat(np.stack([x, y], -1).reshape(-1, 2), k, axis=0) + .5)
        grids[-1] /= n
    return np.concatenate(grids)


def palms(boxes, scores, centres):
    """Weighted non-maximum suppression. Rows of centre, size and 7 points (0: wrist, 2: middle knuckle), of the crop."""
    keep = scores >= SCORE
    rows, scores = boxes[keep] / PALM, scores[keep]
    rows[:, :2] += centres[keep]
    rows[:, 4:] += np.tile(centres[keep], 7)
    order = np.argsort(-scores, kind="stable")
    found = []
    while len(order) and len(found) < HANDS:
        low, high = rows[order, :2] - rows[order, 2:4] / 2, rows[order, :2] + rows[order, 2:4] / 2
        inner = np.clip(np.minimum(high, high[0]) - np.maximum(low, low[0]), 0, None).prod(1)
        area = rows[order, 2:4].prod(1)
        group = inner / (area + area[0] - inner) > OVERLAP
        group[0] = True
        found.append(np.average(rows[order[group]], axis=0, weights=scores[order[group]]))
        order = order[~group]
    return found


def turned(palm):
    """The square around a hand, fingers up: centre, side and angle, of the crop."""
    x, y, w, h = palm[:4]
    (x0, y0), (x1, y1) = palm[4:6], palm[8:10]
    a = pi / 2 - atan2(y0 - y1, x1 - x0)
    return x + h * .5 * sin(a), y - h * .5 * cos(a), 2.6 * max(w, h), a


class HandNets:
    """The hands of many square BGR crops: for each crop a list of (21, 2) landmarks, as shares of the crop."""

    def __init__(self, path, device="cuda"):
        with zipfile.ZipFile(path) as z:
            self.palm, self.hand = (Net(z.read(f"hand_{n}.tflite"), device) for n in ("detector", "landmarks_detector"))
        self.device, self.centres = device, anchors()

    def run(self, net, images):
        """The network's first two outputs, a batch at a time. The last one is filled up."""
        parts = []
        for i in range(0, len(images), BATCH):
            some = np.stack(images[i:i + BATCH])
            x = np.zeros((BATCH, *some.shape[1:]), np.uint8)
            x[:len(some)] = some
            x = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).flip(1).float() / 255  # BGR to RGB
            with torch.backends.cudnn.flags(enabled=False):  # as fast here, and cuDNN compiles these filters for 14 s first
                y = net(x)[:2]
            parts.append([v[:len(some)].cpu().numpy() for v in y])
        return [np.concatenate(p) for p in zip(*parts)]

    @torch.inference_mode()
    def __call__(self, crops):
        if not crops:
            return []
        boxes, scores = self.run(self.palm, [self.cut(c, (.5, .5, 1, 0), PALM) for c in crops])
        scores = 1 / (1 + np.exp(-scores[..., 0].clip(-100, 100)))
        jobs = [(i, turned(p)) for i in range(len(crops)) for p in palms(boxes[i], scores[i], self.centres)]
        found = [[] for _ in crops]
        if jobs:
            points, there = self.run(self.hand, [self.cut(crops[i], r, HAND) for i, r in jobs])
            for (i, (x, y, side, a)), p, ok in zip(jobs, points, there[:, 0]):
                if ok >= PRESENCE:
                    p = p.reshape(21, 3)[:, :2] / HAND - .5
                    found[i].append(p @ [[cos(a), sin(a)], [-sin(a), cos(a)]] * side + (x, y))
        return found

    @staticmethod
    def cut(crop, square, size):
        """A turned square of the crop, scaled to size x size."""
        x, y, side, a = square
        s = side * len(crop) / size  # crop pixels per output pixel
        m = np.array([[s * cos(a), -s * sin(a), 0], [s * sin(a), s * cos(a), 0]])
        m[:, 2] = np.array([x, y]) * len(crop) - m[:, :2] @ [size / 2, size / 2]
        return cv2.warpAffine(crop, m, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

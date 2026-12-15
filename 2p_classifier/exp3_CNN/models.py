"""Off-the-shelf CNNs with a 1-logit classification layer (SST = positive). Each model exposes embed(x) -> (B, d)
and head (nn.Linear(d, 1)), so a cell's logit is head(mean embedding) and the classifier axis is head.weight.

Input x: (B, C, 256) windows from utils/signal_windows.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


class _Classifier(nn.Module):
    head: nn.Linear

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x)).squeeze(-1)


# ------------------------------------------------------------------------------
# 1D ResNet (Wang, Yan & Oates 2017)
# ------------------------------------------------------------------------------

class ResBlock1d(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        layers = []
        for i, k in enumerate((8, 5, 3)):
            layers += [nn.Conv1d(cin if i == 0 else cout, cout, k, padding="same", bias=False), nn.BatchNorm1d(cout)]
            if i < 2:
                layers.append(nn.ReLU())
        self.body = nn.Sequential(*layers)
        self.short = nn.Sequential(nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout)) if cin != cout \
            else nn.BatchNorm1d(cout)

    def forward(self, x):
        return torch.relu(self.body(x) + self.short(x))


class ResNet1D(_Classifier):
    def __init__(self, cin: int, widths=(64, 128, 128)):
        super().__init__()
        blocks, c = [], cin
        for w in widths:
            blocks.append(ResBlock1d(c, w))
            c = w
        self.blocks = nn.Sequential(*blocks)
        self.dim = c
        self.head = nn.Linear(c, 1)

    def embed(self, x):
        return self.blocks(x).mean(-1)


# ------------------------------------------------------------------------------
# InceptionTime, one network (Ismail Fawaz et al. 2020)
# ------------------------------------------------------------------------------

class InceptionModule(nn.Module):
    def __init__(self, cin: int, nf: int = 32, kernels=(39, 19, 9), bottleneck: int = 32):
        super().__init__()
        self.bottleneck = nn.Conv1d(cin, bottleneck, 1, bias=False) if cin > 1 else nn.Identity()
        cb = bottleneck if cin > 1 else cin
        self.convs = nn.ModuleList([nn.Conv1d(cb, nf, k, padding=k // 2, bias=False) for k in kernels])
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(cin, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(nf * (len(kernels) + 1))

    def forward(self, x):
        b = self.bottleneck(x)
        return torch.relu(self.bn(torch.cat([c(b) for c in self.convs] + [self.pool(x)], 1)))


class InceptionTime(_Classifier):
    def __init__(self, cin: int, nf: int = 32, depth: int = 6, kernels=(39, 19, 9)):
        super().__init__()
        self.mods = nn.ModuleList()
        self.shorts = nn.ModuleList()
        c, res_c = cin, cin
        for d in range(depth):
            self.mods.append(InceptionModule(c, nf, kernels))
            c = nf * 4
            if d % 3 == 2:
                self.shorts.append(nn.Sequential(nn.Conv1d(res_c, c, 1, bias=False), nn.BatchNorm1d(c)))
                res_c = c
        self.dim = c
        self.head = nn.Linear(c, 1)

    def embed(self, x):
        res = x
        for d, m in enumerate(self.mods):
            x = m(x)
            if d % 3 == 2:
                x = torch.relu(x + self.shorts[d // 3](res))
                res = x
        return x.mean(-1)


# ------------------------------------------------------------------------------
# ResNet-18 on log-spectrograms (3 channels as RGB)
# ------------------------------------------------------------------------------

class ResNet18Spec(_Classifier):
    """torchvision ResNet-18 on log-power STFTs of 3 input channels (stacked as the 3 colour channels).

    STFT: 32-frame Hann window (2 s), hop 4 -> 17 frequency bins (0 - 7.75 Hz) x 65 time bins, log power,
    standardized per sample and channel. The first layers are changed to keep the small image (stride-1 first
    convolution, no max pooling). pretrained=True: ImageNet weights, only layer4 and the head are trained.
    """

    def __init__(self, pretrained: bool):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=weights)
        m.conv1.stride = (1, 1)
        m.maxpool = nn.Identity()
        m.fc = nn.Identity()
        self.backbone = m
        self.pretrained = pretrained
        if pretrained:
            for name, p in m.named_parameters():
                p.requires_grad = name.startswith("layer4")
        self.dim = 512
        self.head = nn.Linear(512, 1)
        self.register_buffer("window", torch.hann_window(32), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.pretrained and mode:                     # frozen layers keep their ImageNet batch-norm statistics
            for name, mod in self.backbone.named_children():
                if name != "layer4":
                    mod.eval()
        return self

    def spectrogram(self, x):
        B, C, T = x.shape
        s = torch.stft(x.reshape(B * C, T), n_fft=32, hop_length=4, window=self.window, return_complex=True)
        s = torch.log(s.abs() ** 2 + 1e-6).reshape(B, C, s.shape[-2], s.shape[-1])
        return (s - s.mean((2, 3), keepdim=True)) / (s.std((2, 3), keepdim=True) + 1e-6)

    def embed(self, x):
        return self.backbone(self.spectrogram(x))


def make_model(name: str, cin: int, kernels=None) -> _Classifier:
    if name == "resnet1d":
        return ResNet1D(cin)
    if name == "inception":
        return InceptionTime(cin) if kernels is None else InceptionTime(cin, kernels=tuple(kernels))
    if name == "resnet18_spec_pretrained":
        assert cin == 3
        return ResNet18Spec(pretrained=True)
    if name == "resnet18_spec_scratch":
        assert cin == 3
        return ResNet18Spec(pretrained=False)
    raise ValueError(name)

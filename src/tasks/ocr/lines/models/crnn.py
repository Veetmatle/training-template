import torch
from torch import Tensor, nn

from tasks.ocr.lines.models.base import Recognizer, content_columns, mask_padding


def convolution(
    inputs: int, outputs: int, kernel: tuple[int, int] = (3, 3), padding: int = 1
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=padding, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
    )


def reorder(frames: Tensor, order: Tensor) -> Tensor:
    return frames.gather(1, order[:, :, None].expand_as(frames))


class BidirectionalLstm(nn.Module):
    def __init__(self, inputs: int, hidden: int, layers: int) -> None:
        super().__init__()
        sizes = [inputs] + [2 * hidden] * (layers - 1)
        self.ahead = nn.ModuleList(nn.LSTM(size, hidden, batch_first=True) for size in sizes)
        self.behind = nn.ModuleList(nn.LSTM(size, hidden, batch_first=True) for size in sizes)

    def forward(self, frames: Tensor, lengths: Tensor) -> Tensor:
        positions = torch.arange(frames.shape[1], device=frames.device).expand(frames.shape[:2])
        ends = lengths[:, None]
        mirrored = torch.where(positions < ends, ends - 1 - positions, positions)
        for ahead, behind in zip(self.ahead, self.behind, strict=True):
            backwards = reorder(behind(reorder(frames, mirrored))[0], mirrored)
            frames = torch.cat((ahead(frames)[0], backwards), dim=-1)
        return frames


class Crnn(Recognizer):
    def __init__(self, classes: int, height: int, channels: int, hidden: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                convolution(3, channels),
                nn.MaxPool2d(2),
                convolution(channels, 2 * channels),
                nn.MaxPool2d(2),
                convolution(2 * channels, 4 * channels),
                convolution(4 * channels, 4 * channels),
                nn.MaxPool2d((2, 1)),
                convolution(4 * channels, 8 * channels),
                convolution(8 * channels, 8 * channels),
                nn.MaxPool2d((2, 1)),
                convolution(8 * channels, 8 * channels, kernel=(height // 16, 1), padding=0),
            ]
        )
        self.sequence = BidirectionalLstm(8 * channels, hidden, layers=2)
        self.classifier = nn.Linear(2 * hidden, classes)

    def logits(self, images: Tensor, widths: Tensor) -> Tensor:
        features = images
        for layer in self.layers:
            features = mask_padding(layer(features), widths, images.shape[-1])
        frames = features.squeeze(2).transpose(1, 2)
        lengths = content_columns(widths, frames.shape[1], images.shape[-1]).sum(dim=1)
        return self.classifier(self.sequence(frames, lengths))

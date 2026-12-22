from collections.abc import Sequence
from typing import Self

import torch
from torch import Tensor, nn
from transformers import AutoImageProcessor, AutoModelForTextRecognition, PreTrainedModel

from tasks.hub import split_revision
from tasks.ocr.lines.charset import BLANK, Charset
from tasks.ocr.lines.models.base import Recognizer


def transplant_output(layer: nn.Linear, characters: Sequence[str], charset: Charset) -> nn.Linear:
    pretrained = {character: index for index, character in enumerate(characters) if index != BLANK}
    kept = [(BLANK, BLANK)] + [
        (index, pretrained[character])
        for character, index in charset.indices.items()
        if character in pretrained
    ]
    targets, sources = (list(indices) for indices in zip(*kept, strict=True))
    output = nn.Linear(layer.in_features, charset.classes)
    with torch.no_grad():
        output.weight[targets] = layer.weight[sources]
        output.bias[targets] = layer.bias[sources]
    return output


class PpOcr(Recognizer):
    def __init__(
        self,
        network: PreTrainedModel,
        characters: Sequence[str],
        charset: Charset,
        frozen_batch_norm: bool,
    ) -> None:
        super().__init__()
        head = network.get_submodule("head")
        if not hasattr(head, "encoder"):
            raise ValueError(
                f"{type(network).__name__} has no SVTR encoder head; "
                "use a PP-OCRv5 recogniser or PP-OCRv6 small"
            )
        output = head.get_submodule("head")
        if not isinstance(output, nn.Linear) or output.out_features != len(characters):
            raise ValueError(
                f"the checkpoint lists {len(characters)} characters but its output layer differs; "
                "use a checkpoint whose preprocessor_config.json matches its weights"
            )
        head.add_module("head", transplant_output(output, characters, charset))
        self.backbone = network.get_submodule("model")
        self.encoder = head.get_submodule("encoder")
        self.classifier = head.get_submodule("head")
        self.frozen_batch_norm = frozen_batch_norm

    def logits(self, images: Tensor, widths: Tensor) -> Tensor:
        features = self.backbone(pixel_values=images.flip(1)).last_hidden_state
        return self.classifier(self.encoder(features).last_hidden_state)

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        if self.frozen_batch_norm:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self


def load_ppocr(checkpoint: str, charset: Charset, frozen_batch_norm: bool) -> PpOcr:
    name, revision = split_revision(checkpoint)
    network = AutoModelForTextRecognition.from_pretrained(
        name, revision=revision, dtype=torch.float32
    )
    characters = AutoImageProcessor.from_pretrained(name, revision=revision).character_list
    return PpOcr(network, characters, charset, frozen_batch_norm).train()

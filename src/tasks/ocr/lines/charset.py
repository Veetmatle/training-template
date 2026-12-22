import math
import string
from itertools import pairwise

import torch
from torch import Tensor

from tasks.ocr import POLISH_DIACRITICS

BLANK = 0
DEFAULT_CHARSET = (
    string.digits
    + string.ascii_letters
    + string.punctuation
    + " "
    + POLISH_DIACRITICS
    + "àáâãäåæçčďđèéêëěìíîïğıĺľňñòôõöøőœŕřßşșšťțùúûůüűýÿž"
    + "ÀÁÂÃÄÅÆÇČĎĐÈÉÊËĚÌÍÎÏĞİĹĽŇÑÒÔÕÖØŐŒŔŘŞȘŠŤȚÙÚÛŮÜŰÝŸŽ"
    + "„“”«»—…•·§€£°№±÷µ½¼¾²³©®™‰→"
    + "\N{SINGLE LOW-9 QUOTATION MARK}\N{LEFT SINGLE QUOTATION MARK}"
    + "\N{RIGHT SINGLE QUOTATION MARK}\N{SINGLE LEFT-POINTING ANGLE QUOTATION MARK}"
    + "\N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK}\N{EN DASH}\N{MULTIPLICATION SIGN}"
)


class Charset:
    def __init__(self, characters: str) -> None:
        self.characters = characters
        self.indices = {character: index for index, character in enumerate(characters, BLANK + 1)}

    @property
    def classes(self) -> int:
        return len(self.characters) + 1

    def unknown(self, text: str) -> set[str]:
        return set(text) - self.indices.keys()

    def encode(self, text: str) -> list[int]:
        return [self.indices[character] for character in text if character in self.indices]

    def decode(self, logits: Tensor, lengths: Tensor) -> list[str]:
        paths = logits.argmax(dim=-1).cpu()
        return [
            "".join(
                self.characters[index - 1]
                for index in path[:length].unique_consecutive().tolist()
                if index != BLANK
            )
            for path, length in zip(paths, lengths.tolist(), strict=True)
        ]

    def read(self, logits: Tensor, lengths: Tensor) -> list[tuple[str, float]]:
        best = logits.float().log_softmax(dim=-1).amax(dim=-1)
        padding = torch.arange(best.shape[1], device=best.device) >= lengths[:, None]
        totals = best.masked_fill(padding, 0).sum(dim=1).tolist()
        return [
            (text, math.exp(total / max(len(text), 1)))
            for text, total in zip(self.decode(logits, lengths), totals, strict=True)
        ]


def ctc_frames_needed(text: str) -> int:
    return len(text) + sum(left == right for left, right in pairwise(text))

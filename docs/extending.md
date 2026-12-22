# Add your own model or task

The engine in `src/trainkit/` never changes. You write what is specific to your problem, and training,
resume, reports, comparisons and sweeps work with it.

## A new model for an existing task

This adds a small convolutional reader to `ocr_lines`. Create `src/tasks/ocr/lines/models/plain.py`:

```python
from torch import Tensor, nn

from tasks.ocr.lines.models.base import Recognizer


class Plain(Recognizer):
    def __init__(self, classes: int, channels: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, channels, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(channels, 2 * channels, 5, stride=2, padding=2),
            nn.GELU(),
        )
        self.classifier = nn.Conv1d(2 * channels, classes, 5, padding=2)

    def logits(self, images: Tensor, widths: Tensor) -> Tensor:
        return self.classifier(self.features(images).amax(dim=2)).transpose(1, 2)
```

Describe its settings in `src/tasks/ocr/lines/config.py`, next to `CrnnConfig`:

```python
class PlainConfig(Config):
    name: Literal["plain"] = "plain"
    channels: int = 64

    stride: ClassVar[int] = 4
    padded_width: ClassVar[int] = 0

    def build(self, charset: Charset, height: int) -> Recognizer:
        from tasks.ocr.lines.models.plain import Plain

        return Plain(charset.classes, self.channels)
```

Add `PlainConfig` to the types of `model` in `OcrLinesConfig`. That is all. Now see how it does against
CRNN, three trainings each:

```sh
uv run trainkit check configs/demo/ocr_lines.yaml task.model.name=plain
uv run trainkit sweep configs/demo/ocr_lines.yaml task.model.name=crnn,plain --seeds 3
```

Often you need no code, only another `task.model.checkpoint`: `classification` takes any timm model,
`embedding` any Sentence Transformers model and `detection` any D-FINE, RT-DETR or RT-DETRv2 model from
Hugging Face. Other detectors go into `src/tasks/detection/model.py`.

## A new task

This one finds how many degrees a scan is rotated. A record in `records.jsonl` looks like this:

```text
{"id": "1", "group": "doc-1", "image": "1.png", "angle": -2.5}
```

Create `src/tasks/skew/__init__.py` (empty) and `src/tasks/skew/config.py`:

```python
from typing import Any, ClassVar, Literal

from tasks.vision import ImageRecord
from trainkit.contract import Task, TaskConfig
from trainkit.records import Record


class SkewRecord(ImageRecord):
    angle: float


class SkewConfig(TaskConfig):
    record_type: ClassVar[type[Record]] = SkewRecord
    name: Literal["skew"] = "skew"
    size: int = 96

    def build(self) -> Task[Any, Any, Any]:
        from tasks.skew.task import SkewTask

        return SkewTask(self)
```

Then `src/tasks/skew/task.py`:

```python
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import torch
from torch import Tensor, nn
from torchvision.transforms.v2.functional import pil_to_tensor

from tasks.skew.config import SkewConfig, SkewRecord
from tasks.vision import RecordSamples
from trainkit.contract import Evaluator, Gather, Loss, Mistake, Objective, Task
from trainkit.export import ONNX_FILE, export_onnx
from trainkit.records import Split

type Sample = tuple[Tensor, float]


@dataclass(frozen=True, slots=True)
class Batch:
    images: Tensor
    angles: Tensor


class SkewEvaluator(Evaluator[nn.Module, Batch]):
    def __init__(self) -> None:
        self.rows: list[tuple[float, float]] = []

    def update(self, model: nn.Module, batch: Batch) -> None:
        found = model(batch.images).squeeze(1).tolist()
        self.rows += zip(batch.angles.tolist(), found, strict=True)

    def compute(self, gather: Gather) -> dict[str, float]:
        rows = gather(self.rows)
        return {"degrees_off": fmean(abs(found - angle) for angle, found in rows)}

    def mistakes(self) -> list[Mistake]:
        return [Mistake(abs(found - angle), angle, found) for angle, found in self.rows]


class SkewTask(Task[Sample, Batch, nn.Module]):
    objective = Objective("degrees_off", maximize=False, memorized=0.5)

    def __init__(self, config: SkewConfig) -> None:
        self.config = config

    def build_model(self) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(6),
            nn.Flatten(),
            nn.Linear(64 * 36, 1),
        )

    def samples(self, split: Split) -> RecordSamples[SkewRecord, Sample]:
        return RecordSamples(self.config.data.load(SkewRecord, split), self.sample)

    def sample(self, record: SkewRecord) -> Sample:
        size = (self.config.size, self.config.size)
        image = record.picture(self.config.data.root).convert("L").resize(size)
        return pil_to_tensor(image) / 255, record.angle

    def collate(self, samples: Sequence[Sample]) -> Batch:
        images, angles = zip(*samples, strict=True)
        return Batch(torch.stack(images), torch.tensor(angles))

    def loss(self, model: nn.Module, batch: Batch) -> Loss:
        errors = model(batch.images).squeeze(1) - batch.angles
        return Loss(errors.square().sum(), len(errors))

    def evaluator(self) -> SkewEvaluator:
        return SkewEvaluator()

    def export(self, model: nn.Module, directory: Path) -> None:
        example = torch.rand(2, 1, self.config.size, self.config.size)
        path = directory / ONNX_FILE
        export_onnx(model, (example,), path, ["images"], ["angles"], [{0: "batch"}])
```

Register it in `src/tasks/__init__.py` by adding `SkewConfig` to `AnyTaskConfig`, and describe the
experiment in `configs/skew.yaml`:

```yaml
name: skew
task:
  name: skew
  data:
    root: data/skew
optimizer:
  lr: 1.0e-3
loop:
  steps: 400
  evaluate_every: 100
```

`trainkit check configs/skew.yaml` tells you whether the data is sound and the model can learn. After
that `train`, `resume`, `sweep`, `evaluate`, `compare` and `export` work. `predict` and `demo` need the
two methods listed first below.

## What the engine expects

- `Loss(summed, count)` is a sum over the batch and what it was summed over. The engine divides, so
  results do not depend on gradient accumulation or on the number of GPUs.
- `Objective.memorized` is the score `check` must reach on eight samples to call the model able to learn.
- `Evaluator` keeps rows in `update` and turns them into metrics in `compute`, where `gather` joins the
  rows of all GPUs. `mistakes` returns one entry per sample, in order, and feeds the reports.

These methods are optional:

| Method | What it adds |
| --- | --- |
| `unlabelled` and `predict` | the `predict` and `demo` commands; `predict` returns a `Prediction` with the fields of a record and, if known, a confidence |
| `Evaluator.tallies` | errors and their total for each sample, when `compare` should judge a ratio such as CER instead of the mean error |
| `lengths` | batches of similar length, and a memory test on the longest ones |
| `problems` | your own data checks in `check` |
| `lr_scale` | a lower learning rate for chosen parameters, such as a pretrained backbone |
| `TaskConfig.output_fields` | names the settings that fix the order of outputs, so weights with another order are refused |

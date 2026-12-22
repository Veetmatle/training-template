import json
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor, nn

ONNX_FILE = "model.onnx"
METADATA_FILE = "model.json"
TOLERANCE = 1e-3

type Align = Callable[[Sequence[Tensor], Sequence[Tensor]], Sequence[Tensor]]


class OnnxModel(nn.Module):
    def __init__(self, path: Path) -> None:
        import onnxruntime

        super().__init__()
        self.session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.seconds: list[float] = []

    def forward(self, *inputs: Tensor) -> Tensor | tuple[Tensor, ...]:
        names = [node.name for node in self.session.get_inputs()]
        answers = []
        for sample in zip(*(tensor.split(1) for tensor in inputs), strict=True):
            feeds = {name: tensor.numpy() for name, tensor in zip(names, sample, strict=True)}
            started = time.perf_counter()
            answers.append(self.session.run(None, feeds))
            self.seconds.append(time.perf_counter() - started)
        outputs = tuple(
            torch.cat([torch.from_numpy(part) for part in parts])
            for parts in zip(*answers, strict=True)
        )
        return outputs[0] if len(outputs) == 1 else outputs


def export_onnx(
    model: nn.Module,
    inputs: tuple[Tensor, ...],
    path: Path,
    input_names: Sequence[str],
    output_names: Sequence[str],
    dynamic_shapes: Sequence[Mapping[int, str]],
    align: Align | None = None,
) -> None:
    for name, tensor, axes in zip(input_names, inputs, dynamic_shapes, strict=True):
        if any(tensor.shape[axis] < 2 for axis in axes):
            raise ValueError(
                f"example input {name!r} has shape {tuple(tensor.shape)}; give it at least 2 "
                "on every dynamic axis, because torch.export can freeze sizes 0 and 1"
            )
    reference = deepcopy(model).cpu().eval()
    inputs = tuple(tensor.cpu() for tensor in inputs)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        deepcopy(reference),
        inputs,
        path,
        input_names=list(input_names),
        output_names=list(output_names),
        dynamic_shapes=tuple(dict(axes) for axes in dynamic_shapes),
        verbose=False,
    )
    verify_onnx(reference, inputs, path, dynamic_shapes, align)


def write_metadata(directory: Path, metadata: Mapping[str, object]) -> None:
    text = json.dumps(metadata, ensure_ascii=False, indent=2)
    (directory / METADATA_FILE).write_text(text, encoding="utf-8")


def verify_onnx(
    model: nn.Module,
    inputs: tuple[Tensor, ...],
    path: Path,
    dynamic_shapes: Sequence[Mapping[int, str]],
    align: Align | None,
) -> None:
    import onnxruntime

    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    feeds = {}
    for node, tensor, axes in zip(session.get_inputs(), inputs, dynamic_shapes, strict=True):
        for axis, name in axes.items():
            if isinstance(node.shape[axis], int):
                raise RuntimeError(
                    f"ONNX export froze axis {name!r} of input {node.name!r} to "
                    f"{node.shape[axis]}: the forward pass turns this size into a Python constant"
                )
        feeds[node.name] = tensor.numpy()
    with torch.inference_mode():
        output = model(*inputs)
    expected = (output,) if isinstance(output, Tensor) else output
    actual = [torch.from_numpy(found) for found in session.run(None, feeds)]
    if align:
        actual = align(expected, actual)
    for node, found, wanted in zip(session.get_outputs(), actual, expected, strict=True):
        tolerance = TOLERANCE if wanted.is_floating_point() else 0.0
        try:
            torch.testing.assert_close(found, wanted, rtol=tolerance, atol=tolerance)
        except AssertionError as error:
            raise RuntimeError(
                f"ONNX output {node.name!r} differs from PyTorch: {error}"
            ) from error

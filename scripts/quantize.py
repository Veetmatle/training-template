import argparse
import logging
import random
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from dataset_import import run

from tasks import AnyRunConfig
from tasks.vision import ImageRecord
from trainkit.checkpoint import RUNS, config_path
from trainkit.compare import aligned
from trainkit.config import RunConfig, load_config
from trainkit.contract import Task
from trainkit.evaluate import Score, evaluate, load_target, score_rows
from trainkit.export import ONNX_FILE, OnnxModel
from trainkit.records import Split
from trainkit.runtime import described
from trainkit.sampling import evaluation_loader

FORMATS = ("fp16", "int8", "int4")
CALIBRATION_SAMPLES = 100
OTHER_EXPORTS = {
    "embedding": "embedding exports a Sentence Transformers folder, not one ONNX file: quantise "
    "it with sentence_transformers.export_dynamic_quantized_onnx_model, which needs "
    "sentence-transformers[onnx]",
    "ocr_pages": "ocr_pages exports no ONNX file: a vlm export is a Transformers model folder, "
    "quantise it when you load it, with `quantization_config` in from_pretrained",
}


def to_fp16(source: Path, destination: Path) -> None:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    onnx.save(convert_float_to_float16(onnx.load(source), keep_io_types=True), destination)


def calibration_batches(task: Task[Any, Any, Any], config: RunConfig[Any]) -> list[Any]:
    data = config.task.data
    records = cast(list[ImageRecord], data.load(config.task.record_type, Split.TRAIN))
    count = min(CALIBRATION_SAMPLES, len(records))
    chosen = random.Random(config.seed).sample(records, count)
    samples = task.unlabelled([(data.root / record.image).absolute() for record in chosen])
    return [task.collate([samples[index]]) for index in range(len(samples))]


def to_int8(source: Path, destination: Path, batches: Sequence[Any]) -> None:
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )

    class Calibration(CalibrationDataReader):
        def __init__(self, names: Sequence[str]) -> None:
            self.feeds = (
                {name: getattr(batch, name).numpy() for name in names} for batch in batches
            )

        def get_next(self) -> Any:
            return next(self.feeds, None)

    with tempfile.TemporaryDirectory() as temporary:
        prepared = Path(temporary) / ONNX_FILE
        quant_pre_process(
            source,
            prepared,
            skip_symbolic_shape=True,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            external_data_location=f"{ONNX_FILE}.data",
        )
        graph = onnx.load(prepared).graph
        grouped_convolutions = [
            node.name
            for node in graph.node
            if node.op_type == "Conv"
            and any(field.name == "group" and field.i > 1 for field in node.attribute)
        ]
        quantize_static(
            prepared,
            destination,
            Calibration([value.name for value in graph.input]),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv", "MatMul", "Gemm"],
            nodes_to_exclude=grouped_convolutions,
            per_channel=True,
            reduce_range=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            extra_options={"MatMulConstBOnly": True},
        )


def to_int4(source: Path, destination: Path) -> None:
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    from onnxruntime.quantization.onnx_model import ONNXModel

    quantizer = MatMulNBitsQuantizer(onnx.load(source), bits=4, block_size=32, is_symmetric=True)
    quantizer.process()
    cast(ONNXModel, quantizer.model).save_model_to_file(str(destination))


def convert(
    kind: str, source: Path, destination: Path, task: Task[Any, Any, Any], config: RunConfig[Any]
) -> None:
    match kind:
        case "fp16":
            to_fp16(source, destination)
        case "int8":
            to_int8(source, destination, calibration_batches(task, config))
        case "int4":
            to_int4(source, destination)


def score(task: Task[Any, Any, Any], path: Path, batches: Iterable[Any]) -> Score:
    model = OnnxModel(path)
    metrics, _ = evaluate(task, model, batches, torch.device("cpu"), "fp32")
    timed = model.seconds[1:] or model.seconds
    return Score(task.objective, metrics, 0, len(timed) / sum(timed), {}, {})


def table(scores: Mapping[Path, Score], sizes: Mapping[str, int]) -> list[list[str]]:
    header, *rows = score_rows(scores)
    return [
        [header[0], "MB", *header[1:-2], header[-1]],
        *([row[0], f"{sizes[row[0]] / 1e6:.1f}", *row[1:-2], row[-1]] for row in rows),
    ]


def quantize(arguments: argparse.Namespace) -> None:
    target = arguments.target
    config = load_config(config_path(target), arguments.overrides, AnyRunConfig)
    if other := OTHER_EXPORTS.get(config.task.name):
        raise ValueError(other)
    directory = (target if target.is_dir() else RUNS / config.name) / "export"
    task, model = load_target(config, target, torch.device("cpu"))
    task.export(model.eval(), directory)
    batches = evaluation_loader(task, Split.VAL, config)
    original = directory / ONNX_FILE
    versions = {"original": original} | {
        kind: directory / f"model.{kind}.onnx" for kind in arguments.to
    }
    scores, sizes, failures = {}, {}, {}
    for label, path in versions.items():
        try:
            if path != original:
                convert(label, original, path, task, config)
            scores[Path(label)] = score(task, path, batches)
            sizes[label] = sum(file.stat().st_size for file in directory.glob(f"{path.name}*"))
        except Exception as error:
            if path == original:
                raise
            path.unlink(missing_ok=True)
            failures[label] = described(error)
    print(*aligned(table(scores, sizes)), sep="\n")
    print(f"files are in {directory}; samples/s is the model alone, one image at a time, here")
    for label, reason in failures.items():
        print(f"failed  {label}: {reason}")
    if failures:
        raise SystemExit(1)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(
        description="write smaller versions of a run's ONNX export next to it and score each one "
        "on the validation split, so you can see whether the smaller model still works"
    )
    parser.add_argument("target", type=Path, help="run directory or YAML config")
    parser.add_argument(
        "overrides", nargs="*", metavar="key=value", help="settings, as for trainkit evaluate"
    )
    parser.add_argument(
        "--to",
        nargs="+",
        choices=FORMATS,
        default=FORMATS,
        help="int8 is calibrated on training images; int4 shrinks only MatMul weights, "
        "so it suits transformers (default: all)",
    )
    try:
        run(parser, quantize)
    except ModuleNotFoundError as error:
        parser.error(f"{error}: run `uv sync --all-extras`")


if __name__ == "__main__":
    main()

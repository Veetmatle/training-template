from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    GenerationConfig,
    LightOnOcrConfig,
    LightOnOcrProcessor,
    PreTrainedConfig,
    PreTrainedModel,
    ProcessorMixin,
)

from tasks.hub import split_revision
from tasks.ocr.pages.config import VlmConfig
from tasks.ocr.pages.data import Page, PageBatch
from tasks.ocr.pages.task import PagesTask
from tasks.ocr.records import TranscribedRecord
from trainkit.contract import Loss
from trainkit.records import DataConfig, Split
from trainkit.runtime import checkpointed

LIGHTON_PUBLISHED_AS_MISTRAL3 = "LightOnOCRForConditionalGeneration"
SEQUENCE_INPUTS = ("input_ids", "attention_mask", "mm_token_type_ids")
IGNORED_LABEL = -100


@dataclass(frozen=True, slots=True)
class VlmBatch(PageBatch):
    images: dict[str, Tensor]
    prompt: dict[str, Tensor]
    training: dict[str, Tensor]
    learned_tokens: int


def load_config_and_processor(checkpoint: str) -> tuple[PreTrainedConfig, ProcessorMixin]:
    name, revision = split_revision(checkpoint)
    config = AutoConfig.from_pretrained(name, revision=revision)
    if LIGHTON_PUBLISHED_AS_MISTRAL3 not in (config.architectures or []):
        return config, AutoProcessor.from_pretrained(name, revision=revision)
    revision = revision or "main"
    return (
        LightOnOcrConfig.from_pretrained(name, revision=revision),
        LightOnOcrProcessor.from_pretrained(name, revision=revision, fix_mistral_regex=False),
    )


def load_vlm(checkpoint: str, config: PreTrainedConfig) -> PreTrainedModel:
    name, revision = split_revision(checkpoint)
    loaded = AutoModelForImageTextToText.from_pretrained(
        name, revision=revision, config=config, dtype=torch.float32, output_loading_info=True
    )
    model, loading = cast("tuple[PreTrainedModel, dict[str, set[Any]]]", loaded)
    mismatched = (name for name, *_ in loading["mismatched_keys"])
    if unloaded := sorted({*loading["missing_keys"], *mismatched}):
        raise ValueError(
            f"{checkpoint} lacks {len(unloaded)} weights of {type(model).__name__}, such as "
            f"{unloaded[0]}: use a checkpoint that transformers supports natively"
        )
    return model


def greedy_decoding(
    configured_stops: int | list[int] | None, end: int, padding: int, max_new_tokens: int
) -> GenerationConfig:
    stops = configured_stops if isinstance(configured_stops, list) else [configured_stops]
    return GenerationConfig(
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=sorted({end, *(stop for stop in stops if stop is not None)}),
        pad_token_id=padding,
    )


def linear_layers(model: PreTrainedModel, include_vision: bool) -> list[str]:
    scope = set((model if include_vision else model.get_decoder()).modules())
    output = model.get_output_embeddings()
    return [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and module in scope and module is not output
    ]


def append_targets(
    prompt: Mapping[str, Tensor], targets: Sequence[Tensor], padding: int
) -> dict[str, Tensor]:
    present = prompt["attention_mask"].bool()
    columns = {**prompt, "labels": torch.full_like(prompt["input_ids"], IGNORED_LABEL)}
    continuations = {
        "input_ids": (targets, padding),
        "attention_mask": ([torch.ones_like(target) for target in targets], 0),
        "mm_token_type_ids": ([torch.zeros_like(target) for target in targets], 0),
        "labels": (targets, IGNORED_LABEL),
    }
    sequences = {}
    for name, values in columns.items():
        appended, fill = continuations[name]
        rows = [
            torch.cat((row[kept], extra))
            for row, kept, extra in zip(values, present, appended, strict=True)
        ]
        sequences[name] = pad_sequence(rows, batch_first=True, padding_value=fill)
    return sequences


class VlmPagesTask(PagesTask[VlmBatch, Any]):
    halve_frozen = True

    def __init__(self, data: DataConfig, config: VlmConfig) -> None:
        super().__init__(data)
        self.config = config
        self.checkpoint_config, self.processor = load_config_and_processor(config.checkpoint)
        content = [{"type": "image"}]
        if config.instruction:
            content.append({"type": "text", "text": config.instruction})
        question: list[dict[str, Any]] = [{"role": "user", "content": content}]
        self.prompt_text = self.processor.apply_chat_template(
            question, add_generation_prompt=True, tokenize=False
        )

    def build_model(self) -> Any:
        model = load_vlm(self.config.checkpoint, self.checkpoint_config)
        tokenizer = self.processor.tokenizer
        model.generation_config = greedy_decoding(
            model.generation_config.eos_token_id,
            tokenizer.eos_token_id,
            tokenizer.pad_token_id,
            self.config.max_target_tokens,
        )
        if self.config.gradient_checkpointing:
            model._set_gradient_checkpointing(gradient_checkpointing_func=checkpointed)
        lora = self.config.lora
        if lora is None:
            return model
        adapters = LoraConfig(
            r=lora.rank,
            lora_alpha=lora.alpha,
            target_modules=linear_layers(model, lora.vision),
        )
        return get_peft_model(model, adapters)

    def page(self, record: TranscribedRecord) -> Page:
        page = super().page(record)
        page.image.thumbnail((self.config.max_image_side, self.config.max_image_side))
        return page

    def token_ids(self, text: str) -> list[int]:
        return self.processor.tokenizer(text, add_special_tokens=False)["input_ids"]

    def target(self, text: str) -> Tensor:
        ids = [*self.token_ids(text), self.processor.tokenizer.eos_token_id]
        return torch.tensor(ids[: self.config.max_target_tokens])

    def collate(self, samples: Sequence[Page]) -> VlmBatch:
        encoded = dict(
            self.processor(
                images=[page.image for page in samples],
                text=[self.prompt_text] * len(samples),
                add_special_tokens=False,
                padding=True,
                padding_side="left",
                return_tensors="pt",
            )
        )
        prompt = {name: encoded.pop(name) for name in SEQUENCE_INPUTS if name in encoded}
        targets = [self.target(page.text) for page in samples]
        training = append_targets(prompt, targets, self.processor.tokenizer.pad_token_id)
        return VlmBatch(
            texts=tuple(page.text for page in samples),
            sources=tuple(page.source for page in samples),
            groups=tuple(page.group for page in samples),
            images=encoded,
            prompt=prompt,
            training=training,
            learned_tokens=sum(map(len, targets)),
        )

    def loss(self, model: Any, batch: VlmBatch) -> Loss:
        output = model(**batch.images, **batch.training, use_cache=False)
        return Loss(output.loss * batch.learned_tokens, batch.learned_tokens)

    def read(self, model: Any, batch: VlmBatch) -> list[str]:
        generated = model.generate(**batch.images, **batch.prompt)
        continuations = generated[:, batch.prompt["input_ids"].shape[1] :]
        return self.processor.batch_decode(continuations, skip_special_tokens=True)

    def problems(self, split: Split) -> Iterator[str]:
        yield from super().problems(split)
        limit = self.config.max_target_tokens
        cut = [
            record.id for record in self.records(split) if len(self.token_ids(record.text)) >= limit
        ]
        if cut:
            yield (
                f"{split}: {len(cut)} transcriptions do not fit in {limit} tokens and are cut, "
                f"for example {cut[0]!r}; raise `max_target_tokens` or split the pages"
            )

    def export(self, model: Any, directory: Path) -> None:
        merged = deepcopy(model).merge_and_unload() if isinstance(model, PeftModel) else model
        merged.save_pretrained(directory)
        self.processor.save_pretrained(directory)

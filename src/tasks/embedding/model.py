from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import SentenceTransformer
from torch import Tensor

from tasks.embedding.config import EncoderConfig
from tasks.hub import split_revision
from trainkit.runtime import checkpointed

RELOAD_TOLERANCE = 1e-4

type Features = dict[str, Any]


def load_encoder(config: EncoderConfig) -> SentenceTransformer:
    name, revision = split_revision(config.checkpoint)
    model = SentenceTransformer(
        name, revision=revision, device="cpu", model_kwargs={"dtype": torch.float32}
    )
    model.prompts["query"] = _prompt(model, config.query_prompt, ("query",))
    model.prompts["document"] = _prompt(
        model, config.document_prompt, ("document", "passage", "corpus")
    )
    model.similarity_fn_name = "cosine"
    if config.max_length:
        model.max_seq_length = config.max_length
    return model


def _prompt(model: SentenceTransformer, configured: str | None, names: Sequence[str]) -> str:
    if configured is not None:
        return configured
    saved = (model.prompts.get(name) for name in (*names, model.default_prompt_name) if name)
    return next(filter(None, saved), "")


def embed(
    model: SentenceTransformer, chunks: Sequence[Features], recompute: bool = False
) -> Tensor:
    if recompute:
        return torch.cat([checkpointed(_embed_chunk, model, chunk) for chunk in chunks])
    return torch.cat([_embed_chunk(model, chunk) for chunk in chunks])


def _embed_chunk(model: SentenceTransformer, features: Features) -> Tensor:
    return model(dict(features))["sentence_embedding"]


def freeze_unreached(model: SentenceTransformer, probes: Sequence[Features]) -> None:
    embed(model, probes).sum().backward()
    for parameter in model.parameters():
        parameter.requires_grad_(parameter.grad is not None)
        parameter.grad = None


def require_same_embeddings(
    model: SentenceTransformer, directory: Path, queries: list[Any], documents: list[Any]
) -> None:
    def embeddings(encoder: SentenceTransformer) -> Tensor:
        return torch.cat(
            [
                encoder.encode_query(queries, batch_size=1, convert_to_tensor=True),
                encoder.encode_document(documents, batch_size=1, convert_to_tensor=True),
            ]
        )

    reloaded = SentenceTransformer(str(directory), device="cpu")
    try:
        torch.testing.assert_close(
            embeddings(reloaded), embeddings(model), rtol=RELOAD_TOLERANCE, atol=RELOAD_TOLERANCE
        )
    except AssertionError as error:
        raise RuntimeError(
            f"{directory} gives different embeddings after reloading: {error}"
        ) from error

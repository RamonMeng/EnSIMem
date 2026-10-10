#!/usr/bin/env python3
"""Precompute per-query LongMemEval caches before EnSIMem Step 5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from run_longmemeval import load_original_stages


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--original-dir", required=True)
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--embedding-batch-size", type=int, default=256)
    parser.add_argument("--embedding-max-length", type=int, default=256)
    return parser.parse_args()


def load_items(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "instances", "questions", "items"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(f"unsupported dataset structure: {path}")


def atomic_cache_valid(
    query_dir: Path,
    common: Any,
    records: list[dict[str, Any]],
    model_path: str,
    max_length: int,
) -> bool:
    array_path = query_dir / "03_entity_index_embeddings.npz"
    metadata_path = query_dir / "03_entity_index_embeddings_meta.json"
    if not array_path.exists() or not metadata_path.exists():
        return False
    try:
        metadata = common.read_json(metadata_path)
        if not (
            metadata.get("index_fingerprint") == common.index_fingerprint(records)
            and metadata.get("embedding_model") == model_path
            and metadata.get("record_count") == len(records)
            and metadata.get("embedding_max_length") == max_length
        ):
            return False
        archive = np.load(array_path)
        return all(
            field in archive and archive[field].shape[0] == len(records)
            for field in common.ATOMIC_FIELDS
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def build_atomic_cache(
    query_dir: Path,
    common: Any,
    retrieval_stage: Any,
    model: Any,
    records: list[dict[str, Any]],
    model_path: str,
    batch_size: int,
    max_length: int,
) -> tuple[int, int]:
    flattened = [
        common.atomic_text(field, record[field])
        for field in common.ATOMIC_FIELDS
        for record in records
    ]
    unique_texts = list(dict.fromkeys(flattened))
    if unique_texts:
        unique_embeddings = model.encode(
            unique_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        by_text = dict(zip(unique_texts, unique_embeddings))
        encoded = np.stack([by_text[text] for text in flattened])
    else:
        dimension = int(model.get_sentence_embedding_dimension())
        encoded = np.zeros((0, dimension), dtype=np.float32)

    arrays: dict[str, np.ndarray] = {}
    offset = 0
    for field in common.ATOMIC_FIELDS:
        arrays[field] = encoded[offset : offset + len(records)]
        offset += len(records)

    retrieval_stage.save_npz(
        query_dir / "03_entity_index_embeddings.npz",
        arrays,
    )
    common.write_json(
        query_dir / "03_entity_index_embeddings_meta.json",
        {
            "index_fingerprint": common.index_fingerprint(records),
            "embedding_model": model_path,
            "record_count": len(records),
            "embedding_max_length": max_length,
            "fields": list(common.ATOMIC_FIELDS),
            "normalized": True,
            "policy": "each atomic field embedded independently",
        },
    )
    return len(flattened), len(unique_texts)


def main() -> None:
    args = parse_args()
    dataset = load_items(Path(args.dataset).expanduser().resolve())
    run_dir = Path(args.run_dir).expanduser().resolve()
    stages = load_original_stages(Path(args.original_dir).expanduser().resolve())
    common = stages["common"]
    retrieval_stage = stages["retrieval"]

    import longmemeval_retrieval

    print(f"Loading embedding model once: {args.embedding_model}")
    model = retrieval_stage.load_model(
        args.embedding_model,
        args.embedding_device,
        args.embedding_max_length,
    )

    built_atomic = 0
    cached_atomic = 0
    total_flattened = 0
    total_unique = 0

    for position, item in enumerate(dataset, 1):
        question_id = str(item["question_id"])
        query_dir = run_dir / "queries" / question_id
        theme_path = query_dir / "02_theme_episodes.json"
        index_path = query_dir / "03_entity_index.json"
        if not theme_path.exists() or not index_path.exists():
            raise FileNotFoundError(
                f"missing Step 2/3 artifacts for {question_id}: {query_dir}"
            )

        episodes = (common.read_json(theme_path).get("episodes") or [])
        records = (common.read_json(index_path).get("records") or [])
        longmemeval_retrieval._rerender_episodes(episodes)

        if atomic_cache_valid(
            query_dir, common, records, args.embedding_model,
            args.embedding_max_length,
        ):
            cached_atomic += 1
            atomic_status = "atomic cached"
        else:
            flattened_count, unique_count = build_atomic_cache(
                query_dir,
                common,
                retrieval_stage,
                model,
                records,
                args.embedding_model,
                args.embedding_batch_size,
                args.embedding_max_length,
            )
            built_atomic += 1
            total_flattened += flattened_count
            total_unique += unique_count
            atomic_status = f"atomic built {unique_count}/{flattened_count} unique"

        longmemeval_retrieval._build_episode_embeddings(
            model,
            episodes,
            retrieval_stage,
            query_dir,
            args.embedding_model,
            args.embedding_batch_size,
        )
        print(
            f"[{position}/{len(dataset)}] {question_id}: "
            f"{atomic_status}; episode cache ready"
        )

    print("Embedding precomputation complete")
    print(f"atomic caches built: {built_atomic}")
    print(f"atomic caches reused: {cached_atomic}")
    if total_flattened:
        print(
            "atomic strings encoded after deduplication: "
            f"{total_unique}/{total_flattened} "
            f"({total_unique / total_flattened:.2%})"
        )


if __name__ == "__main__":
    main()

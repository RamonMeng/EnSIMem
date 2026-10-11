#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from _common import add_vllm_arguments, deduplicate_records, format_turns, make_client, normalize_episode_record, read_json, write_json
from prompts import ENTITY_TYPES, INDEX_SYSTEM, INDEX_USER


def extract_episode(client, episode):
    include_image_fields = bool(
        episode.get("metadata", {}).get("include_image_captions")
        or any(
            turn.get(key)
            for turn in episode.get("turns", [])
            if isinstance(turn, dict)
            for key in ("blip_caption", "image_caption", "caption", "query", "img_url")
        )
    )
    response = client.chat_json(
        INDEX_SYSTEM,
        INDEX_USER.format(
            entity_types=ENTITY_TYPES,
            episode_id=episode["episode_id"],
            conversation_id=episode["conversation_id"],
            session_id=episode["session_id"],
            observed_at=episode["observed_at"],
            episode_theme=episode["theme"],
            episode_theme_type=episode["theme_type"],
            episode_text=(
                format_turns(episode["turns"], include_image_fields)
                if episode.get("turns")
                else episode.get("text", "")
            ),
        ),
        # Exhaustive extraction can legitimately produce many records for a long episode.
        # GPT-4.1-mini supports substantially larger outputs; leave headroom to avoid truncation.
        max_tokens=8192,
    )
    raw_records = response.get("records") or []
    if not isinstance(raw_records, list):
        raise ValueError("extractor output field records must be a list")
    records = []
    for position, raw in enumerate(raw_records, 1):
        if isinstance(raw, dict):
            record = normalize_episode_record(raw, episode, position)
            if record:
                records.append(record)
    return deduplicate_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build [entity][entity_type][property:value][condition_property:condition_value] indexes"
    )
    parser.add_argument("--run-dir", default="runs/entity_condition_hop_v3")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Start a new Step-3 checkpoint in the destination file (required to re-extract an existing run with the v2.3 prompt)",
    )
    add_vllm_arguments(parser)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    run_dir = Path(args.run_dir)
    source = read_json(run_dir / "02_theme_episodes.json")
    destination = run_dir / "03_entity_index.json"
    schema = "entity-structured-v2.6-prompt-driven-semantic-atomic-index-gpt41-exhaustive-image-aware"
    checkpoint = read_json(destination) if destination.exists() and not args.force_rebuild else {
        "schema_version": schema,
        "conversation_id": source["conversation_id"],
        "model": args.model,
        "episode_policy": "contiguous theme-coherent episode",
        "principle": "[entity][entity_type][property:value][condition_property:condition_value] points to complete theme episode",
        "extraction_unit": "one_complete_theme_episode",
        "property_policy": "minimum-sufficient semantic-head predicate chosen by the extraction prompt; activity only when no narrower predicate is explicit",
        "normalization_policy": "structural key normalization only; no post-hoc semantic predicate canonicalization",
        "speaker_projection_policy": "none; all semantic records come from the generic extraction prompt",
        "completed_episode_ids": [],
        "records": [],
    }
    if checkpoint.get("schema_version") != schema or checkpoint.get("model") != args.model:
        raise ValueError(
            "Existing index checkpoint uses a different schema or model; "
            "use a new output file or rerun with --force-rebuild"
        )
    completed = set(checkpoint["completed_episode_ids"])
    pending = [episode for episode in source["episodes"] if episode["episode_id"] not in completed]
    client = make_client(args)
    client.check()
    total = len(source["episodes"])
    print(f"Index status: {len(completed)}/{total} episodes; pending={len(pending)}; batch={args.batch_size}")
    for offset in range(0, len(pending), args.batch_size):
        batch = pending[offset : offset + args.batch_size]
        successes, failures = [], []
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            futures = {executor.submit(extract_episode, client, episode): episode for episode in batch}
            for future in as_completed(futures):
                episode = futures[future]
                try:
                    successes.append((episode, future.result()))
                except Exception as exc:
                    failures.append((episode, exc))
        for episode, records in sorted(successes, key=lambda item: item[0]["episode_id"]):
            checkpoint["records"].extend(records)
            checkpoint["completed_episode_ids"].append(episode["episode_id"])
            completed.add(episode["episode_id"])
            print(f"[{len(completed)}/{total}] {episode['episode_id']}: {len(records)} records")
        checkpoint["records"] = deduplicate_records(checkpoint["records"])
        write_json(destination, checkpoint)
        if failures:
            details = "; ".join(f"{episode['episode_id']}: {exc}" for episode, exc in failures)
            raise RuntimeError(f"Extraction failures; successful work was checkpointed: {details}")
    print(f"Saved {len(checkpoint['records'])} records to {destination}")


if __name__ == "__main__":
    main()

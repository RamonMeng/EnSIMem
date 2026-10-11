#!/usr/bin/env python3
"""Aggregate per-conversation LoCoMo LLM-judge results."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate EnSIMem LoCoMo results across conversation run directories"
    )
    parser.add_argument("--run-root", required=True, help="batch output root created by the runner")
    parser.add_argument(
        "--judge-filename",
        default="08_memora_judge_ensimem_multiview_reader_v2.json",
        help="exact per-conversation judge filename",
    )
    parser.add_argument(
        "--expected-conversations",
        type=int,
        default=10,
        help="fail unless this many conversation result files are found; 0 disables the check",
    )
    args = parser.parse_args()

    root = Path(args.run_root).expanduser().resolve()
    paths = sorted(root.glob(f"**/{args.judge_filename}"))
    if args.expected_conversations and len(paths) != args.expected_conversations:
        raise SystemExit(
            f"Expected {args.expected_conversations} judge files named "
            f"{args.judge_filename!r}, found {len(paths)} under {root}"
        )

    total = 0
    correct = 0
    categories: dict[str, dict[str, int]] = defaultdict(
        lambda: {"count": 0, "correct": 0}
    )
    conversations = []

    for path in paths:
        payload = read_json(path)
        summary = payload.get("summary", payload)
        count = int(summary.get("count", 0))
        right = int(summary.get("correct", 0))
        run_dir = path.parent.name
        conversation = run_dir.removeprefix("entity_structured_v2_").split("_", 1)[0]
        conversations.append(
            {
                "conversation": conversation,
                "correct": right,
                "count": count,
                "accuracy": round(right / count, 6) if count else None,
                "judge_file": str(path),
            }
        )
        total += count
        correct += right
        for category, row in summary.get("by_category", {}).items():
            categories[str(category)]["count"] += int(row.get("count", 0))
            categories[str(category)]["correct"] += int(row.get("correct", 0))

    result = {
        "schema_version": "ensimem-locomo-aggregate-v1",
        "judge_filename": args.judge_filename,
        "conversation_count": len(conversations),
        "conversations": sorted(conversations, key=lambda row: row["conversation"]),
        "overall": {
            "correct": correct,
            "count": total,
            "accuracy": round(correct / total, 6) if total else None,
        },
        "by_category": {
            category: {
                "correct": row["correct"],
                "count": row["count"],
                "accuracy": round(row["correct"] / row["count"], 6)
                if row["count"]
                else None,
            }
            for category, row in sorted(categories.items(), key=lambda item: int(item[0]))
        },
    }

    destination = root / "00_locomo_aggregate.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    for row in result["conversations"]:
        print(
            f"{row['conversation']:8s} {row['correct']:4d}/{row['count']:<4d} "
            f"{row['accuracy']:.2%}"
        )
    print("-" * 48)
    overall = result["overall"]
    print(
        f"OVERALL  {overall['correct']}/{overall['count']} = "
        f"{overall['accuracy']:.4%}"
    )
    print("By category:")
    for category, row in result["by_category"].items():
        print(
            f"Category {category}: {row['correct']}/{row['count']} = "
            f"{row['accuracy']:.4%}"
        )
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()

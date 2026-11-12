"""
Stage 3: Format Q&A pairs as HuggingFace dataset for SFT training.

Reads Q&A JSONL files from Stage 2, formats each as chat messages
(system + user + assistant), applies oversampling for rare categories,
and saves as HuggingFace Arrow datasets.

Usage:
    python -m diroex.prompting.format_dataset [--qa-dir DIR] [--output-dir DIR]
"""

import argparse
import json
import hashlib
import re
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from diroex.prompting.config import (
    DATASET_DIR,
    QA_DIR,
    SYSTEM_TOKEN_BUDGET,
)
from diroex.prompting.fewshot_loader import get_examples_for, load_fewshot


def _build_system_prompt(
    category: str,
    user_type: str,
    fewshot_examples: List[Dict[str, str]],
) -> str:
    """Build system prompt with role + few-shot examples."""
    parts = [
        "You are an explanation model for a household robot operating in AI2-THOR environments.",
        "You generate faithful, memory-grounded explanations from episode execution data.",
        "All answers must be derived from the episode data provided. Never hallucinate or invent information.",
        "",
    ]

    if user_type == "normal":
        parts.append(
            "The user is a non-expert. Use conversational, non-technical language. "
            "Focus on high-level reasoning. Keep answers concise (2-4 sentences for standard detail)."
        )
    else:
        parts.append(
            "The user is an expert. Use precise, analytical language. "
            "Include step numbers, metrics, and domain statistics where relevant."
        )
    parts.append("")

    if fewshot_examples:
        parts.append("Examples of the expected answer style:")
        parts.append("")
        for i, ex in enumerate(fewshot_examples, 1):
            answer = ex.get("answer_standard", "")
            parts.append(f"Example {i}:")
            parts.append(f"Q: {ex['question']}")
            parts.append(f"A: {answer}")
            parts.append("")

    return "\n".join(parts)


def _build_user_prompt(
    episode_json: str,
    question: str,
    user_type: str,
    detail_level: str,
) -> str:
    """Build user prompt with episode data and question."""
    return (
        f"EPISODE DATA:\n{episode_json}\n\n"
        f"QUESTION: {question}\n"
        f"USER_TYPE: {user_type}\n"
        f"DETAIL_LEVEL: {detail_level}"
    )


def _load_qa_records(qa_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load all Q&A JSONL files, grouped by split."""
    records: Dict[str, List[Dict[str, Any]]] = {}
    for qa_file in sorted(qa_dir.glob("*_qa.jsonl")):
        split = qa_file.stem.replace("_qa", "")
        records[split] = []
        with open(qa_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records[split].append(json.loads(line))
        print(f"[format_dataset] {split}: {len(records[split])} Q&A records")
    return records


def _oversample_rare(
    records: List[Dict[str, Any]],
    target_per_category: int = 0,
) -> List[Dict[str, Any]]:
    """
    Oversample rare categories to balance the dataset.

    If target_per_category=0, uses the median category count as target.
    """
    cat_counts = Counter(r["category"] for r in records)
    if not cat_counts:
        return records

    if target_per_category <= 0:
        counts = sorted(cat_counts.values())
        target_per_category = counts[len(counts) // 2]

    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_cat.setdefault(r["category"], []).append(r)

    result = []
    for cat, items in by_cat.items():
        result.extend(items)
        if len(items) < target_per_category:
            deficit = target_per_category - len(items)
            oversampled = random.choices(items, k=deficit)
            result.extend(oversampled)
            print(
                f"[format_dataset] Oversampled '{cat}': "
                f"{len(items)} -> {len(items) + deficit}"
            )

    random.shuffle(result)
    return result


def format_dataset(
    qa_dir: Path = QA_DIR,
    output_dir: Path = DATASET_DIR,
    seed: int = 42,
) -> None:
    """Convert Q&A pairs to HuggingFace datasets format."""
    random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    fewshot_examples = load_fewshot()
    all_records = _load_qa_records(qa_dir)

    if not all_records:
        print("[format_dataset] No Q&A records found.")
        return

    # Determine train vs eval splits
    train_splits = ["train"]
    eval_splits = ["valid_seen", "valid_unseen"]
    test_splits = ["tests_seen", "tests_unseen"]

    train_records = []
    eval_records = []
    test_records = []

    for split, records in all_records.items():
        if split in train_splits:
            train_records.extend(records)
        elif split in eval_splits:
            eval_records.extend(records)
        elif split in test_splits:
            test_records.extend(records)
        else:
            train_records.extend(records)

    print(
        f"[format_dataset] Split sizes: train={len(train_records)}, "
        f"eval={len(eval_records)}, test={len(test_records)}"
    )

    # Oversample rare categories in training set
    train_records = _oversample_rare(train_records)

    # Format as chat messages
    def format_record(record: Dict[str, Any]) -> Dict[str, Any]:
        fewshot = get_examples_for(
            fewshot_examples,
            category=record["category"],
            user_type=record["user_type"],
            n=2,
        )
        system = _build_system_prompt(
            category=record["category"],
            user_type=record["user_type"],
            fewshot_examples=fewshot,
        )
        user = _build_user_prompt(
            episode_json=record["episode_json"],
            question=record["question"],
            user_type=record["user_type"],
            detail_level=record["detail_level"],
        )
        assistant = record["answer"]

        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "episode_id": record["episode_id"],
            "category": record["category"],
            "user_type": record["user_type"],
            "detail_level": record["detail_level"],
        }

    try:
        from datasets import Dataset, DatasetDict

        train_formatted = [format_record(r) for r in train_records]
        eval_formatted = [format_record(r) for r in eval_records]

        ds_dict = DatasetDict({
            "train": Dataset.from_list(train_formatted),
            "eval": Dataset.from_list(eval_formatted) if eval_formatted else Dataset.from_list([]),
        })

        if test_records:
            test_formatted = [format_record(r) for r in test_records]
            ds_dict["test"] = Dataset.from_list(test_formatted)

        ds_dict.save_to_disk(str(output_dir / "diroex_sft"))
        print(f"[format_dataset] Saved HuggingFace dataset to {output_dir / 'diroex_sft'}")

        for split_name, ds in ds_dict.items():
            print(f"  {split_name}: {len(ds)} examples")

    except ImportError:
        print("[format_dataset] HuggingFace datasets not available, saving as JSONL")
        for name, records_list in [
            ("train", train_records),
            ("eval", eval_records),
            ("test", test_records),
        ]:
            if not records_list:
                continue
            out_path = output_dir / f"{name}.jsonl"
            with open(out_path, "w", encoding="utf-8") as f:
                for r in records_list:
                    formatted = format_record(r)
                    f.write(json.dumps(formatted, ensure_ascii=False) + "\n")
            print(f"[format_dataset] Wrote {len(records_list)} records to {out_path}")

    # Write category distribution summary
    cat_dist = Counter(r["category"] for r in train_records)
    summary = {
        "train_size": len(train_records),
        "eval_size": len(eval_records),
        "test_size": len(test_records),
        "train_category_distribution": dict(cat_dist.most_common()),
    }
    summary_path = output_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[format_dataset] Summary: {summary_path}")


SPLITS = {"train": "train", "valid_seen": "eval", "valid_unseen": "eval",
          "tests_seen": "test", "tests_unseen": "test"}


def canonical(eid):
    if not re.fullmatch(r"trial_T\d{8}_\d{6}_\d{6}(?:_autonomous)?", eid):
        raise ValueError(f"Unrecognized episode ID: {eid}")
    return eid.removesuffix("_autonomous")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def balanced_indices(indices, categories, seed):
    groups = defaultdict(list)
    for i in indices:
        groups[categories[i]].append(i)
    target = sorted(map(len, groups.values()))[len(groups) // 2]
    rng = random.Random(seed)
    result = list(indices)
    for cat in sorted(groups):
        items = groups[cat]
        if len(items) < target:
            result.extend(rng.choices(items, k=target - len(items)))
    rng.shuffle(result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Stage 3: Format dataset for SFT")
    parser.add_argument(
        "--qa-dir", type=Path, default=QA_DIR, help="Q&A pairs directory"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DATASET_DIR, help="Output directory"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    format_dataset(qa_dir=args.qa_dir, output_dir=args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()

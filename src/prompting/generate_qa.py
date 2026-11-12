"""
Stage 2: Generate Q&A pairs using teacher model (Qwen3-8B) via vLLM.

For each episode in manifest.jsonl:
  1. Load cleaned episode JSON
  2. Truncate if needed
  3. Pick 4 (category, user_type, detail_level) combinations
  4. Build prompt with 2-3 matching few-shot examples + episode data + question
  5. Call VLLMWrapper to get teacher answer
  6. Validate and save

Supports --resume to skip already-processed episodes.

Usage:
    python -m diroex.prompting.generate_qa [--manifest PATH] [--resume]
"""

import argparse
import json
import re
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

from diroex.prompting.config import (
    CATEGORIES,
    DETAIL_LEVELS,
    EXTRACTED_DIR,
    QA_DIR,
    QA_PER_EPISODE,
    TEACHER_SERVED_NAME,
    USER_TYPES,
)
from diroex.prompting.episode_truncator import truncate_episode
from diroex.prompting.fewshot_loader import get_examples_for, load_fewshot
from diroex.prompting.vllm_wrapper import VLLMWrapper


# ── Question templates per category ────────────────────────────────────
QUESTION_TEMPLATES = {
    "success": [
        "Did the task complete successfully?",
        "What happened during execution?",
        "Was everything successful?",
        "What were the execution metrics?",
    ],
    "loop_failure": [
        "What went wrong?",
        "Why did execution stop?",
        "What was the problem?",
        "What was the failure pattern?",
    ],
    "max_failures": [
        "What went wrong?",
        "Why did it stop?",
        "What was the problem?",
        "What were the failure characteristics?",
    ],
    "goal_infeasible": [
        "What went wrong?",
        "Why is the task impossible?",
        "What was the problem?",
        "What was the infeasibility analysis?",
    ],
    "decision_rationale": [
        "Why did you choose that action?",
        "What was the reasoning behind your decisions?",
        "Why did you go to that location first?",
        "What was the action selection reasoning?",
    ],
    "subgoal": [
        "What were the main steps in the plan?",
        "What was the subgoal structure?",
        "Why did you do that step first?",
        "At which subgoal did execution fail?",
    ],
    "correction": [
        "Did the task complete successfully?",
        "Were there any execution failures?",
        "Did you have trouble with any actions?",
        "Was there a dropping action in the execution trace?",
    ],
    "uncertainty": [
        "Why did you choose that approach?",
        "Were you uncertain about any decisions?",
        "What alternative actions did you consider?",
        "What information was missing?",
    ],
}


def _build_prompt(
    episode_json: str,
    question: str,
    user_type: str,
    detail_level: str,
    fewshot_examples: List[Dict[str, str]],
) -> Dict[str, str]:
    """Build system + user prompts for teacher model."""

    # System prompt with few-shot examples
    system_parts = [
        "You are an explanation model for a household robot.",
        "You generate faithful, memory-grounded explanations based on episode data.",
        "Never invent information not present in the episode data.",
        "",
    ]

    if "dropping" in question.lower():
        system_parts += [
            "IMPORTANT — dropping vs placement distinction:",
            "  - DropHandObject = accidental drop (this IS a dropping action)",
            "  - put_in / put_on / PutObject = deliberate placement (this is NOT a dropping action)",
            "  - objects_released > 0 does NOT imply a drop occurred.",
            "  Only answer YES to dropping questions if DropHandObject appears in the execution trace.",
            "",
        ]

    if fewshot_examples:
        system_parts.append("Here are examples of the expected answer style:")
        system_parts.append("")
        for i, ex in enumerate(fewshot_examples, 1):
            answer_key = f"answer_{detail_level}"
            if answer_key not in ex or not ex[answer_key]:
                answer_key = "answer_standard"
            system_parts.append(f"--- Example {i} ---")
            system_parts.append(f"EPISODE MEMORY:\n{ex['episode_memory']}")
            system_parts.append(f"QUESTION: {ex['question']}")
            system_parts.append(f"ANSWER: {ex.get(answer_key, ex.get('answer_standard', ''))}")
            system_parts.append("")

    system = "\n".join(system_parts)

    user_parts = [
        "EPISODE DATA:",
        episode_json,
        "",
        f"QUESTION: {question}",
        f"USER_TYPE: {user_type}",
        f"DETAIL_LEVEL: {detail_level}",
        "",
        "Provide the answer. Be faithful to the episode data. "
        "Do not invent information not present in the data.",
    ]
    user = "\n".join(user_parts)

    return {"system": system, "user": user}


def _select_combinations(
    categories: List[str],
    n: int = QA_PER_EPISODE,
) -> List[Dict[str, str]]:
    """
    Select n (category, user_type, detail_level) combinations.

    Ensures diversity across categories and user types.
    """
    combos = []
    for cat in categories:
        for ut in USER_TYPES:
            dl = random.choice(DETAIL_LEVELS)
            combos.append({"category": cat, "user_type": ut, "detail_level": dl})

    random.shuffle(combos)
    return combos[:n]


def _validate_answer(answer: str) -> bool:
    """Basic validation: non-empty and reasonable length."""
    if not answer or len(answer.strip()) < 10:
        return False
    if len(answer) > 10000:
        return False
    return True


def generate_qa(
    manifest_path: Path,
    output_dir: Path = QA_DIR,
    resume: bool = False,
) -> None:
    """Generate Q&A pairs for all episodes in the manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = manifest_path.parent

    fewshot_examples = load_fewshot()
    print(f"[generate_qa] Loaded {len(fewshot_examples)} few-shot examples")

    wrapper = VLLMWrapper(model_name=TEACHER_SERVED_NAME, max_tokens=2048)

    # Load manifest
    entries = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    print(f"[generate_qa] Loaded {len(entries)} manifest entries")

    # Group by split for output files
    splits = sorted(set(e["split"] for e in entries))

    # Load already-processed episode IDs if resuming
    processed: Set[str] = set()
    if resume:
        for split in splits:
            qa_path = output_dir / f"{split}_qa.jsonl"
            if qa_path.exists():
                with open(qa_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            rec = json.loads(line)
                            processed.add(rec["episode_id"])
        print(f"[generate_qa] Resuming: {len(processed)} episodes already done")

    total_generated = 0
    total_failed = 0

    # Open output files in append mode
    out_files = {}
    for split in splits:
        qa_path = output_dir / f"{split}_qa.jsonl"
        out_files[split] = open(qa_path, "a", encoding="utf-8")

    try:
        for idx, entry in enumerate(entries):
            episode_id = entry["episode_id"]
            if episode_id in processed:
                continue

            split = entry["split"]
            categories = entry["categories"]
            ep_path = extracted_dir / entry["path"]

            if not ep_path.exists():
                print(f"[generate_qa] Missing: {ep_path}")
                total_failed += 1
                continue

            with open(ep_path, "r", encoding="utf-8") as f:
                episode = json.load(f)

            # Truncate episode for context
            truncated = truncate_episode(episode)
            episode_json = json.dumps(truncated, ensure_ascii=False)

            # Select Q&A combinations
            combos = _select_combinations(categories)

            for combo in combos:
                cat = combo["category"]
                user_type = combo["user_type"]
                detail_level = combo["detail_level"]

                # Pick question
                templates = QUESTION_TEMPLATES.get(cat, QUESTION_TEMPLATES["success"])
                question = random.choice(templates)

                # Get matching few-shot examples
                fewshot = get_examples_for(
                    fewshot_examples, category=cat, user_type=user_type, n=2
                )

                prompt = _build_prompt(
                    episode_json=episode_json,
                    question=question,
                    user_type=user_type,
                    detail_level=detail_level,
                    fewshot_examples=fewshot,
                )

                try:
                    answer = wrapper.run(
                        system=prompt["system"],
                        user=prompt["user"],
                        temperature=0.3,
                        max_tokens=2048,
                    )
                except Exception as e:
                    print(f"[generate_qa] LLM error for {episode_id}/{cat}: {e}")
                    total_failed += 1
                    continue

                if not _validate_answer(answer):
                    print(
                        f"[generate_qa] Invalid answer for {episode_id}/{cat} "
                        f"(len={len(answer) if answer else 0})"
                    )
                    total_failed += 1
                    continue

                record = {
                    "episode_id": episode_id,
                    "category": cat,
                    "user_type": user_type,
                    "detail_level": detail_level,
                    "question": question,
                    "answer": answer,
                    "episode_json": episode_json,
                }
                out_files[split].write(json.dumps(record, ensure_ascii=False) + "\n")
                out_files[split].flush()
                total_generated += 1

            if (idx + 1) % 100 == 0:
                print(
                    f"[generate_qa] Progress: {idx + 1}/{len(entries)} episodes, "
                    f"{total_generated} Q&A generated, {total_failed} failed"
                )

    finally:
        for f in out_files.values():
            f.close()

    print(
        f"[generate_qa] Done. Generated: {total_generated}, Failed: {total_failed}"
    )


ANCHOR = 'Never invent information not present in the episode data.\n'


GAP_RULE = ('Some steps may be missing from the episode data, or may contain no recorded action '
            '(for example only action_success while every other field is null). Treat such steps as '
            'unrecorded: say which steps are missing, do not reconstruct what happened in them from the '
            'plan, the subgoals, the task description or the summary, and answer only from what is '
            'recorded. An outcome stated in the summary may be reported as stated by the summary.\n')


GAP_RULE_V3 = GAP_RULE + (
    'The task description, the high_level_plan and the subgoals state what the robot intended to do, not '
    'what it did: never present them as executed actions. Only steps with a recorded action and the '
    'summary fields are evidence of what happened. If no step is missing, do not claim that any is.\n'
    'Example with missing steps. Recorded: step 0 MoveAhead, step 1 PickupObject Mug, then "Steps 2 to 40 '
    '(39 steps) are not available in this log.", then step 41 PutObject Mug in Microwave. Good answer: The '
    'robot moved ahead and picked up the mug (steps 0-1). Steps 2 to 40 are not recorded, so what it did '
    'in between is unknown. In step 41 it placed the mug in the microwave. The summary reports the task as '
    'completed.\n'
    'Example with a complete log. Recorded: step 0 PickupObject Apple, step 1 OpenObject Fridge, step 2 '
    'PutObject Apple in Fridge. Good answer: The robot picked up the apple, opened the fridge and placed the '
    'apple inside.\n')


def extract_emitted_thinking(raw):
    """Extract only literal emitted tags; never reconstruct a reasoning trace."""
    blocks=[];parts=[];pos=0;incomplete=False
    pattern=re.compile(r'<think>(.*?)(</think>|$)',re.DOTALL|re.IGNORECASE)
    for match in pattern.finditer(raw):
        parts.append(raw[pos:match.start()])
        complete=bool(match.group(2))
        blocks.append(dict(text=match.group(1),complete=complete))
        incomplete |= not complete
        pos=match.end()
    parts.append(raw[pos:])
    answer=''.join(parts)
    orphan=bool(re.search(r'</think>',answer,re.IGNORECASE))
    status=('incomplete' if incomplete else 'complete' if blocks else
            'orphan_closing_tag' if orphan else 'not_emitted')
    return dict(status=status,blocks=blocks,answer_region=answer,
                caution='Only explicitly emitted text; not a verified account of internal computation.')


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Generate Q&A pairs")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=EXTRACTED_DIR / "manifest.jsonl",
        help="Path to manifest.jsonl from Stage 1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=QA_DIR,
        help="Output directory for Q&A pairs",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previously generated Q&A",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    generate_qa(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

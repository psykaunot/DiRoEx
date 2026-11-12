"""Parse fewshot_qa_final.txt into structured examples for prompt construction."""

import re
from pathlib import Path
from typing import Dict, List, Optional

from diroex.prompting.config import FEWSHOT_PATH


def _parse_section_header(line: str) -> Optional[Dict[str, str]]:
    """
    Parse section headers like:
      SUCCESS EXAMPLES - NORMAL USER
      LOOP FAILURE EXAMPLES - EXPERT USER
      UNCERTAINTY/MISSING DATA EXAMPLES
      DECISION-MAKING RATIONALE EXAMPLES - NORMAL USER

    Returns dict with 'category' and 'user_type' (or None if no match).
    """
    line = line.strip()
    if not line or line.startswith("="):
        return None

    category_map = {
        "SUCCESS": "success",
        "LOOP FAILURE": "loop_failure",
        "MAX FAILURES": "max_failures",
        "GOAL INFEASIBLE": "goal_infeasible",
        "UNCERTAINTY/MISSING DATA": "uncertainty",
        "CORRECTION": "correction",
        "SUBGOAL EXPLANATION": "subgoal",
        "DECISION-MAKING RATIONALE": "decision_rationale",
    }

    user_type_map = {
        "NORMAL USER": "normal",
        "EXPERT USER": "expert",
    }

    for key, cat in category_map.items():
        if line.startswith(key):
            user_type = "normal"
            for ut_key, ut_val in user_type_map.items():
                if ut_key in line:
                    user_type = ut_val
                    break
            # Uncertainty section has no explicit user type suffix
            if cat == "uncertainty" and "EXPERT" not in line and "NORMAL" not in line:
                user_type = "any"
            return {"category": cat, "user_type": user_type}
    return None


def load_fewshot(path: Optional[Path] = None) -> List[Dict[str, str]]:
    """
    Parse fewshot_qa_final.txt into a list of example dicts.

    Each example contains:
        category: str - one of the 8 categories
        user_type: str - "normal", "expert", or "any"
        episode_memory: str - the EPISODE MEMORY block
        question: str - the question
        answer_standard: str - ANSWER (STANDARD)
        answer_detailed: str - ANSWER (DETAILED)

    Returns:
        List of example dicts.
    """
    path = path or FEWSHOT_PATH
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")

    examples = []
    current_section = None
    current_example = None
    current_field = None

    for line in lines:
        stripped = line.strip()

        # Check for section header (surrounded by === lines)
        if stripped and not stripped.startswith("=") and not stripped.startswith("-"):
            parsed = _parse_section_header(stripped)
            if parsed and "EXAMPLES" in stripped:
                current_section = parsed
                current_example = None
                current_field = None
                continue

        # New example starts with "Example N:"
        if re.match(r"^Example \d+:", stripped):
            if current_example and current_section:
                examples.append(current_example)
            current_example = {
                "category": current_section["category"] if current_section else "unknown",
                "user_type": current_section["user_type"] if current_section else "unknown",
                "episode_memory": "",
                "question": "",
                "answer_standard": "",
                "answer_detailed": "",
            }
            current_field = None
            continue

        if current_example is None:
            continue

        # Field markers
        if stripped.startswith("EPISODE MEMORY:"):
            current_field = "episode_memory"
            continue
        if stripped.startswith("QUESTION:"):
            current_field = "question"
            current_example["question"] = stripped[len("QUESTION:"):].strip()
            continue
        if stripped.startswith("ANSWER (STANDARD):"):
            current_field = "answer_standard"
            rest = stripped[len("ANSWER (STANDARD):"):].strip()
            if rest:
                current_example["answer_standard"] = rest
            continue
        if stripped.startswith("ANSWER (DETAILED):"):
            current_field = "answer_detailed"
            rest = stripped[len("ANSWER (DETAILED):"):].strip()
            if rest:
                current_example["answer_detailed"] = rest
            continue

        # Separator between examples
        if stripped == "---":
            if current_example and current_section:
                examples.append(current_example)
                current_example = None
            current_field = None
            continue

        # End of section
        if stripped.startswith("=" * 10):
            if current_example and current_section:
                examples.append(current_example)
                current_example = None
            current_field = None
            continue

        # Accumulate content
        if current_field and current_example:
            if current_field == "episode_memory":
                current_example["episode_memory"] += line + "\n"
            elif current_field in ("answer_standard", "answer_detailed"):
                if current_example[current_field]:
                    current_example[current_field] += " " + stripped
                else:
                    current_example[current_field] = stripped

    # Last example
    if current_example and current_section:
        examples.append(current_example)

    # Clean up whitespace
    for ex in examples:
        ex["episode_memory"] = ex["episode_memory"].strip()
        ex["question"] = ex["question"].strip()
        ex["answer_standard"] = ex["answer_standard"].strip()
        ex["answer_detailed"] = ex["answer_detailed"].strip()

    return examples


def get_examples_for(
    examples: List[Dict[str, str]],
    category: str,
    user_type: str,
    n: int = 3,
) -> List[Dict[str, str]]:
    """
    Return up to n few-shot examples matching the given category and user_type.

    Falls back to "any" user_type examples (e.g. uncertainty) if needed.
    """
    matches = [
        ex for ex in examples
        if ex["category"] == category
        and ex["user_type"] in (user_type, "any")
    ]
    return matches[:n]

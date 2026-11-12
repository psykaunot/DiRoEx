"""
Truncate episode data to fit within token budget for LLM context.

Strategy (applied in order until within budget):
1. Strip visible_objects, relations, poses from middle steps
   (keep action + success + rationale + error only)
2. Collapse middle steps into summary line
3. Summary-only mode (~2K tokens)

Always preserved: episode_id, task_goal, goal_context, summary (all 5 levels),
subgoals, first 3 + last 3 steps in full.
"""

import json
from typing import Any, Dict

from diroex.prompting.config import MAX_EPISODE_TOKENS


def _estimate_tokens(data: Any) -> int:
    """Rough token estimate: len(json_str) // 3."""
    return len(json.dumps(data, ensure_ascii=False)) // 3


def _minimal_step(step: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only action-relevant fields from a step."""
    return {
        "step_index": step.get("step_index"),
        "action_symbolic": step.get("action_symbolic"),
        "action_success": step.get("action_success"),
        "error_message": step.get("error_message"),
        "llm_rationale": step.get("llm_rationale"),
        "llm_confidence": step.get("llm_confidence"),
        "subgoal_id": step.get("subgoal_id"),
        "is_recovery_attempt": step.get("is_recovery_attempt"),
    }


def truncate_episode(
    episode: Dict[str, Any],
    max_tokens: int = MAX_EPISODE_TOKENS,
) -> Dict[str, Any]:
    """
    Truncate episode dict to fit within max_tokens.

    Returns a new dict (does not mutate the original).
    """
    if _estimate_tokens(episode) <= max_tokens:
        return episode

    steps = episode.get("steps", [])
    n_steps = len(steps)
    keep_n = 3

    # Phase 1: strip heavy fields from middle steps
    head = steps[:keep_n]
    tail = steps[-keep_n:] if n_steps > keep_n else []
    middle = steps[keep_n: max(keep_n, n_steps - keep_n)]

    trimmed_middle = [_minimal_step(s) for s in middle]
    trimmed = {**episode, "steps": head + trimmed_middle + tail}
    if _estimate_tokens(trimmed) <= max_tokens:
        return trimmed

    # Phase 2: collapse middle steps into a summary line
    if middle:
        succeeded = sum(1 for s in middle if s.get("action_success"))
        failed = len(middle) - succeeded
        collapse = {
            "_collapsed": True,
            "description": (
                f"... {len(middle)} steps omitted "
                f"({succeeded} succeeded, {failed} failed) ..."
            ),
        }
        trimmed = {**episode, "steps": head + [collapse] + tail}
        if _estimate_tokens(trimmed) <= max_tokens:
            return trimmed

    # Phase 3: summary-only mode
    summary_only = {
        "episode_id": episode.get("episode_id"),
        "task_goal": episode.get("task_goal"),
        "goal_context": episode.get("goal_context"),
        "subgoals": episode.get("subgoals"),
        "summary": episode.get("summary"),
        "total_recovery_attempts": episode.get("total_recovery_attempts"),
        "successful_recoveries": episode.get("successful_recoveries"),
        "failed_recoveries": episode.get("failed_recoveries"),
        "_truncation": "summary_only",
    }
    return summary_only

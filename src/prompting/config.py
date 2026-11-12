"""Constants and configuration for the DiRoEx training pipeline."""

from pathlib import Path

# ── Project paths ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
LOGS_ROOT = PROJECT_ROOT / "alfred_integration" / "logs_by_planner_v2" / "autonomous"
FEWSHOT_PATH = PROJECT_ROOT / "fewshot_qa_final.txt"
OUTPUT_ROOT = PROJECT_ROOT / "experiment_outputs" / "diroex_training"

EXTRACTED_DIR = OUTPUT_ROOT / "extracted"
QA_DIR = OUTPUT_ROOT / "qa_pairs"
DATASET_DIR = OUTPUT_ROOT / "dataset"
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
INFERENCE_DIR = OUTPUT_ROOT / "inference"

# ── Splits ─────────────────────────────────────────────────────────────
SPLITS = ["train", "valid_seen", "valid_unseen", "tests_seen", "tests_unseen"]

# ── Model IDs (HuggingFace) ───────────────────────────────────────────
TEACHER_MODEL_HF = "Qwen/Qwen3-8B"
STUDENT_MODEL_HF = "Qwen/Qwen3-1.7B"
STUDENT_MODEL_4B = "Qwen/Qwen3-4B-Instruct-2507"

# Served model names (for vLLM --served-model-name)
TEACHER_SERVED_NAME = "qwen3-8b-teacher"
STUDENT_SERVED_NAME = "qwen3-1.7b-student"

# ── vLLM defaults ─────────────────────────────────────────────────────
VLLM_MAX_MODEL_LEN = 32768
VLLM_GPU_UTIL = 0.90
VLLM_DEFAULT_PORT = 18000

# ── Token budgets ─────────────────────────────────────────────────────
MAX_EPISODE_TOKENS = 25000
MAX_TOTAL_TOKENS = 32768
SYSTEM_TOKEN_BUDGET = 3000
QUESTION_TOKEN_BUDGET = 200
ANSWER_TOKEN_BUDGET = 2000

# ── Q&A generation ────────────────────────────────────────────────────
QA_PER_EPISODE = 4

CATEGORIES = [
    "success",
    "loop_failure",
    "max_failures",
    "goal_infeasible",
    "decision_rationale",
    "subgoal",
    "correction",
    "uncertainty",
]

USER_TYPES = ["normal", "expert"]
DETAIL_LEVELS = ["brief", "standard", "detailed"]

# ── LoRA training hyperparameters ─────────────────────────────────────
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

TRAIN_BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 8
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 32768
SAVE_STEPS = 1000
EVAL_STEPS = 500

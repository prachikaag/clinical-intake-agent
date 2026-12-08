import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "data" / "sample"
DDXPLUS_DIR = ROOT / "data" / "ddxplus"
DEMO_DIR = ROOT / "data" / "demo_cases"
CACHE_DIR = ROOT / "data" / "cache"
RESULTS_DIR = ROOT / "results"

# Models: a stronger model for reasoning steps, a cheaper one for the many criterion checks.
PROFILE_MODEL = os.getenv("CTM_PROFILE_MODEL", "claude-sonnet-5-5")
SYMPTOM_MODEL = os.getenv("CTM_SYMPTOM_MODEL", "claude-sonnet-5-5")
DDX_MODEL = os.getenv("CTM_DDX_MODEL", "claude-sonnet-5-5")
CHECKER_MODEL = os.getenv("CTM_CHECKER_MODEL", "claude-haiku-5-5")
TRANSCRIBE_MODEL = os.getenv("CTM_TRANSCRIBE_MODEL", "gpt-4o-transcribe")

# Offline mode uses rule-based stand-ins so everything runs without an API key.
OFFLINE = os.getenv("CTM_OFFLINE", "1" if not os.getenv("ANTHROPIC_API_KEY") else "0") == "1"

RETRIEVE_K = int(os.getenv("CTM_RETRIEVE_K", "100"))  # candidates from hybrid retrieval
RERANK_K = int(os.getenv("CTM_RERANK_K", "20"))  # candidates sent to the LLM checker

# Demo-mode trial search (ClinicalTrials.gov)
CTGOV_PAGE_SIZE = int(os.getenv("CTM_CTGOV_PAGE_SIZE", "40"))
TRIAL_CONDITIONS = int(os.getenv("CTM_TRIAL_CONDITIONS", "3"))  # top-N possible conditions to search
TRIALS_CHECKED_PER_CONDITION = int(os.getenv("CTM_TRIALS_CHECKED", "4"))  # criterion-checked per condition

# A trial is suggested ("likely match") only when nothing rules the patient out and at least this share of
# its inclusion criteria is confirmed met. Unconfirmed criteria are left for the study team.
MATCH_THRESHOLD = float(os.getenv("CTM_MATCH_THRESHOLD", "0.8"))

MAX_LIVE_RUNS_PER_SESSION = int(os.getenv("MAX_LIVE_RUNS_PER_SESSION", "3"))

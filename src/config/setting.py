# src/config.py
from pathlib import Path

from pydantic_settings import BaseSettings

_ROOT = Path(__file__).resolve().parent.parent.parent  # src/config.py -> src -> root


class Settings(BaseSettings):
    # ---------- Project ----------
    ROOT_DIR: Path = _ROOT
    SEED: int = 42

    # ---------- Data ----------
    DATA_DIR: Path = _ROOT / "data"
    RAW_DIR: Path = _ROOT / "data" / "raw" / "ISOT"
    PROCESSED_DIR: Path = _ROOT / "data" / "processed"
    FAKE_CSV: Path = _ROOT / "data" / "raw" / "ISOT" / "Fake.csv"
    TRUE_CSV: Path = _ROOT / "data" / "raw" / "ISOT" / "True.csv"

    MIN_WORDS: int = 10          # drop articles shorter than this
    VAL_SIZE: float = 0.1
    TEST_SIZE: float = 0.1

    # ---------- Outputs ----------
    OUTPUT_DIR: Path = _ROOT / "outputs"
    # MODELS_DIR: Path = _ROOT / "outputs" / "models"
    RESULTS_DIR: Path = _ROOT / "outputs" / "results"
    # FIGURES_DIR: Path = _ROOT / "outputs" / "figures"

    # ---------- Models ----------
    MODELS: dict[str, str] = {
        "bert": "bert-base-uncased",
        "roberta": "roberta-base",
        "deberta": "microsoft/deberta-v3-base",
    }
    NUM_LABELS: int = 2

    # ---------- Training ----------
    MAX_LEN: int = 256           # use 512 for the final runs if the GPU allows
    EPOCHS: int = 2
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 2e-5
    WEIGHT_DECAY: float = 0.01
    WARMUP_RATIO: float = 0.1

    # ---------- MLflow ----------
    MLFLOW_EXPERIMENT_NAME: str = "fake-news-isot"
    MLFLOW_TRACKING_URI: str = "file:./mlruns"   # change to DagsHub URL later

    # ---------- API keys (optional, not used yet) ----------
    HF_TOKEN: str | None = None          # push models to Hugging Face Hub
    DAGSHUB_TOKEN: str | None = None     # remote MLflow tracking
    # Future: an LLM API key (e.g. GROQ_API_KEY: str | None = None)

    model_config = {
        "env_file": str(_ROOT / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",       # don't crash on unknown variables in .env
    }

    def ensure_dirs(self) -> None:
        """Create output/data folders if they don't exist."""
        for d in (self.RAW_DIR, self.PROCESSED_DIR, self.MODELS_DIR,
                  self.RESULTS_DIR, self.FIGURES_DIR):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
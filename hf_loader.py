"""Download and cache model weights and optional DuckDB assets from Hugging Face Hub."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
from huggingface_hub import hf_hub_download


DEFAULT_CACHE_DIR = Path("artifacts_cache")


def load_hf_artifacts(
    repo_id: str | None = None,
    hf_token: str | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Fetch trained late-delivery risk model and metadata from Hugging Face Hub."""
    repo = repo_id or os.getenv("HF_REPO_ID", "").strip()
    token = hf_token or os.getenv("HF_TOKEN") or None

    if not repo:
        local_model = Path("models/late_delivery_lgbm.joblib")
        local_meta = Path("models/model_metadata.json")
        if local_model.exists() and local_meta.exists():
            return {
                "model": joblib.load(local_model),
                "metadata": json.loads(local_meta.read_text(encoding="utf-8")),
                "source": "local",
            }
        return {"model": None, "metadata": None, "source": "unavailable"}

    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = hf_hub_download(
        repo_id=repo,
        filename="late_delivery_lgbm.joblib",
        token=token,
        local_dir=str(cache_dir),
    )
    meta_path = hf_hub_download(
        repo_id=repo,
        filename="model_metadata.json",
        token=token,
        local_dir=str(cache_dir),
    )
    return {
        "model": joblib.load(model_path),
        "metadata": json.loads(Path(meta_path).read_text(encoding="utf-8")),
        "source": f"hf://{repo}",
    }


def ensure_duckdb_available(
    local_db_path: Path = Path("data/ecommerce.duckdb"),
    repo_id: str | None = None,
    hf_token: str | None = None,
) -> Path:
    """Return local DuckDB path, downloading from Hugging Face Hub if absent."""
    if local_db_path.exists():
        return local_db_path

    repo = repo_id or os.getenv("HF_REPO_ID", "").strip()
    token = hf_token or os.getenv("HF_TOKEN") or None
    if not repo:
        raise FileNotFoundError(
            f"Database not found at {local_db_path}. Run setup_db.py or set HF_REPO_ID."
        )

    local_db_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo,
        filename="ecommerce.duckdb",
        token=token,
        local_dir=str(local_db_path.parent),
    )
    return Path(downloaded)

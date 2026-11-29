from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip("\"'")


def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path
    embedding_model: str = "hashing"
    candidate_limit: int = 5
    use_llm_judge: bool = False
    deepseek_api_key: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    @classmethod
    def from_env(cls) -> "Settings":
        _load_env(PROJECT_ROOT / ".env")
        data_dir = Path(
            os.getenv("TONGPIN_DATA_DIR", str(PROJECT_ROOT / "data"))
        ).expanduser()
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
        try:
            candidate_limit = max(
                1,
                min(
                    int(os.getenv("TONGPIN_CANDIDATE_LIMIT", "5")),
                    20,
                ),
            )
        except ValueError:
            candidate_limit = 5
        return cls(
            data_dir=data_dir.resolve(),
            embedding_model=os.getenv(
                "TONGPIN_EMBEDDING_MODEL",
                "hashing",
            ),
            candidate_limit=candidate_limit,
            use_llm_judge=_bool("TONGPIN_LLM_JUDGE", False),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY") or None,
            deepseek_base_url=os.getenv(
                "DEEPSEEK_BASE_URL",
                "https://api.deepseek.com",
            ).rstrip("/"),
            deepseek_model=os.getenv(
                "DEEPSEEK_MODEL",
                "deepseek-chat",
            ),
        )


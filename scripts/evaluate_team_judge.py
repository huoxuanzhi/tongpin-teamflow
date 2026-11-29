"""Evaluate team task retrieval and evidence judging on the regression set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tongpin.config import Settings
from tongpin.llm import DeepSeekClient
from tongpin.teamflow import TeamFlowStore


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embedding-model",
        default="",
        help="Local sentence-transformers model path/id; blank uses configured value.",
    )
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--llm-judge", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    settings = Settings.from_env()
    completion = None
    if args.llm_judge and settings.deepseek_api_key:
        completion = DeepSeekClient(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            model=settings.deepseek_model,
        )
    store = TeamFlowStore(
        settings.data_dir / "teamflow.sqlite3",
        embedding_model=(
            args.embedding_model.strip()
            or settings.embedding_model
        ),
        candidate_limit=settings.candidate_limit,
        use_llm_judge=args.llm_judge,
        completion_client=completion,
    )
    result = store.evaluation(limit=args.limit)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    passed = (
        result["top1_percent"] >= 85
        and result["recall_percent"] >= 95
        and result["kind_percent"] >= 80
        and result["positive_progress_percent"] >= 85
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())



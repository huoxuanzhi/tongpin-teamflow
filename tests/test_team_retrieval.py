import json
import tempfile
import unittest
from pathlib import Path

from tongpin.team_retrieval import (
    HashingEmbeddingProvider,
    cosine,
)
from tongpin.teamflow import TeamFlowStore


class FakeJudgeClient:
    def __init__(self, payload: object):
        self.payload = payload

    def complete(self, *, system: str, user: str) -> str:
        if isinstance(self.payload, str):
            return self.payload
        return json.dumps(self.payload, ensure_ascii=False)


class TeamRetrievalTests(unittest.TestCase):
    def test_hashing_embeddings_are_deterministic_and_normalized(self) -> None:
        provider = HashingEmbeddingProvider()
        first, second = provider.embed_many(
            ["房间同步已经跑通", "断线重连还有风险"]
        )

        self.assertEqual(first, provider.embed_many(["房间同步已经跑通"])[0])
        self.assertAlmostEqual(1.0, cosine(first, first), places=6)
        self.assertLess(cosine(first, second), 1.0)

    def test_ingestion_records_candidate_retrieval_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = TeamFlowStore(Path(temp_dir) / "team.sqlite3")
            result = store.ingest_message(
                thread_id="th_lead_tech",
                sender_id="m_tech",
                raw_text=(
                    "登录和房间同步已经跑通，连续切换 3 个房间没有白屏。"
                ),
            )

            self.assertEqual("t_demo", result["task_id"])
            self.assertIn("t_demo", result["candidate_task_ids"])
            self.assertEqual(5, len(result["candidate_task_ids"]))
            self.assertGreater(result["retrieval_score"], 0)
            with store._connect() as connection:
                cached = connection.execute(
                    "SELECT COUNT(*) AS count FROM tf_embedding_cache"
                ).fetchone()["count"]
            self.assertGreater(cached, 0)

    def test_llm_judge_uses_candidate_and_persists_provider(self) -> None:
        payload = {
            "task_id": "t_demo",
            "kind": "delivered",
            "claim": "登录到房间切换的连续演示路径已经跑通。",
            "relevance": 0.92,
            "evidence_strength": 0.9,
            "intent_strength": 0.95,
            "goal_fit": 0.91,
            "confidence": 0.9,
            "progress_delta": 0.2,
            "reason": "消息描述了连续切换房间的实际交付结果。",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            store = TeamFlowStore(
                Path(temp_dir) / "team.sqlite3",
                use_llm_judge=True,
                completion_client=FakeJudgeClient(payload),
            )
            result = store.ingest_message(
                thread_id="th_lead_tech",
                sender_id="m_tech",
                raw_text=(
                    "登录和房间同步已经跑通，连续切换 3 个房间没有白屏。"
                ),
            )

            self.assertEqual("t_demo", result["task_id"])
            self.assertTrue(result["judge_provider"].startswith("llm:"))
            pending = store.list_pending()[0]
            self.assertTrue(pending["judge_provider"].startswith("llm:"))
            self.assertGreater(pending["retrieval_percent"], 0)

    def test_invalid_llm_output_falls_back_to_rule_judge(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = TeamFlowStore(
                Path(temp_dir) / "team.sqlite3",
                use_llm_judge=True,
                completion_client=FakeJudgeClient("not-json"),
            )
            result = store.ingest_message(
                thread_id="th_lead_tech",
                sender_id="m_tech",
                raw_text="房间同步已经跑通，连续演示没有白屏。",
            )

            self.assertEqual("rule-v1", result["judge_provider"])
            self.assertEqual("t_demo", result["task_id"])


if __name__ == "__main__":
    unittest.main()



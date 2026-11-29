"""Persistent store and evidence pipeline for the small-team workspace."""
from __future__ import annotations

import json
import logging
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from .team_alignment import (
    KIND_LABELS,
    judge_message,
    weighted_progress,
)
from .team_eval import run_team_evaluation
from .team_judge import TeamJudgeError, judge_with_llm
from .team_retrieval import (
    Candidate,
    HashingEmbeddingProvider,
    build_embedding_provider,
    retrieve_candidates,
    stable_text_hash,
    task_text,
)


LOGGER = logging.getLogger("tongpin.teamflow")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_urlsafe(10)}"


TEAM_SCHEMA = """
CREATE TABLE IF NOT EXISTS tf_members (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role_label TEXT NOT NULL,
    initials TEXT NOT NULL,
    color TEXT NOT NULL,
    status_text TEXT NOT NULL DEFAULT '在线'
);

CREATE TABLE IF NOT EXISTS tf_projects (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    objective TEXT NOT NULL,
    success_criteria TEXT NOT NULL,
    leader_id TEXT NOT NULL REFERENCES tf_members(id),
    due_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tf_tasks (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES tf_projects(id),
    title TEXT NOT NULL,
    definition_of_done TEXT NOT NULL,
    next_action TEXT NOT NULL,
    owner_id TEXT NOT NULL REFERENCES tf_members(id),
    weight REAL NOT NULL,
    ordinal INTEGER NOT NULL,
    due_at TEXT NOT NULL,
    keywords_json TEXT NOT NULL DEFAULT '[]',
    planned_progress REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS tf_threads (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES tf_projects(id),
    title TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'direct',
    participant_ids_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tf_messages (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES tf_projects(id),
    thread_id TEXT NOT NULL REFERENCES tf_threads(id),
    sender_id TEXT NOT NULL REFERENCES tf_members(id),
    raw_text TEXT NOT NULL,
    sent_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'manual',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tf_extractions (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES tf_projects(id),
    message_id TEXT NOT NULL REFERENCES tf_messages(id),
    task_id TEXT NOT NULL REFERENCES tf_tasks(id),
    kind TEXT NOT NULL,
    claim TEXT NOT NULL,
    confidence REAL NOT NULL,
    relevance REAL NOT NULL,
    evidence_strength REAL NOT NULL,
    goal_fit REAL NOT NULL,
    progress_delta REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    reason TEXT NOT NULL DEFAULT '',
    source_span TEXT NOT NULL DEFAULT '',
    reviewed_at TEXT,
    reviewed_by TEXT,
    synced_at TEXT,
    valid_from TEXT,
    valid_to TEXT,
    supersedes_id TEXT REFERENCES tf_extractions(id),
    superseded_by TEXT REFERENCES tf_extractions(id),
    version_group TEXT NOT NULL DEFAULT '',
    candidate_task_ids_json TEXT NOT NULL DEFAULT '[]',
    retrieval_score REAL NOT NULL DEFAULT 0,
    judge_provider TEXT NOT NULL DEFAULT 'rule-v1',
    judge_version TEXT NOT NULL DEFAULT 'rule-v1',
    judge_raw_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tf_delivery_receipts (
    id TEXT PRIMARY KEY,
    extraction_id TEXT NOT NULL REFERENCES tf_extractions(id),
    member_id TEXT NOT NULL REFERENCES tf_members(id),
    delivered_at TEXT NOT NULL,
    acknowledged_at TEXT,
    UNIQUE(extraction_id, member_id)
);

CREATE TABLE IF NOT EXISTS tf_embedding_cache (
    scope TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    model TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    vector_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (scope, cache_key, model, text_hash)
);

CREATE INDEX IF NOT EXISTS idx_tf_messages_thread
ON tf_messages (thread_id, sent_at);

CREATE INDEX IF NOT EXISTS idx_tf_extractions_status
ON tf_extractions (status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_tf_extractions_task
ON tf_extractions (task_id, status);

CREATE INDEX IF NOT EXISTS idx_tf_delivery_receipts_extraction
ON tf_delivery_receipts (extraction_id, member_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ago(**kwargs: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(**kwargs)).isoformat()


def _loads(raw: str, fallback: Any) -> Any:
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return fallback


def _minutes_between(start: str, end: str | None = None) -> int | None:
    try:
        start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)
        end_dt = (
            datetime.fromisoformat(str(end).replace("Z", "+00:00"))
            if end
            else datetime.now(timezone.utc)
        )
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None
    return max(0, int((end_dt - start_dt).total_seconds() // 60))


def _duration_label(start: str, end: str | None = None) -> str:
    minutes = _minutes_between(start, end)
    if minutes is None:
        return "刚刚"
    if minutes < 60:
        return f"{max(1, minutes)} 分钟"
    hours, remainder = divmod(minutes, 60)
    if hours < 24:
        return f"{hours} 小时 {remainder} 分" if remainder else f"{hours} 小时"
    days, remainder_hours = divmod(hours, 24)
    return (
        f"{days} 天 {remainder_hours} 小时"
        if remainder_hours
        else f"{days} 天"
    )


def _valid_now(valid_to: str | None) -> bool:
    if not valid_to:
        return True
    try:
        parsed = datetime.fromisoformat(str(valid_to).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return True
    return parsed > datetime.now(timezone.utc)


class TeamFlowStore:
    """SQLite-backed workflow with immutable source messages and reviewable AI claims."""

    def __init__(
        self,
        db_path: Path,
        *,
        embedding_model: str = "hashing",
        candidate_limit: int = 5,
        use_llm_judge: bool = False,
        completion_client: Any | None = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.candidate_limit = max(1, min(int(candidate_limit), 20))
        self.embedding_provider = build_embedding_provider(embedding_model)
        self._embedding_fallback = False
        self.llm_judge_enabled = bool(
            use_llm_judge
            and completion_client is not None
            and hasattr(completion_client, "complete")
        )
        self.completion_client = completion_client
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(TEAM_SCHEMA)
            self._migrate_schema(connection)
        self.seed_demo()
        self._ensure_demo_timeline()

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        columns = {
            str(row["name"])
            for row in connection.execute(f"PRAGMA table_info({table})")
        }
        if column not in columns:
            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
            )

    def _migrate_schema(self, connection: sqlite3.Connection) -> None:
        self._ensure_column(
            connection,
            "tf_tasks",
            "planned_progress",
            "REAL NOT NULL DEFAULT 0",
        )
        for column, definition in {
            "valid_from": "TEXT",
            "valid_to": "TEXT",
            "supersedes_id": "TEXT REFERENCES tf_extractions(id)",
            "superseded_by": "TEXT REFERENCES tf_extractions(id)",
            "version_group": "TEXT NOT NULL DEFAULT ''",
            "candidate_task_ids_json": "TEXT NOT NULL DEFAULT '[]'",
            "retrieval_score": "REAL NOT NULL DEFAULT 0",
            "judge_provider": "TEXT NOT NULL DEFAULT 'rule-v1'",
            "judge_version": "TEXT NOT NULL DEFAULT 'rule-v1'",
            "judge_raw_json": "TEXT NOT NULL DEFAULT '{}'",
        }.items():
            self._ensure_column(
                connection,
                "tf_extractions",
                column,
                definition,
            )
        connection.execute(
            """
            UPDATE tf_extractions
            SET valid_from = COALESCE(
                valid_from,
                (SELECT sent_at FROM tf_messages m WHERE m.id = message_id),
                created_at
            )
            WHERE valid_from IS NULL OR valid_from = ''
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_tf_extractions_version
            ON tf_extractions (version_group, valid_from)
            """
        )

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    def seed_demo(self) -> None:
        with self._connect() as connection:
            count = connection.execute(
                "SELECT COUNT(*) AS count FROM tf_projects"
            ).fetchone()
            if count and int(count["count"]):
                return
            project_id = "tfp_demo"
            now = _now()
            members = [
                ("m_lead", "林舟", "队长", "LZ", "coral", "在线"),
                ("m_tech", "陈默", "技术", "CM", "blue", "专注中"),
                ("m_design", "周柠", "设计", "ZN", "violet", "在线"),
                ("m_ops", "唐可", "运营", "TK", "green", "外出"),
            ]
            connection.executemany(
                """
                INSERT INTO tf_members
                (id, name, role_label, initials, color, status_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                members,
            )
            connection.execute(
                """
                INSERT INTO tf_projects (
                    id, title, objective, success_criteria, leader_id,
                    due_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    "青禾校赛小队",
                    "12 月 18 日前，让评委在 8 分钟内看懂从发现信息差到组队推进的完整闭环，并争取一个试点班级。",
                    "评委能在无讲解提示下复述产品闭环；现场演示连续切换 3 个任务不中断；队长能看到每个关键决定是否已同步到所有受影响成员。",
                    "m_lead",
                    "2026-12-18T18:00:00+08:00",
                    now,
                ),
            )
            task_rows = [
                (
                    "t_position",
                    project_id,
                    "产品定位与验收口径",
                    "一句话说清“不是学校管理系统，而是小队作战台”，并把 8 分钟路演验收标准固化为可检查的 4 条。",
                    "把首页首屏改成目标、进度、卡点三件事。",
                    "m_lead",
                    0.18,
                    1,
                    "2026-12-03T22:00:00+08:00",
                    ["定位", "小队", "作战台", "目标", "验收", "路演", "8 分钟", "学校管理系统"],
                ),
                (
                    "t_demo",
                    project_id,
                    "可连续演示的核心闭环",
                    "登录、房间同步、任务进度、证据抽屉可以连续演示 8 分钟；任何断线都有一秒内可解释的恢复路径。",
                    "把断线重连空窗压到 1 秒内，或将风险页写入演示脚本。",
                    "m_tech",
                    0.32,
                    2,
                    "2026-12-08T22:00:00+08:00",
                    ["房间同步", "登录", "断线", "重连", "演示", "状态机", "任务详情", "字段"],
                ),
                (
                    "t_visual",
                    project_id,
                    "视觉系统与游戏化进度",
                    "完成首页、任务详情、证据抽屉三屏；进度像关卡推进一样可读，不退回 KPI 仪表盘。",
                    "补齐 375px 移动端，并验证证据按钮不挤压。",
                    "m_design",
                    0.16,
                    3,
                    "2026-12-06T22:00:00+08:00",
                    ["主视觉", "游戏", "进度", "关卡", "首页", "任务详情", "移动端", "证据"],
                ),
                (
                    "t_pilot",
                    project_id,
                    "试点与数据证据",
                    "确定一个 24 人试点班和 4 个核心指标；拿到可脱敏展示的埋点说明与对照安排。",
                    "补齐一页埋点说明并约到周二下午试点。",
                    "m_ops",
                    0.22,
                    4,
                    "2026-12-10T22:00:00+08:00",
                    ["试点", "班级", "埋点", "指标", "组队完成率", "任务响应", "信息时差", "活跃"],
                ),
                (
                    "t_pitch",
                    project_id,
                    "路演叙事与材料",
                    "完成 6 分钟主讲稿和 2 分钟问答；故事线必须包含“发现信息差、私聊被抽取、进度可见、决策同步”。",
                    "周四晚 9 点完成第一次全员完整彩排。",
                    "m_lead",
                    0.12,
                    5,
                    "2026-12-12T22:00:00+08:00",
                    ["路演", "故事线", "彩排", "材料", "评委", "问答", "主讲稿"],
                ),
            ]
            connection.executemany(
                """
                INSERT INTO tf_tasks (
                    id, project_id, title, definition_of_done, next_action,
                    owner_id, weight, ordinal, due_at, keywords_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (*row[:9], json.dumps(row[9], ensure_ascii=False))
                    for row in task_rows
                ],
            )
            threads = [
                ("th_lead_tech", project_id, "队长 × 技术", "direct", ["m_lead", "m_tech"]),
                ("th_lead_design", project_id, "队长 × 设计", "direct", ["m_lead", "m_design"]),
                ("th_tech_ops", project_id, "技术 × 运营", "direct", ["m_tech", "m_ops"]),
                ("th_tech_design", project_id, "技术 × 设计", "direct", ["m_tech", "m_design"]),
                ("th_all", project_id, "全员群聊", "group", ["m_lead", "m_tech", "m_design", "m_ops"]),
            ]
            connection.executemany(
                """
                INSERT INTO tf_threads
                (id, project_id, title, kind, participant_ids_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (thread_id, pid, title, kind, json.dumps(parts, ensure_ascii=False))
                    for thread_id, pid, title, kind, parts in threads
                ],
            )
            messages = [
                ("msg_01", project_id, "th_lead_tech", "m_tech", "房间同步已经跑通，单机演示没问题。但断线重连还有 3 秒空窗，评委连续切两次房间会露馅。今天先把状态机压住，不再加新入口。", _ago(hours=50)),
                ("msg_02", project_id, "th_lead_tech", "m_lead", "路演必须压在 8 分钟。只保留“发现信息差→私聊被抽取→任务进度可见→一键同步”这一条线。其他功能都从演示里拿掉。", _ago(hours=47)),
                ("msg_03", project_id, "th_tech_ops", "m_tech", "指标体系先砍到 4 个：组队完成率、任务响应时长、信息时差、周活跃。埋点名我今天给，明天能接。", _ago(hours=26)),
                ("msg_04", project_id, "th_tech_ops", "m_ops", "试点班改成 24 人，周二下午能来，班长同意做对照。我缺一页埋点说明，给完我就去约老师。", _ago(hours=8)),
                ("msg_05", project_id, "th_lead_design", "m_design", "主视觉定了。深墨绿做底，但不要满屏渐变；进度用关卡推进，不用 KPI 仪表盘。今晚出首页和任务详情两屏。", _ago(hours=34)),
                ("msg_06", project_id, "th_lead_design", "m_lead", "标题别写学校管理系统，直接写小队作战台。第一屏要让评委看到目标、进度和谁卡住了。验收就按这个看。", _ago(hours=29)),
                ("msg_07", project_id, "th_lead_design", "m_design", "任务详情第二屏已经按“结论在上、证据在下”排完，进度环和证据抽屉都能点。明早补移动端。", _ago(hours=5)),
                ("msg_08", project_id, "th_all", "m_lead", "周四晚上 9 点第一次完整彩排，全员到。现在缺的不是功能，是每个人对同一件事的最新版本。明晚前把各自掌握的变化回我。", _ago(hours=12)),
                ("msg_09", project_id, "th_all", "m_ops", "路演故事线 v2 已发群：发现信息差、私聊被抽取、进度可见、决策同步。评委提问点我准备了 6 个。", _ago(hours=4)),
                ("msg_10", project_id, "th_tech_design", "m_design", "任务详情字段我按 claim / evidence / change / owner 四层给你，默认只显示结论和差值，原始消息收进抽屉。", _ago(hours=20)),
                ("msg_11", project_id, "th_tech_design", "m_tech", "收到，接口不改了。你有新增字段先在群里说，别直接改结构。", _ago(hours=19)),
                ("msg_12", project_id, "th_lead_tech", "m_lead", "如果重连空窗压不到 1 秒，就在演示脚本里主动切镜头，但必须提前写在风险页，不能现场解释。", _ago(hours=3)),
                ("msg_13", project_id, "th_tech_ops", "m_tech", "埋点如果直接接真实班级数据，账号隔离还要再加一天。演示版可以先只用脱敏假数据。", _ago(minutes=90)),
                ("msg_14", project_id, "th_lead_design", "m_design", "移动端进度环在 375 宽会挤，我建议把证据按钮改成图标，文案放抽屉里。", _ago(minutes=35)),
            ]
            connection.executemany(
                """
                INSERT INTO tf_messages (
                    id, project_id, thread_id, sender_id, raw_text,
                    sent_at, source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'seed', ?)
                """,
                [(*message, now) for message in messages],
            )
            extractions = [
                ("ext_01", project_id, "msg_01", "t_demo", "delivered", "房间同步已跑通，单机演示路径可连续走通。", 0.94, 0.91, 0.96, 0.93, 0.30, "accepted", "明确交付结果，且有可验证的演示边界。", _ago(hours=49), None),
                ("ext_02", project_id, "msg_01", "t_demo", "blocker", "断线重连仍存在 3 秒空窗。", 0.95, 0.96, 0.94, 0.95, 0.00, "accepted", "阻塞信息与演示验收直接相关。", _ago(hours=49), _ago(hours=40)),
                ("ext_03", project_id, "msg_02", "t_position", "decision", "路演收敛为“发现信息差→私聊抽取→进度可见→一键同步”一条主线。", 0.91, 0.87, 0.88, 0.89, 0.22, "accepted", "队长明确决定演示边界和取舍。", _ago(hours=46), _ago(hours=40)),
                ("ext_04", project_id, "msg_02", "t_demo", "decision", "其他功能移出演示，只保留连续闭环路径。", 0.9, 0.88, 0.86, 0.88, 0.14, "accepted", "缩小范围会直接改变核心闭环的完成定义。", _ago(hours=46), _ago(hours=40)),
                ("ext_05", project_id, "msg_03", "t_pilot", "decision", "试点指标确定为组队完成率、任务响应时长、信息时差、周活跃 4 项。", 0.92, 0.88, 0.92, 0.9, 0.23, "accepted", "指标冻结是试点可验收的关键决定。", _ago(hours=25), None),
                ("ext_06", project_id, "msg_04", "t_pilot", "delivered", "试点班确定为 24 人，周二下午可参与，并安排对照。", 0.91, 0.89, 0.92, 0.9, 0.18, "accepted", "已获得班级规模和时段承诺。", _ago(hours=7), None),
                ("ext_07", project_id, "msg_05", "t_visual", "decision", "主视觉定为深墨绿底，进度采用关卡而非 KPI 仪表盘。", 0.93, 0.9, 0.93, 0.92, 0.33, "accepted", "视觉方向与产品定位高度一致。", _ago(hours=33), _ago(hours=28)),
                ("ext_08", project_id, "msg_06", "t_position", "decision", "对外定位统一为“小队作战台”，首屏展示目标、进度和卡点。", 0.96, 0.94, 0.95, 0.95, 0.26, "accepted", "直接改写对外定位和首屏验收标准。", _ago(hours=28), _ago(hours=26)),
                ("ext_09", project_id, "msg_07", "t_visual", "delivered", "任务详情已完成结论与证据分层，进度环和证据抽屉可用。", 0.94, 0.91, 0.95, 0.93, 0.33, "accepted", "有明确页面交付和交互结果。", _ago(hours=4), _ago(hours=3)),
                ("ext_10", project_id, "msg_08", "t_pitch", "commitment", "周四晚 9 点进行第一次全员完整彩排。", 0.9, 0.86, 0.9, 0.88, 0.18, "accepted", "时间点和参与范围明确。", _ago(hours=11), _ago(hours=10)),
                ("ext_11", project_id, "msg_09", "t_pitch", "delivered", "路演故事线 v2 已交付，并包含六个评委问答点。", 0.91, 0.9, 0.92, 0.9, 0.14, "accepted", "交付物和问答准备均有明确结果。", _ago(hours=3), _ago(hours=2)),
                ("ext_12", project_id, "msg_10", "t_demo", "decision", "任务详情接口字段冻结为 claim / evidence / change / owner 四层。", 0.9, 0.86, 0.91, 0.89, 0.14, "accepted", "跨设计与技术的字段契约已明确。", _ago(hours=19), None),
                ("ext_13", project_id, "msg_12", "t_demo", "decision", "重连空窗不达 1 秒时，风险必须写入演示脚本并提前转镜头。", 0.91, 0.87, 0.9, 0.89, 0.14, "accepted", "形成可在彩排中验证的备选方案。", _ago(hours=2), _ago(hours=1)),
                ("ext_14", project_id, "msg_13", "t_pilot", "blocker", "真实班级数据接入会增加一天账号隔离工作。", 0.9, 0.86, 0.91, 0.89, 0.00, "pending", "需要确认是否坚持真实数据，还是使用脱敏演示数据。", _ago(minutes=89), None),
                ("ext_15", project_id, "msg_14", "t_visual", "blocker", "375px 宽度下进度环与证据按钮存在挤压风险。", 0.86, 0.82, 0.88, 0.85, 0.00, "pending", "移动端可用性风险，等待设计确认替代方案。", _ago(minutes=34), None),
            ]
            connection.executemany(
                """
                INSERT INTO tf_extractions (
                    id, project_id, message_id, task_id, kind, claim,
                    confidence, relevance, evidence_strength, goal_fit,
                    progress_delta, status, reason, source_span,
                    created_at, synced_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?)
                """,
                extractions,
            )

    def _ensure_demo_timeline(self) -> None:
        """Add a small fact chain so temporal behavior is visible in the demo."""

        with self._connect() as connection:
            project = connection.execute(
                "SELECT id FROM tf_projects WHERE id = 'tfp_demo'"
            ).fetchone()
            if project is None:
                return
            now = _now()
            sent_at = _ago(minutes=28)
            connection.execute(
                """
                UPDATE tf_tasks
                SET planned_progress = CASE id
                    WHEN 't_position' THEN 0.78
                    WHEN 't_demo' THEN 0.68
                    WHEN 't_visual' THEN 0.70
                    WHEN 't_pilot' THEN 0.60
                    WHEN 't_pitch' THEN 0.45
                    ELSE planned_progress
                END
                WHERE project_id = 'tfp_demo' AND planned_progress = 0
                """
            )
            connection.execute(
                """
                UPDATE tf_tasks
                SET keywords_json = CASE id
                    WHEN 't_demo' THEN ?
                    WHEN 't_pitch' THEN ?
                    ELSE keywords_json
                END
                WHERE id IN ('t_demo', 't_pitch')
                """,
                (
                    json.dumps(
                        [
                            "房间同步",
                            "登录",
                            "断线",
                            "重连",
                            "演示",
                            "状态机",
                            "任务详情",
                            "字段",
                            "接口",
                            "契约",
                            "valid_to",
                        ],
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        [
                            "路演",
                            "故事线",
                            "彩排",
                            "材料",
                            "评委",
                            "问答",
                            "主讲稿",
                            "开场",
                            "8 分钟",
                        ],
                        ensure_ascii=False,
                    ),
                ),
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO tf_messages (
                    id, project_id, thread_id, sender_id, raw_text,
                    sent_at, source, created_at
                ) VALUES (
                    'msg_15', 'tfp_demo', 'th_tech_design', 'm_tech',
                    '任务详情契约更新：四层字段之外再加 source_span 和 valid_to，旧四层契约从今天 18:00 起作废。我已按新结构给设计，队长那边需要补同步。',
                    ?, 'seed', ?
                )
                """,
                (sent_at, now),
            )
            stored_message = connection.execute(
                "SELECT sent_at FROM tf_messages WHERE id = 'msg_15'"
            ).fetchone()
            if stored_message is not None:
                sent_at = str(stored_message["sent_at"])
            connection.execute(
                """
                INSERT OR IGNORE INTO tf_extractions (
                    id, project_id, message_id, task_id, kind, claim,
                    confidence, relevance, evidence_strength, goal_fit,
                    progress_delta, status, reason, source_span,
                    synced_at, valid_from, version_group, supersedes_id,
                    created_at
                ) VALUES (
                    'ext_16', 'tfp_demo', 'msg_15', 't_demo', 'decision',
                    '任务详情事实契约升级为六层，并明确旧四层在 18:00 失效。',
                    0.93, 0.91, 0.94, 0.92, 0.04, 'accepted',
                    '新契约替代旧字段冻结决定，并明确了生效边界。',
                    '', NULL, ?, 't_demo.contract', 'ext_12', ?
                )
                """,
                (sent_at, now),
            )
            connection.execute(
                """
                UPDATE tf_extractions
                SET superseded_by = 'ext_16',
                    valid_to = ?,
                    version_group = 't_demo.contract'
                WHERE id = 'ext_12'
                  AND (superseded_by IS NULL OR superseded_by = '')
                """,
                (sent_at,),
            )
            connection.execute(
                """
                UPDATE tf_extractions
                SET valid_from = COALESCE(valid_from, ?)
                WHERE id = 'ext_16'
                """,
                (sent_at,),
            )
            connection.execute(
                """
                UPDATE tf_extractions
                SET candidate_task_ids_json = ?,
                    retrieval_score = CASE task_id
                        WHEN 't_demo' THEN 0.86
                        WHEN 't_position' THEN 0.82
                        WHEN 't_pilot' THEN 0.79
                        WHEN 't_visual' THEN 0.76
                        ELSE 0.72
                    END,
                    judge_provider = CASE
                        WHEN judge_provider = '' THEN 'rule-v1'
                        ELSE judge_provider
                    END
                WHERE project_id = 'tfp_demo'
                  AND (candidate_task_ids_json IS NULL
                       OR candidate_task_ids_json = ''
                       OR candidate_task_ids_json = '[]')
                """,
                (
                    json.dumps(
                        [
                            "t_demo",
                            "t_position",
                            "t_pilot",
                            "t_visual",
                            "t_pitch",
                        ],
                        ensure_ascii=False,
                    ),
                ),
            )

    def _fallback_embedding_provider(self) -> HashingEmbeddingProvider:
        if not isinstance(
            self.embedding_provider,
            HashingEmbeddingProvider,
        ):
            LOGGER.warning(
                "Team embedding model unavailable; using hashing fallback.",
                exc_info=True,
            )
        self.embedding_provider = HashingEmbeddingProvider()
        self._embedding_fallback = True
        return self.embedding_provider

    def _cached_embeddings(
        self,
        connection: sqlite3.Connection,
        *,
        scope: str,
        items: list[tuple[str, str]],
    ) -> list[list[float]]:
        model = self.embedding_provider.name
        results: list[list[float] | None] = [None] * len(items)
        missing: list[tuple[int, str, str]] = []
        for index, (cache_key, text) in enumerate(items):
            text_hash = stable_text_hash(text)
            row = connection.execute(
                """
                SELECT vector_json FROM tf_embedding_cache
                WHERE scope = ? AND cache_key = ? AND model = ?
                  AND text_hash = ?
                """,
                (scope, cache_key, model, text_hash),
            ).fetchone()
            if row is not None:
                vector = _loads(str(row["vector_json"]), [])
                if isinstance(vector, list) and vector:
                    results[index] = [float(value) for value in vector]
                    continue
            missing.append((index, cache_key, text))
        if missing:
            try:
                vectors = self.embedding_provider.embed_many(
                    [text for _, _, text in missing]
                )
            except Exception:
                provider = self._fallback_embedding_provider()
                model = provider.name
                vectors = provider.embed_many(
                    [text for _, _, text in missing]
                )
            if len(vectors) != len(missing):
                raise RuntimeError("Embedding provider returned wrong count.")
            now = _now()
            for (index, cache_key, text), vector in zip(missing, vectors):
                results[index] = vector
                connection.execute(
                    """
                    INSERT OR REPLACE INTO tf_embedding_cache (
                        scope, cache_key, model, text_hash,
                        vector_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scope,
                        cache_key,
                        model,
                        stable_text_hash(text),
                        json.dumps(vector),
                        now,
                    ),
                )
        return [vector or [] for vector in results]

    def _retrieve_task_candidates(
        self,
        message: str,
        *,
        tasks: list[dict[str, Any]],
        project: dict[str, Any],
    ) -> tuple[list[Candidate], str]:
        if not tasks:
            return [], self.embedding_provider.name
        with self._connect() as connection:
            task_vectors = self._cached_embeddings(
                connection,
                scope="task",
                items=[
                    (str(task["id"]), task_text(task))
                    for task in tasks
                ],
            )
            objective_vector = self._cached_embeddings(
                connection,
                scope="project",
                items=[
                    (
                        str(project["id"]),
                        str(project.get("objective") or ""),
                    )
                ],
            )[0]
            message_vector = self._cached_embeddings(
                connection,
                scope="message",
                items=[("incoming", message)],
            )[0]
        candidates = retrieve_candidates(
            message,
            tasks=tasks,
            objective=str(project.get("objective") or ""),
            message_vector=message_vector,
            task_vectors={
                str(task["id"]): vector
                for task, vector in zip(tasks, task_vectors)
            },
            objective_vector=objective_vector,
            limit=self.candidate_limit,
        )
        return candidates, self.embedding_provider.name

    def retrieve_candidates_for_message(
        self,
        message: str,
    ) -> tuple[list[Candidate], str]:
        project = self.get_project()
        if project is None:
            return [], self.embedding_provider.name
        tasks = self.list_tasks(str(project["id"]))
        return self._retrieve_task_candidates(
            message,
            tasks=tasks,
            project=project,
        )

    def evaluation(self, *, limit: int = 3) -> dict[str, Any]:
        return run_team_evaluation(self, limit=limit)

    def _accepted_by_task(
        self,
        connection: sqlite3.Connection,
        task_id: str,
    ) -> dict[str, float]:
        row = connection.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN status = 'accepted'
                    THEN progress_delta ELSE 0 END), 0) AS progress,
                SUM(CASE WHEN status = 'accepted' THEN 1 ELSE 0 END) AS accepted_count,
                SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending_count,
                SUM(CASE WHEN status = 'accepted' AND synced_at IS NULL
                    THEN 1 ELSE 0 END) AS unsynced_count
            FROM tf_extractions
            WHERE task_id = ?
            """,
            (task_id,),
        ).fetchone()
        progress = min(1.0, max(0.0, float(row["progress"] or 0)))
        return {
            "progress": progress,
            "accepted_count": int(row["accepted_count"] or 0),
            "pending_count": int(row["pending_count"] or 0),
            "unsynced_count": int(row["unsynced_count"] or 0),
        }

    @staticmethod
    def _task_stage(progress: float) -> str:
        if progress >= 1:
            return "已达标"
        if progress >= 0.7:
            return "收口中"
        if progress >= 0.4:
            return "已过半"
        if progress > 0:
            return "推进中"
        return "未启动"

    def _enrich_task(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
    ) -> dict[str, Any]:
        task = dict(row)
        task["keywords"] = _loads(str(task.pop("keywords_json", "[]")), [])
        metrics = self._accepted_by_task(connection, str(task["id"]))
        task.update(metrics)
        task["progress_percent"] = round(task["progress"] * 100)
        task["planned_progress"] = min(
            1.0,
            max(0.0, float(task.get("planned_progress") or 0)),
        )
        task["planned_percent"] = round(task["planned_progress"] * 100)
        task["deviation_percent"] = (
            task["progress_percent"] - task["planned_percent"]
        )
        task["deviation"] = task["deviation_percent"] / 100
        task["schedule_state"] = (
            "领先计划"
            if task["deviation_percent"] >= 3
            else "符合计划"
            if task["deviation_percent"] >= -3
            else "落后计划"
        )
        task["weight_percent"] = round(float(task["weight"]) * 100)
        task["contribution"] = round(float(task["weight"]) * task["progress"], 4)
        task["contribution_percent"] = round(task["contribution"] * 100, 1)
        task["stage"] = self._task_stage(float(task["progress"]))
        return task

    def get_project(self) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT p.*, m.name AS leader_name, m.role_label AS leader_role
                FROM tf_projects p
                JOIN tf_members m ON m.id = p.leader_id
                ORDER BY p.created_at DESC LIMIT 1
                """
            ).fetchone()
        return self._row(row)

    def list_members(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM tf_members ORDER BY rowid"
            ).fetchall()
        return [dict(row) for row in rows]

    def update_project_settings(
        self,
        *,
        project_id: str,
        title: str,
        objective: str,
        success_criteria: str,
        due_at: str,
    ) -> None:
        clean_title = " ".join(title.split())[:80]
        clean_objective = " ".join(objective.split())[:500]
        clean_criteria = " ".join(success_criteria.split())[:1000]
        clean_due = " ".join(due_at.split())[:40]
        if not clean_title or not clean_objective or not clean_due:
            raise ValueError("项目名称、北极星目标和截止时间不能为空。")
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE tf_projects
                SET title = ?, objective = ?, success_criteria = ?, due_at = ?
                WHERE id = ?
                """,
                (
                    clean_title,
                    clean_objective,
                    clean_criteria,
                    clean_due,
                    project_id,
                ),
            )
        if not cursor.rowcount:
            raise ValueError("项目不存在。")

    def add_member(
        self,
        *,
        name: str,
        role_label: str,
    ) -> dict[str, Any]:
        clean_name = " ".join(name.split())[:30]
        clean_role = " ".join(role_label.split())[:30]
        if not clean_name or not clean_role:
            raise ValueError("成员姓名和角色不能为空。")
        colors = ["coral", "blue", "violet", "green", "amber", "teal"]
        member_id = _new_id("m")
        with self._connect() as connection:
            count = int(
                connection.execute(
                    "SELECT COUNT(*) AS count FROM tf_members"
                ).fetchone()["count"]
            )
            connection.execute(
                """
                INSERT INTO tf_members (
                    id, name, role_label, initials, color, status_text
                ) VALUES (?, ?, ?, ?, ?, '在线')
                """,
                (
                    member_id,
                    clean_name,
                    clean_role,
                    clean_name[:2],
                    colors[count % len(colors)],
                ),
            )
        return {
            "id": member_id,
            "name": clean_name,
            "role_label": clean_role,
        }

    @staticmethod
    def _normalize_task_weights(
        connection: sqlite3.Connection,
        project_id: str,
    ) -> None:
        rows = connection.execute(
            """
            SELECT id, weight FROM tf_tasks
            WHERE project_id = ? ORDER BY ordinal
            """,
            (project_id,),
        ).fetchall()
        total = sum(max(0.0, float(row["weight"] or 0)) for row in rows)
        if not rows or total <= 0:
            return
        for row in rows:
            weight = max(0.0, float(row["weight"] or 0)) / total
            connection.execute(
                "UPDATE tf_tasks SET weight = ? WHERE id = ?",
                (round(weight, 6), row["id"]),
            )

    def update_task_settings(
        self,
        *,
        project_id: str,
        tasks: list[dict[str, Any]],
    ) -> None:
        if not tasks:
            raise ValueError("至少需要一个任务。")
        with self._connect() as connection:
            existing = {
                str(row["id"])
                for row in connection.execute(
                    "SELECT id FROM tf_tasks WHERE project_id = ?",
                    (project_id,),
                )
            }
            for task in tasks:
                task_id = str(task.get("id") or "")
                if task_id not in existing:
                    raise ValueError("任务不属于当前项目。")
                title = " ".join(str(task.get("title") or "").split())[:100]
                definition = " ".join(
                    str(task.get("definition_of_done") or "").split()
                )[:1000]
                next_action = " ".join(
                    str(task.get("next_action") or "").split()
                )[:500]
                owner_id = str(task.get("owner_id") or "")
                due_at = " ".join(str(task.get("due_at") or "").split())[:40]
                weight = max(0.0, float(task.get("weight") or 0))
                planned = max(
                    0.0,
                    min(1.0, float(task.get("planned_progress") or 0)),
                )
                keywords = [
                    " ".join(str(item).split())
                    for item in str(task.get("keywords") or "").split(",")
                    if str(item).strip()
                ][:20]
                if not title or not definition or not owner_id or weight <= 0:
                    raise ValueError("任务名称、验收定义、负责人和权重不能为空。")
                owner = connection.execute(
                    "SELECT id FROM tf_members WHERE id = ?",
                    (owner_id,),
                ).fetchone()
                if owner is None:
                    raise ValueError("任务负责人不存在。")
                connection.execute(
                    """
                    UPDATE tf_tasks
                    SET title = ?, definition_of_done = ?, next_action = ?,
                        owner_id = ?, due_at = ?, weight = ?,
                        planned_progress = ?, keywords_json = ?
                    WHERE id = ? AND project_id = ?
                    """,
                    (
                        title,
                        definition,
                        next_action,
                        owner_id,
                        due_at,
                        weight,
                        planned,
                        json.dumps(keywords, ensure_ascii=False),
                        task_id,
                        project_id,
                    ),
                )
            self._normalize_task_weights(connection, project_id)

    def add_task(
        self,
        *,
        project_id: str,
        title: str,
        definition_of_done: str,
        next_action: str,
        owner_id: str,
        weight_percent: float,
        planned_percent: float,
        due_at: str,
        keywords: str,
    ) -> dict[str, Any]:
        clean_title = " ".join(title.split())[:100]
        clean_definition = " ".join(definition_of_done.split())[:1000]
        clean_action = " ".join(next_action.split())[:500]
        clean_due = " ".join(due_at.split())[:40]
        weight = max(0.0, float(weight_percent)) / 100
        planned = max(0.0, min(100.0, float(planned_percent))) / 100
        if not clean_title or not clean_definition or not owner_id:
            raise ValueError("任务名称、验收定义和负责人不能为空。")
        task_id = _new_id("t")
        with self._connect() as connection:
            owner = connection.execute(
                "SELECT id FROM tf_members WHERE id = ?",
                (owner_id,),
            ).fetchone()
            if owner is None:
                raise ValueError("负责人不存在。")
            ordinal = int(
                connection.execute(
                    """
                    SELECT COALESCE(MAX(ordinal), 0) + 1 AS ordinal
                    FROM tf_tasks WHERE project_id = ?
                    """,
                    (project_id,),
                ).fetchone()["ordinal"]
            )
            keyword_list = [
                " ".join(str(item).split())
                for item in str(keywords or "").split(",")
                if str(item).strip()
            ][:20]
            connection.execute(
                """
                INSERT INTO tf_tasks (
                    id, project_id, title, definition_of_done, next_action,
                    owner_id, weight, ordinal, due_at, keywords_json,
                    planned_progress
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    project_id,
                    clean_title,
                    clean_definition,
                    clean_action,
                    owner_id,
                    max(0.0001, weight),
                    ordinal,
                    clean_due,
                    json.dumps(keyword_list, ensure_ascii=False),
                    planned,
                ),
            )
            self._normalize_task_weights(connection, project_id)
        return {"id": task_id, "title": clean_title}

    def list_tasks(self, project_id: str | None = None) -> list[dict[str, Any]]:
        project = self.get_project()
        if project is None:
            return []
        project_id = project_id or str(project["id"])
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT t.*, m.name AS owner_name, m.role_label AS owner_role,
                       m.initials AS owner_initials, m.color AS owner_color
                FROM tf_tasks t
                JOIN tf_members m ON m.id = t.owner_id
                WHERE t.project_id = ?
                ORDER BY t.ordinal
                """,
                (project_id,),
            ).fetchall()
            return [self._enrich_task(connection, row) for row in rows]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT t.*, m.name AS owner_name, m.role_label AS owner_role,
                       m.initials AS owner_initials, m.color AS owner_color
                FROM tf_tasks t
                JOIN tf_members m ON m.id = t.owner_id
                WHERE t.id = ?
                """,
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            task = self._enrich_task(connection, row)
            evidence_rows = connection.execute(
                """
                SELECT e.*, msg.raw_text, msg.sent_at, msg.thread_id,
                       sender.name AS sender_name, sender.role_label AS sender_role,
                       sender.initials AS sender_initials, sender.color AS sender_color,
                       th.title AS thread_title,
                       newer.claim AS superseded_by_claim
                FROM tf_extractions e
                JOIN tf_messages msg ON msg.id = e.message_id
                JOIN tf_members sender ON sender.id = msg.sender_id
                JOIN tf_threads th ON th.id = msg.thread_id
                LEFT JOIN tf_extractions newer ON newer.id = e.superseded_by
                WHERE e.task_id = ?
                ORDER BY CASE e.status WHEN 'pending' THEN 0 ELSE 1 END,
                         msg.sent_at DESC
                """,
                (task_id,),
            ).fetchall()
        evidence = []
        for item in evidence_rows:
            record = dict(item)
            record["kind_label"] = KIND_LABELS.get(record["kind"], record["kind"])
            record["confidence_percent"] = round(float(record["confidence"]) * 100)
            record["goal_fit_percent"] = round(float(record["goal_fit"]) * 100)
            record["evidence_percent"] = round(
                float(record["evidence_strength"]) * 100
            )
            record["relevance_percent"] = round(
                float(record["relevance"]) * 100
            )
            record["impact_percent"] = round(float(record["progress_delta"]) * 100)
            record["candidate_task_ids"] = _loads(
                str(record.get("candidate_task_ids_json") or "[]"),
                [],
            )
            record["retrieval_percent"] = round(
                float(record.get("retrieval_score") or 0) * 100
            )
            record["is_current"] = (
                record["status"] == "accepted"
                and not record.get("superseded_by")
                and _valid_now(record.get("valid_to"))
            )
            if record["status"] == "pending":
                record["version_state"] = "待确认"
            elif record.get("superseded_by"):
                record["version_state"] = "已被替代"
            elif not _valid_now(record.get("valid_to")):
                record["version_state"] = "已过期"
            else:
                record["version_state"] = "当前有效"
            evidence.append(record)
        task["evidence"] = evidence
        task["facts"] = [
            item for item in evidence
            if item["status"] == "accepted"
            and item["kind"] in {"delivered", "decision", "commitment"}
            and item["is_current"]
        ]
        task["historical_facts"] = [
            item for item in evidence
            if item["status"] == "accepted"
            and item["kind"] in {"delivered", "decision", "commitment"}
            and not item["is_current"]
        ]
        task["risks"] = [
            item for item in evidence
            if item["kind"] in {"blocker", "dependency"}
        ]
        task["pending"] = [
            item for item in evidence if item["status"] == "pending"
        ]
        task["avg_goal_fit_percent"] = round(
            sum(float(item["goal_fit"]) for item in evidence)
            / max(1, len(evidence))
            * 100
        )
        grouped_versions: dict[str, list[dict[str, Any]]] = {}
        for item in evidence:
            group = str(item.get("version_group") or "")
            if group:
                grouped_versions.setdefault(group, []).append(item)
        task["version_chains"] = [
            {
                "group": group,
                "items": sorted(
                    items,
                    key=lambda item: str(item.get("valid_from") or ""),
                    reverse=True,
                ),
            }
            for group, items in grouped_versions.items()
            if len(items) > 1
        ]
        return task

    def project_summary(self) -> dict[str, Any]:
        project = self.get_project()
        if project is None:
            return {
                "project": None,
                "members": [],
                "tasks": [],
                "overall_progress": 0,
                "stats": {},
            }
        tasks = self.list_tasks(str(project["id"]))
        overall = weighted_progress(tasks)
        planned_overall = weighted_progress(
            [
                {
                    "weight": task["weight"],
                    "progress": task["planned_progress"],
                }
                for task in tasks
            ]
        )
        with self._connect() as connection:
            message_count = int(
                connection.execute(
                    "SELECT COUNT(*) AS count FROM tf_messages WHERE project_id = ?",
                    (project["id"],),
                ).fetchone()["count"]
            )
            accepted_count = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS count FROM tf_extractions
                    WHERE project_id = ? AND status = 'accepted'
                    """,
                    (project["id"],),
                ).fetchone()["count"]
            )
            history_fact_count = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS count FROM tf_extractions
                    WHERE project_id = ? AND status = 'accepted'
                      AND superseded_by IS NOT NULL
                    """,
                    (project["id"],),
                ).fetchone()["count"]
            )
            version_chain_count = int(
                connection.execute(
                    """
                    SELECT COUNT(*) AS count FROM (
                        SELECT version_group
                        FROM tf_extractions
                        WHERE project_id = ?
                          AND version_group IS NOT NULL
                          AND version_group != ''
                        GROUP BY version_group
                        HAVING COUNT(*) > 1
                    )
                    """,
                    (project["id"],),
                ).fetchone()["count"]
            )
            pending_rows = connection.execute(
                """
                SELECT e.*, msg.raw_text, msg.sent_at, sender.name AS sender_name,
                       t.title AS task_title
                FROM tf_extractions e
                JOIN tf_messages msg ON msg.id = e.message_id
                JOIN tf_members sender ON sender.id = msg.sender_id
                JOIN tf_tasks t ON t.id = e.task_id
                WHERE e.status = 'pending'
                ORDER BY e.created_at DESC
                """
            ).fetchall()
        pending = []
        for row in pending_rows:
            record = dict(row)
            record["kind_label"] = KIND_LABELS.get(record["kind"], record["kind"])
            record["confidence_percent"] = round(float(record["confidence"]) * 100)
            record["goal_fit_percent"] = round(float(record["goal_fit"]) * 100)
            record["impact_percent"] = round(float(record["progress_delta"]) * 100)
            record["candidate_task_ids"] = _loads(
                str(record.get("candidate_task_ids_json") or "[]"),
                [],
            )
            record["retrieval_percent"] = round(
                float(record.get("retrieval_score") or 0) * 100
            )
            record["lag_label"] = _duration_label(str(record["sent_at"]))
            pending.append(record)
        gaps = self.list_info_gaps()
        gap_minutes = [
            int(gap["lag_minutes"])
            for gap in gaps
            if gap.get("lag_minutes") is not None
        ]
        avg_gap_minutes = (
            round(sum(gap_minutes) / len(gap_minutes))
            if gap_minutes
            else 0
        )
        contributions = [
            {
                "title": task["title"],
                "weight_percent": task["weight_percent"],
                "progress_percent": task["progress_percent"],
                "contribution_percent": task["contribution_percent"],
                "stage": task["stage"],
            }
            for task in tasks
        ]
        if gaps:
            gap = gaps[0]
            focus = {
                "kicker": "先抹平信息差",
                "title": f"把“{gap['claim']}”同步给 {gap['missing_names']}",
                "body": (
                    f"这条事实来自 {gap['thread_title']}，"
                    "关键角色还没有确认知情。"
                ),
                "meta": f"已滞后 {gap['lag_label']}",
                "meta_icon": "clock-3",
                "url": "/team/sync",
                "cta": "生成同步卡",
            }
        elif pending:
            candidate = pending[0]
            focus = {
                "kicker": "先确认证据",
                "title": f"确认“{candidate['claim']}”是否真的推进",
                "body": (
                    f"目标契合度 {candidate['goal_fit_percent']}%，"
                    f"归属 {candidate['task_title']}。"
                ),
                "meta": f"已等待 {candidate['lag_label']}",
                "meta_icon": "scan-search",
                "url": "/team/review",
                "cta": "进入待确认",
            }
        else:
            lagging = min(
                tasks,
                key=lambda task: task["deviation_percent"],
            )
            focus = {
                "kicker": "先补落后任务",
                "title": lagging["next_action"],
                "body": (
                    f"{lagging['title']} 当前证据进度 "
                    f"{lagging['progress_percent']}%，计划 "
                    f"{lagging['planned_percent']}%。"
                ),
                "meta": f"{lagging['deviation_percent']:+d} 个点",
                "meta_icon": "trending-down",
                "url": f"/team/tasks/{lagging['id']}",
                "cta": "打开任务",
            }
        return {
            "project": project,
            "members": self.list_members(),
            "tasks": tasks,
            "overall_progress": overall,
            "overall_percent": round(overall * 100),
            "planned_progress": planned_overall,
            "planned_percent": round(planned_overall * 100),
            "deviation_percent": (
                round(overall * 100) - round(planned_overall * 100)
            ),
            "contributions": contributions,
            "pending": pending,
            "gaps": gaps,
            "focus": focus,
            "stats": {
                "message_count": message_count,
                "accepted_count": accepted_count,
                "pending_count": len(pending),
                "gap_count": len(gaps),
                "task_count": len(tasks),
                "avg_gap_minutes": avg_gap_minutes,
                "avg_gap_label": (
                    _duration_label(
                        (datetime.now(timezone.utc) - timedelta(minutes=avg_gap_minutes)).isoformat()
                    )
                    if avg_gap_minutes
                    else "无未同步"
                ),
                "history_fact_count": history_fact_count,
                "version_chain_count": version_chain_count,
                "evidence_rate": (
                    round(accepted_count / max(1, message_count) * 100)
                ),
            },
        }

    def list_threads(self) -> list[dict[str, Any]]:
        project = self.get_project()
        if project is None:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT th.*, msg.raw_text AS last_text, msg.sent_at AS last_at,
                       sender.name AS last_sender_name
                FROM tf_threads th
                LEFT JOIN tf_messages msg ON msg.id = (
                    SELECT id FROM tf_messages
                    WHERE thread_id = th.id ORDER BY sent_at DESC LIMIT 1
                )
                LEFT JOIN tf_members sender ON sender.id = msg.sender_id
                WHERE th.project_id = ?
                ORDER BY COALESCE(msg.sent_at, '') DESC
                """,
                (project["id"],),
            ).fetchall()
            member_rows = connection.execute(
                "SELECT * FROM tf_members"
            ).fetchall()
        member_map = {str(row["id"]): dict(row) for row in member_rows}
        threads = []
        for row in rows:
            record = dict(row)
            ids = _loads(str(record.pop("participant_ids_json", "[]")), [])
            record["participants"] = [
                member_map[item] for item in ids if item in member_map
            ]
            record["participant_names"] = "、".join(
                item["name"] for item in record["participants"]
            )
            record["last_lag"] = (
                _duration_label(str(record["last_at"]))
                if record.get("last_at")
                else "无消息"
            )
            threads.append(record)
        return threads

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        threads = self.list_threads()
        return next(
            (thread for thread in threads if thread["id"] == thread_id),
            None,
        )

    def list_messages(self, thread_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT msg.*, sender.name AS sender_name,
                       sender.role_label AS sender_role,
                       sender.initials AS sender_initials,
                       sender.color AS sender_color
                FROM tf_messages msg
                JOIN tf_members sender ON sender.id = msg.sender_id
                WHERE msg.thread_id = ?
                ORDER BY msg.sent_at
                """,
                (thread_id,),
            ).fetchall()
            messages = [dict(row) for row in rows]
            for message in messages:
                extraction_rows = connection.execute(
                    """
                    SELECT e.*, t.title AS task_title
                    FROM tf_extractions e
                    JOIN tf_tasks t ON t.id = e.task_id
                    WHERE e.message_id = ?
                    ORDER BY e.created_at
                    """,
                    (message["id"],),
                ).fetchall()
                message["extractions"] = [
                    {
                        **dict(item),
                        "kind_label": KIND_LABELS.get(
                            str(item["kind"]), str(item["kind"])
                        ),
                        "goal_fit_percent": round(
                            float(item["goal_fit"]) * 100
                        ),
                        "confidence_percent": round(
                            float(item["confidence"]) * 100
                        ),
                        "evidence_percent": round(
                            float(item["evidence_strength"]) * 100
                        ),
                        "relevance_percent": round(
                            float(item["relevance"]) * 100
                        ),
                        "impact_percent": round(
                            float(item["progress_delta"]) * 100
                        ),
                        "candidate_task_ids": _loads(
                            str(item["candidate_task_ids_json"] or "[]"),
                            [],
                        ),
                        "retrieval_percent": round(
                            float(item["retrieval_score"] or 0) * 100
                        ),
                    }
                    for item in extraction_rows
                ]
        return messages

    def list_pending(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT e.*, msg.raw_text, msg.sent_at, msg.thread_id,
                       sender.name AS sender_name,
                       sender.role_label AS sender_role,
                       sender.initials AS sender_initials,
                       sender.color AS sender_color,
                       t.title AS task_title, t.owner_id,
                       owner.name AS owner_name,
                       th.title AS thread_title
                FROM tf_extractions e
                JOIN tf_messages msg ON msg.id = e.message_id
                JOIN tf_members sender ON sender.id = msg.sender_id
                JOIN tf_tasks t ON t.id = e.task_id
                JOIN tf_members owner ON owner.id = t.owner_id
                JOIN tf_threads th ON th.id = msg.thread_id
                WHERE e.status = 'pending'
                ORDER BY e.created_at DESC
                """
            ).fetchall()
        items = []
        for row in rows:
            record = dict(row)
            record["kind_label"] = KIND_LABELS.get(record["kind"], record["kind"])
            record["confidence_percent"] = round(float(record["confidence"]) * 100)
            record["goal_fit_percent"] = round(float(record["goal_fit"]) * 100)
            record["impact_percent"] = round(float(record["progress_delta"]) * 100)
            record["candidate_task_ids"] = _loads(
                str(record.get("candidate_task_ids_json") or "[]"),
                [],
            )
            record["retrieval_percent"] = round(
                float(record.get("retrieval_score") or 0) * 100
            )
            record["lag_label"] = _duration_label(str(record["sent_at"]))
            items.append(record)
        return items

    def review_extraction(
        self,
        extraction_id: str,
        *,
        decision: str,
        reviewer: str,
    ) -> dict[str, Any] | None:
        if decision not in {"accepted", "rejected"}:
            raise ValueError("只能接受或拒绝一条候选事实。")
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM tf_extractions WHERE id = ?",
                (extraction_id,),
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                """
                UPDATE tf_extractions
                SET status = ?, reviewed_at = ?, reviewed_by = ?
                WHERE id = ?
                """,
                (decision, _now(), reviewer, extraction_id),
            )
            updated = connection.execute(
                "SELECT * FROM tf_extractions WHERE id = ?",
                (extraction_id,),
            ).fetchone()
        return self._row(updated)

    def mark_synced(self, extraction_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT e.*, msg.thread_id, t.owner_id, p.leader_id
                FROM tf_extractions e
                JOIN tf_messages msg ON msg.id = e.message_id
                JOIN tf_tasks t ON t.id = e.task_id
                JOIN tf_projects p ON p.id = e.project_id
                WHERE e.id = ? AND e.status = 'accepted'
                """,
                (extraction_id,),
            ).fetchone()
            if row is None:
                return False
            thread = connection.execute(
                "SELECT participant_ids_json FROM tf_threads WHERE id = ?",
                (row["thread_id"],),
            ).fetchone()
            participants = set(
                _loads(str(thread["participant_ids_json"]), [])
                if thread is not None
                else []
            )
            stakeholders = {
                str(row["leader_id"]),
                str(row["owner_id"]),
            }
            now = _now()
            for index, member_id in enumerate(sorted(stakeholders - participants)):
                connection.execute(
                    """
                    INSERT OR IGNORE INTO tf_delivery_receipts (
                        id, extraction_id, member_id, delivered_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        f"rcpt_{extraction_id}_{member_id}_{index}",
                        extraction_id,
                        member_id,
                        now,
                    ),
                )
            connection.execute(
                """
                UPDATE tf_extractions SET synced_at = ?
                WHERE id = ? AND status = 'accepted'
                """,
                (now, extraction_id),
            )
        return True

    def acknowledge_sync(self, extraction_id: str) -> bool:
        now = _now()
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id FROM tf_extractions
                WHERE id = ? AND status = 'accepted'
                """,
                (extraction_id,),
            ).fetchone()
            if row is None:
                return False
            cursor = connection.execute(
                """
                UPDATE tf_delivery_receipts
                SET acknowledged_at = COALESCE(acknowledged_at, ?)
                WHERE extraction_id = ?
                """,
                (now, extraction_id),
            )
            connection.execute(
                """
                UPDATE tf_extractions
                SET synced_at = COALESCE(synced_at, ?)
                WHERE id = ?
                """,
                (now, extraction_id),
            )
        return bool(cursor.rowcount)

    def list_info_gaps(self) -> list[dict[str, Any]]:
        project = self.get_project()
        if project is None:
            return []
        leader_id = str(project["leader_id"])
        now = _now()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT e.*, msg.sent_at, msg.raw_text, msg.thread_id,
                       sender.name AS sender_name, sender.role_label AS sender_role,
                       t.title AS task_title, t.owner_id,
                       th.title AS thread_title,
                       th.participant_ids_json
                FROM tf_extractions e
                JOIN tf_messages msg ON msg.id = e.message_id
                JOIN tf_members sender ON sender.id = msg.sender_id
                JOIN tf_tasks t ON t.id = e.task_id
                JOIN tf_threads th ON th.id = msg.thread_id
                WHERE e.project_id = ?
                  AND e.status = 'accepted'
                  AND e.superseded_by IS NULL
                  AND (e.valid_to IS NULL OR e.valid_to = '' OR e.valid_to > ?)
                  AND e.kind IN ('delivered', 'decision', 'blocker', 'dependency')
                ORDER BY msg.sent_at DESC
                """,
                (project["id"], now),
            ).fetchall()
            member_rows = connection.execute(
                "SELECT * FROM tf_members"
            ).fetchall()
            receipt_rows = connection.execute(
                """
                SELECT receipt.*
                FROM tf_delivery_receipts receipt
                JOIN tf_extractions e ON e.id = receipt.extraction_id
                WHERE e.project_id = ?
                """,
                (project["id"],),
            ).fetchall()
        member_map = {str(row["id"]): dict(row) for row in member_rows}
        receipt_map = {
            (str(row["extraction_id"]), str(row["member_id"])): dict(row)
            for row in receipt_rows
        }
        gaps = []
        seen: set[tuple[str, str]] = set()
        for row in rows:
            record = dict(row)
            participants = set(
                _loads(str(record.pop("participant_ids_json", "[]")), [])
            )
            stakeholders = {leader_id, str(record["owner_id"])}
            waiting = []
            delivered_waiting = False
            for member_id in sorted(stakeholders - participants):
                receipt = receipt_map.get((str(record["id"]), member_id))
                if receipt and receipt.get("acknowledged_at"):
                    continue
                if receipt and receipt.get("delivered_at"):
                    delivered_waiting = True
                    sync_status = "已送达待确认"
                else:
                    sync_status = "未送达"
                waiting.append(
                    {
                        **member_map.get(member_id, {}),
                        "sync_status": sync_status,
                        "delivered_at": (
                            receipt.get("delivered_at") if receipt else None
                        ),
                    }
                )
            if not waiting:
                continue
            key = (str(record["thread_id"]), str(record["task_id"]))
            if key in seen:
                continue
            seen.add(key)
            record["kind_label"] = KIND_LABELS.get(record["kind"], record["kind"])
            record["goal_fit_percent"] = round(float(record["goal_fit"]) * 100)
            record["lag_label"] = _duration_label(str(record["sent_at"]))
            record["lag_minutes"] = _minutes_between(str(record["sent_at"]))
            record["missing_people"] = waiting
            record["missing_names"] = "、".join(
                item["name"] for item in record["missing_people"]
            )
            record["sync_state"] = (
                "待确认" if delivered_waiting else "待送达"
            )
            gaps.append(record)
        return gaps

    def ingest_message(
        self,
        *,
        thread_id: str,
        sender_id: str,
        raw_text: str,
    ) -> dict[str, Any]:
        clean = " ".join(str(raw_text or "").split()).strip()
        if len(clean) < 6:
            raise ValueError("消息太短，至少需要 6 个字符。")
        if len(clean) > 2000:
            raise ValueError("单条消息最多 2000 字。")
        thread = self.get_thread(thread_id)
        if thread is None:
            raise ValueError("会话不存在。")
        if sender_id not in {item["id"] for item in thread["participants"]}:
            raise ValueError("发送者不在该会话中。")
        project = self.get_project()
        if project is None:
            raise ValueError("项目不存在。")
        tasks = self.list_tasks(str(project["id"]))
        candidates, embedding_provider = self._retrieve_task_candidates(
            clean,
            tasks=tasks,
            project=project,
        )
        task_map = {str(task["id"]): task for task in tasks}
        candidate_tasks = [
            task_map[item.task_id]
            for item in candidates
            if item.task_id in task_map
        ]
        if not candidate_tasks:
            candidate_tasks = tasks
        judge_provider = "rule-v1"
        judge_version = "rule-v1"
        raw_judge: dict[str, Any] = {}
        decision = None
        if self.llm_judge_enabled and candidates:
            try:
                decision, raw_judge = judge_with_llm(
                    message=clean,
                    project=project,
                    candidates=candidates,
                    completion_client=self.completion_client,
                )
                judge_provider = (
                    f"llm:{type(self.completion_client).__name__}"
                )
                judge_version = "team-judge-v1"
            except Exception as exc:
                LOGGER.warning(
                    "Team LLM judge failed; falling back to rule judge: %s",
                    exc,
                )
        if decision is None:
            decision = judge_message(
                clean,
                tasks=candidate_tasks,
                objective=str(project["objective"]),
            )
            raw_judge = decision.as_dict()
        retrieval_score = next(
            (
                item.score
                for item in candidates
                if item.task_id == decision.task_id
            ),
            0.0,
        )
        now = _now()
        message_id = f"msg_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        extraction_id = f"ext_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO tf_messages (
                    id, project_id, thread_id, sender_id, raw_text,
                    sent_at, source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'web', ?)
                """,
                (
                    message_id,
                    project["id"],
                    thread_id,
                    sender_id,
                    clean,
                    now,
                    now,
                ),
            )
            connection.execute(
                """
                INSERT INTO tf_extractions (
                    id, project_id, message_id, task_id, kind, claim,
                    confidence, relevance, evidence_strength, goal_fit,
                    progress_delta, status, reason, source_span,
                    candidate_task_ids_json, retrieval_score,
                    judge_provider, judge_version, judge_raw_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?,
                          '', ?, ?, ?, ?, ?, ?)
                """,
                (
                    extraction_id,
                    project["id"],
                    message_id,
                    decision.task_id,
                    decision.kind,
                    decision.claim,
                    decision.confidence,
                    decision.relevance,
                    decision.evidence_strength,
                    decision.goal_fit,
                    decision.progress_delta,
                    decision.reason,
                    json.dumps(
                        [item.task_id for item in candidates],
                        ensure_ascii=False,
                    ),
                    retrieval_score,
                    judge_provider,
                    judge_version,
                    json.dumps(raw_judge, ensure_ascii=False),
                    now,
                ),
            )
        return {
            "id": extraction_id,
            "message_id": message_id,
            "thread_id": thread_id,
            "task_id": decision.task_id,
            "kind": decision.kind,
            "kind_label": decision.kind_label,
            "claim": decision.claim,
            "goal_fit": decision.goal_fit,
            "confidence": decision.confidence,
            "progress_delta": decision.progress_delta,
            "reason": decision.reason,
            "candidate_task_ids": [
                item.task_id for item in candidates
            ],
            "retrieval_score": retrieval_score,
            "embedding_provider": embedding_provider,
            "judge_provider": judge_provider,
            "judge_version": judge_version,
        }

    def export_payload(self) -> dict[str, Any]:
        project = self.get_project()
        if project is None:
            return {"project": None, "exported_at": _now()}
        with self._connect() as connection:
            members = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM tf_members ORDER BY rowid"
                ).fetchall()
            ]
            tasks = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM tf_tasks WHERE project_id = ? ORDER BY ordinal",
                    (project["id"],),
                ).fetchall()
            ]
            threads = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM tf_threads WHERE project_id = ?",
                    (project["id"],),
                ).fetchall()
            ]
            messages = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM tf_messages WHERE project_id = ? ORDER BY sent_at",
                    (project["id"],),
                ).fetchall()
            ]
            extractions = [
                dict(row)
                for row in connection.execute(
                    """
                    SELECT * FROM tf_extractions
                    WHERE project_id = ? ORDER BY created_at
                    """,
                    (project["id"],),
                ).fetchall()
            ]
            receipts = [
                dict(row)
                for row in connection.execute(
                    """
                    SELECT r.*
                    FROM tf_delivery_receipts r
                    JOIN tf_extractions e ON e.id = r.extraction_id
                    WHERE e.project_id = ?
                    ORDER BY r.delivered_at
                    """,
                    (project["id"],),
                ).fetchall()
            ]
        for thread in threads:
            thread["participant_ids"] = _loads(
                thread.pop("participant_ids_json", "[]"), []
            )
        for task in tasks:
            task["keywords"] = _loads(task.pop("keywords_json", "[]"), [])
        summary = self.project_summary()
        return {
            "schema": "teamflow-evidence-v3",
            "exported_at": _now(),
            "project": project,
            "members": members,
            "tasks": tasks,
            "threads": threads,
            "messages": messages,
            "extractions": extractions,
            "delivery_receipts": receipts,
            "retrieval": {
                "candidate_limit": self.candidate_limit,
                "embedding_provider": self.embedding_provider.name,
                "embedding_fallback": self._embedding_fallback,
                "llm_judge_enabled": self.llm_judge_enabled,
            },
            "derived": {
                "overall_progress": summary["overall_percent"],
                "planned_progress": summary["planned_percent"],
                "progress_deviation": summary["deviation_percent"],
                "task_contributions": summary["contributions"],
                "info_gaps": self.list_info_gaps(),
                "pending_count": len(self.list_pending()),
                "avg_awareness_minutes": summary["stats"]["avg_gap_minutes"],
            },
            "scoring": {
                "goal_fit": "0.56 * task_relevance + 0.18 * intent + 0.16 * evidence + 0.10 * objective_overlap",
                "progress_formula": "sum(task_weight * confirmed_progress) / sum(task_weight)",
                "planned_formula": "sum(task_weight * planned_progress) / sum(task_weight)",
                "awareness_formula": "delivered_or_acknowledged_at - fact_valid_from",
                "retrieval_formula": "0.42 * lexical + 0.38 * embedding + 0.12 * objective + 0.08 * keyword",
                "rule": "Only accepted extractions contribute; raw messages remain immutable; superseded facts remain historical.",
            },
        }



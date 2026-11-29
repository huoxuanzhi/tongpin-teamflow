# 同频 · Tongpin TeamFlow

**Evidence-backed team coordination for small teams.**

[English summary](#english-summary) · [Quick start](#quick-start) · [Architecture](#architecture)

同频不是一个“学校管理系统”，也不是又一个聊天总结器。它解决的是小团队里最难被看见的问题：

> 同一个任务，队长、技术、设计、运营各自掌握了一部分变化，但没有人拥有同一版事实。

系统把独立私聊里的变化抽取成可确认事实，用任务权重计算进度，并持续回答：

- 哪条沟通真正推动了任务？
- 哪个决定替代了旧版本？
- 哪些角色还没收到、还没确认？
- 进度落后的是计划，还是证据不足？

![status](https://img.shields.io/badge/status-demo%20%2F%20MVP-0f766e)
![python](https://img.shields.io/badge/python-3.11%2B-3c5bdc)
![license](https://img.shields.io/badge/license-MIT-e9644c)

## What makes it different

| Capability | Typical task tools | Tongpin |
| --- | --- | --- |
| Conversation to task | Sometimes | Yes, with candidate retrieval + human review |
| Task progress | Manual percentage | Weighted by accepted evidence |
| Source traceability | Attachments/comments | Every claim links back to the raw message |
| Fact updates | Latest value only | Temporal validity + supersession chain |
| Cross-role information gap | Not modeled | Stakeholder awareness + delivery receipts |
| Model quality | Ad hoc prompt changes | 36-case offline regression gate |

The demo includes a seeded four-person competition team. It runs entirely locally and
does not read private WeChat databases.

## Configure the workspace

Open `/team/settings` to change the north-star objective, deadline, success criteria,
members, task owners, weights, planned progress, acceptance criteria and retrieval
keywords. Task weights are normalized automatically after edits or when a new task is
added, and the dashboard's next action is derived from live gaps, pending claims and
schedule variance.

## Quick start

### Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m tongpin
```

Open <http://127.0.0.1:8060/team>.

### Docker

```bash
docker build -t tongpin-teamflow .
docker run --rm -p 8060:8060 -v tongpin-data:/data tongpin-teamflow
```

## Main screens

- `/team` — north-star objective, weighted progress, plan variance, info-gap radar
- `/team/inbox` — private-thread evidence extraction and candidate retrieval
- `/team/review` — human confirmation before any progress changes
- `/team/tasks/{id}` — synthesized state brief and source evidence ledger
- `/team/sync` — delivery and acknowledgement receipts for affected roles
- `/team/evaluation` — retrieval/judge regression metrics
- `/team/settings` — objective, members, task weights and acceptance criteria
- `/team/export.json` — full evidence export (`teamflow-evidence-v3`)

## Architecture

```mermaid
flowchart LR
  A[Private message] --> B[Candidate task retrieval]
  B --> C[Rule or LLM judge]
  C --> D[Human confirmation]
  D --> E[Weighted task progress]
  D --> F[Temporal fact chain]
  D --> G[Stakeholder info-gap]
  G --> H[Delivery receipt]
  H --> I[Acknowledgement / TTA]
  J[Raw message] --> D
  J --> K[Evidence ledger]
```

### 1. Task retrieval

The first stage ranks candidate tasks:

```text
0.42 × text overlap
+ 0.38 × embedding cosine
+ 0.12 × north-star objective overlap
+ 0.08 × keyword hits
```

Default `hashing-char-v1` requires no model download. A local
`sentence-transformers` model can be enabled explicitly.

### 2. Structured judge

The judge only sees the retrieved candidates and classifies:

- `delivered`
- `decision`
- `commitment`
- `blocker`
- `dependency`
- `discussion`

Only human-accepted facts affect progress. Blockers and dependencies never add
completion.

### 3. Temporal facts

Each accepted fact can have:

```text
valid_from
valid_to
supersedes_id
superseded_by
version_group
```

The old fact remains auditable but leaves the active state and sync radar.

### 4. Information gap

For each active fact:

```text
stakeholders = {project leader, task owner}
participants = conversation participants
waiting = stakeholders not yet acknowledged
```

The sync flow is intentionally two-step:

1. delivered
2. acknowledged

Only the second step closes the gap.

## Optional embedding / LLM

Copy `.env.example` to `.env`.

```dotenv
TONGPIN_EMBEDDING_MODEL=hashing
TONGPIN_CANDIDATE_LIMIT=5
TONGPIN_LLM_JUDGE=false
```

For local Chinese embeddings:

```dotenv
TONGPIN_EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
```

Install the optional dependency and pre-download the model:

```bash
python -m pip install -e ".[embeddings]"
```

The application uses `local_files_only=True`; it never downloads a model
implicitly.

## Evaluation

```bash
python scripts/evaluate_team_judge.py
python scripts/evaluate_team_judge.py --llm-judge
```

The current 36-case seeded regression set covers task assignment, evidence type,
and positive-progress detection. These numbers are a regression guard, not a
production accuracy claim.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Data and privacy

- Raw messages are immutable.
- The demo never reads a local WeChat database.
- Invalid LLM output falls back to the deterministic rule judge.
- SQLite databases and `.env` are ignored by Git.
- This repository is a single-workspace demo. Add authentication, authorization,
  audit retention, and official chat-provider consent before deployment.

## English summary

Tongpin is a local-first team coordination MVP that turns private conversations into
reviewable evidence, models temporal fact replacement, weights progress by task
importance, and tracks who has not yet acknowledged a critical change. It includes
candidate retrieval, a structured judge, a human confirmation gate, delivery receipts,
information-gap metrics, and an offline regression harness.

## License

MIT


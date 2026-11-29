# Architecture

## Core principle

Tongpin stores **episodes** (immutable raw messages), **claims** (reviewable extracted
facts), and **derived state** (task progress and information gaps). A generated summary
never replaces source evidence.

## Data flow

```text
raw message
  -> candidate task retrieval
  -> structured judge
  -> pending claim
  -> human accept/reject
  -> temporal fact + weighted progress
  -> affected roles
  -> delivered receipt
  -> acknowledged receipt
```

## Progress

```text
task progress = sum(accepted progress deltas), capped at 1
project progress = sum(task weight × task progress) / sum(weights)
planned progress = sum(task weight × planned progress) / sum(weights)
variance = evidence progress - planned progress
```

## Temporal claim

An accepted claim may supersede another claim:

```text
claim A: valid_from=T1, valid_to=T2, superseded_by=B
claim B: valid_from=T2, valid_to=null, supersedes=A
```

Historical claims remain visible in the evidence ledger.

## Information gap

```text
participants = members participating in the source thread
stakeholders = project leader + task owner
waiting = stakeholders - participants - acknowledged members
```

Delivery alone does not close the gap. `acknowledged_at` does.

## Workspace configuration

Project objectives, members, task ownership, weights, planned progress and retrieval
keywords are editable from `/team/settings`. Saving task settings normalizes weights
to 100%, keeping the earned-value calculation stable after structural changes.

The dashboard focus item is computed in this order:

1. unresolved information gap;
2. pending evidence claim;
3. task with the largest negative plan variance.

## Regression evaluation

The evaluation covers:

- Top-1 task assignment
- Top-3 task recall
- evidence type accuracy
- positive-progress detection

Changing the embedding model or judge requires rerunning the same dataset.

## Current boundaries

- Demo connectors use seeded/manual messages.
- Authentication is intentionally omitted from the public demo.
- LLM judging is optional and guarded by deterministic fallback.
- The regression dataset is small and should be replaced/extended with consented
  real-world examples before production use.


# Kaggle Writeup Draft — MP Mandi PLE Agent

> Draft only. Replace every bracketed field with measurements from this repository's actual public dev-set run. Do not submit unmeasured or estimated scores as results. Kaggle writeups are limited to 2,000 words.

## System overview

**Entry:** `mp-mandi-ple-agent`  
**Competition model:** `google-cloud/gemini-4-neon`  
**Harness foundation:** Google Research PLE plan-verify sample (Apache-2.0).

The system separates task understanding, execution, and independent review. The planner inspects the supplied project files without modifying them and produces a deliverable-by-deliverable plan. The worker follows that plan, uses the task container's local tools, performs calculations with code, writes deliverables at the requested paths, and reopens them. A verifier starts a fresh conversation, reads the task and deliverables, checks requirements and critical numbers, and returns either PASS or concrete gaps. The worker gets up to two fix rounds while time remains.

## Architecture

```mermaid
flowchart TD
  A[Task prompt + project folder] --> B[Planner: inspect, no writes]
  B --> C[Deliverable plan + verification criteria]
  C --> D[Worker: read files, calculate, edit, create]
  D --> E[Independent verifier: fresh context, read-only]
  E -->|PASS| F[Final message + deliverables]
  E -->|Specific gaps| G[Worker repair round]
  G --> E
  G -->|Time budget reached| F
```

## Engineering safeguards

- Preserve project-provided requirements, units, constraints, and revision context.
- Use executable calculations and explicit unit conversions for quantitative work.
- Treat hard safety and feasibility constraints as gates; do not trade them for cost optimization.
- Reopen generated deliverables and recompute critical values before completion.
- Do not rely on external web access or hosted model tools inside task execution; use the supplied project files and task-container tools.

## Public dev-set results

| Metric | Measured value |
|---|---:|
| Public tasks attempted | [29 / actual count] |
| Mean normalized score | [actual score] |
| Structural mean | [actual score] |
| Civil mean | [actual score] |
| Electrical mean | [actual score] |
| Mechanical mean | [actual score] |
| Mean model cost per task | [actual USD] |
| Mean runtime per task | [actual minutes] |
| Artifact readiness | [official kit result] |

## Score-versus-cost evidence

[Insert a chart generated from the official run's measured task scores and token costs. Include the model/harness configuration and run identifier. Do not use leaderboard results from a different harness as this entry's score.]

## Failure analysis

| Failure category | Count | Root cause | Corrective change | Regression evidence |
|---|---:|---|---|---|
| Missed requirements/deliverables | [ ] | [ ] | [ ] | [ ] |
| Calculation/unit errors | [ ] | [ ] | [ ] | [ ] |
| Drawing/CAD/BIM or file-format errors | [ ] | [ ] | [ ] | [ ] |
| Incomplete or invalid outputs | [ ] | [ ] | [ ] | [ ] |
| Timeouts/model/tool failures | [ ] | [ ] | [ ] | [ ] |
| Safety/feasibility gate failures | [ ] | [ ] | [ ] | [ ] |

## Reproducibility

- Repository commit: [commit SHA containing harness and artifacts]
- Official PLE evaluator revision: [git SHA]
- Public dataset revision: [recorded in artifacts/manifest.json]
- Model: [exact model ID]
- Evaluation command: [exact command and run identifier]
- Artifact verification: [output of official kit checks]

## Limitations

This agent is decision support, not a substitute for a licensed engineer's review, sealed design, or professional approval. The system must identify assumptions and unresolved risks rather than presenting unverified engineering work as approved.

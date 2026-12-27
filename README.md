# PLE Engineering Agent — Physical-Engineering's Last Exam

This repository is now dedicated to Google's Kaggle competition **Agent Harness on Physical-Engineering's Last Exam**.

## Submission architecture

- **Harness:** Google Research's official plan → work → verify starter, adapted as this repository's entry.
- **Competition model:** `google-cloud/gemini-4-neon` (Google-sponsored model; supported by the competition).
- **Protocol:** official PLE WebSocket/task-container bridge.
- **Task execution:** isolated task container; the agent reads project files, runs calculations/code, writes requested deliverables, and independently verifies them.
- **Disciplines:** structural, civil, electrical, and mechanical engineering.

The official starter is Apache-2.0 licensed. Its upstream source is https://github.com/google-research/ple/tree/main/sample_submissions/plan-verify .

## Current state and important prerequisites

The harness and submission metadata are in place. **A winning result is not guaranteed**, and this repository is not submission-ready until the public dev-set artifacts are generated and pass the official artifact checks.

To run the official dev set from GitHub Actions, configure these repository Actions secrets:

| Secret | Purpose |
|---|---|
| `HF_TOKEN` | Hugging Face read token; first accept the gated PLE dataset terms on its dataset page |
| `MODEL_PROXY_URL` | OpenAI-compatible proxy exposing the Google-sponsored model IDs |
| `MODEL_PROXY_KEY` | Key for that proxy |
| `JUDGE_BASE_URL` | Judge API base URL |
| `JUDGE_API_KEY` | Judge API key |
| `JUDGE_MODEL` | Judge model name |

The existing `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` repository secrets are not deleted by this code replacement. They are retained for Kaggle API operations, but the official PLE evaluator supplies the competition model credentials during Stage 2; Kaggle API credentials do not replace the Hugging Face token or model proxy needed for local dev evaluation.

## GitHub Actions

- **PLE Agent Validation** runs on pushes and pull requests. It performs syntax, dependency, and submission-metadata checks only; it does not start a GPU job.
- **PLE Public Dev Evaluation** is a separate manual workflow. Its default is one smoke task (`data-hall-mep-routing`). Set the `tasks` input to comma-separated official task IDs, or enter `all` to run all 29. It downloads large task images, so it checks available runner resources before starting. Successful runs commit the generated `artifacts/` to `main`.

A complete competition entry ultimately needs usable artifacts for all 29 public tasks. Each run preserves artifacts from tasks completed in earlier runs.

## Scoring strategy

PLE scores every task from 0 to 1. For constraint/objective tasks, hard safety and feasibility constraints are gates: violating any hard constraint removes the objective-optimization portion of the score. Therefore the harness prioritizes:
1. extracting all requirements and deliverables before editing;
2. identifying governing standards and project-specific assumptions from the supplied files;
3. using executable calculations and unit checks rather than mental arithmetic;
4. producing every requested file in the required location and format;
5. reopening and checking deliverables, recomputing critical values, and fixing concrete gaps.

## Official references

- Competition: https://www.kaggle.com/competitions/physical-engineerings-last-exam
- Benchmark and evaluator: https://github.com/google-research/ple
- Models: https://github.com/google-research/ple/blob/main/docs/models.md
- Rules and scoring: https://github.com/google-research/ple/blob/main/docs/rules.md
- Artifact requirements: https://github.com/google-research/ple/blob/main/docs/artifacts.md

## License

The upstream harness and task bridge are distributed under Apache License 2.0. See `LICENSE`.

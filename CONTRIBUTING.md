# Contributing & Experimental Reproducibility Guidelines

Thank you for your interest in **DataTrust**! This repository is structured as both an engineering platform and a reproducible computer science experimentation suite.

## Running Reproducible Experiments
1. Always set `RANDOM_SEED=42` in `.env` before generating synthetic warehouse records or injected data-drift anomalies.
2. Benchmark scripts in `experiments/` output structured JSON metrics and PNG charts into `experiments/results/`.
3. Ensure PostgreSQL buffer caches are accounted for (cold vs. warm runs) when recording `EXPLAIN (ANALYZE, BUFFERS)` metrics.

## Code Standards
- Format and lint code using `ruff check .`
- Run unit tests (including SQL AST guardrails and graph traversal invariants) via `pytest`.

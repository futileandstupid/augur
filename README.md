# `augur` — General Research Agent Kernel, Dual-Plane `ConnectorPort`, & Capacities Connector

`futileandstupid/augur` is the Stage 3 epistemic research substrate, 3-pass document graph compiler, and dual-plane capability connector hub for the `futileandstupid` ecosystem, built on `pydantic-ai>=2.83.0`, `pydantic-monty` (`CodeMode`), `futileandstupid/bedrock@v0.2.0` (`ArtifactLakePort`, `OperationalStatePort`, `HybridIndexPort`, `CorpusGraphPort`), and `futileandstupid/alloy@v0.2.0` (`ValidatedCoreEnvelope`) under **Jezz Software Building Code (`JBC` Edition 1.3)**.

## Verification Gates

- `uv run ruff check . && uv run ruff format --check . && uv run mypy .`
- `uv run pytest --cov=augur --cov-fail-under=92`
- `uv run jezz inspect . && uv run jezz prove . && uv run jezz blueprint . --verify-target blueprint.json`

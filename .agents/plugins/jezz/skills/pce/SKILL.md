---
name: pce
description: >-
  Executes the 5-phase Permit-and-Contract Engineering (PCE) workflow and enforces Jezz Software
  Building Code (JBC Edition 1.3 + custom codes) occupancy gates across Python, TypeScript, Rust,
  and Go. Activate when eliciting project charters, opening work permits, authoring custom codes,
  writing or renovating code under JBC governance, or auditing PCE engineering dossiers.
---

# Permit-and-Contract Engineering (`PCE`) Runbook

Execute engineering tasks through the five statutory `PCE` phases rather than unverified prose
specifications.

## Mode 1: Interactive Co-Engineering via `jezz` MCP Tools

1. **Phase 0/I — Charter & Mandate (`BHV-05` / `BHV-01 FRAME` / `BHV-02 ELICIT`):**
   - For greenfield or multi-slice project visions, run `pce_start_intake` to capture workspace,
     CLI, and package reality (`RealityProbeEvidence`), interview the user across all three
     mandatory axes (`domain_ontology`, `hazard_mutation_policy`, `scope_and_exclusions`), and
     seal a topologically ordered permit queue via `pce_seal_charter` before mutating code.
   - Establish falsifiable invariants (`INV-001`, ...) mapped to concrete AST/CST verification
     symbols and pairwise-disjoint `ModuleWriteScope`s; evaluate package/compartment placement
     with `jbc_assess_lot_line` when introducing new capabilities.
2. **Phase II — WorkPermit Lease (`BHV-03 BIND_CODES` / `BHV-04 INSPECT_CODE`):**
   - Open an `ActiveWorkPermit` via `pce_open_permit` (`jezz permit open`; query state with
     `pce_permit_status`) to unlock `test_files` under `PreToolUse` enforcement. Inspect
     baseline compliance with `jbc_inspect_workspace`, `jbc_inspect_differential`,
     `jbc_extract_blueprint`, or `jbc_query_ast_graph`.
3. **Phase III — Contract & `RED` Instrumentation (`BHV-14 SPECIFY` / `BHV-15 INSTRUMENT`):**
   - Follow archetype bifurcation (`build_abductive_bugfix_graph` reproduction-first `RED` proof on
     defects vs. `build_greenfield_contract_first_graph` contract + property-suite synthesis).
   - Author deterministic reproduction or property tests inside permitted `test_files` and call
     `pce_verify_red_test` (`jezz permit verify-red`) to attest `RED` failure against unmodified
     `HEAD` prior to mutating implementation files (`impl_files`).
   - Validate candidate `.py`, `.ts`, `.tsx`, `.rs`, and `.go` buffers in memory with
     `jbc_preview_source` and verify Z3 contract non-vacuity via `jbc_prove_contracts`.
4. **Phase IV — Scoped Construction (`BHV-16 SYNTHESIZE` / `BHV-17 REFACTOR`):**
   - Implement or refactor strictly within authorized `ModuleWriteScope`s; record orchestrator
     observations or subagent prompt drift via `pce_record_observation`.
5. **Phase V — Occupancy Seal (`BHV-18` / `BHV-19` / `BHV-21`):**
   - Seal the active permit via `pce_seal_permit` (`jezz permit seal`), confirm zero unwaived
     `JBC` + custom code violations via `jbc_inspect_differential`, deductive Z3 contract proofs
     via `jbc_prove_contracts`, and audit full 5-phase dossiers/graphs via `jbc_audit_dossier`
     and `jbc_verify_behavior_graph` alongside dynamic ecosystem gates.

## Mode 2: Autonomous `jezz` CLI Delegation

- **Workspace Bootstrap & Polyglot Starter Scaffolds:**
  `uv run jezz init <repo> [--scaffold python|typescript|rust|go] [--pre-commit]`
- **Stateful WorkPermit Lifecycle:**
  `uv run jezz permit status|open|verify-red|seal <repo>`
- **Custom Building Codes (Authoring, Verification, & Onboarding):**
  `uv run jezz codes list|verify|create|onboard <repo>`
- **Orchestrator Telemetry & Self-Healing Learnings:**
  `uv run jezz learn record|triage|promote|export <repo>`
- **Polyglot Z3 Symbolic Contract Discharge:**
  `uv run jezz prove <repo> [--target-dir <subpath>] [--symbol <name>] [--require-deductive]`
- **Blueprint CAD Viewer & Coarse-Grained LVS Gate:**
  `uv run jezz blueprint <repo> [--write-html blueprint.html] [--write-json blueprint.json]`
- **Controlled Benchmark & Weighted Rubric Matrix:**
  `uv run jezz benchmark <work_dir> [--language python|typescript|rust|go|all] [--rubric]`

# Jezz Statutory Engineering Rules (JBC v1.3 & PCE)

## Methodology & Mechanical Permit Enforcement
- Govern engineering work via **Permit-and-Contract Engineering (`PCE`)**.
- Never frame deliverables around Agile ceremonies, persona user stories (`As a ..., I want ...`),
  or Markdown task checklists (`- [ ]`). Express requirements as falsifiable `DomainInvariant`s
  and disjoint `ModuleWriteScope`s.
- **Mandatory PreToolUse Permit Lease:** Governed source mutations are mechanically gated by
  `jezz-pce-pretool-gate`. Before editing governed files, open an integrity-hashed
  `ActiveWorkPermit` via `pce_open_permit` (`pce_permit_status` checks active state; after
  `pce_start_intake` + `pce_seal_charter` on greenfield/multi-slice visions), author failing
  reproduction/property tests in `test_files`, attest failure via `pce_verify_red_test` to
  unlock `SYNTHESIZE_GREEN`, and seal via `pce_seal_permit`.
- **Supervised Permit & VCS Governance:** `pce_open_permit`, `pce_seal_charter`, and
  `jezz permit open` prompt `ASK` by default unless `[pretool] permit_open_decision = "allow"` is
  configured, and hard-`DENY` whenever `JEZZ_PERMIT_HMAC_KEY` or `JEZZ_PERMIT_SUPERVISOR_LOCK=1`
  is set. `git add`, `git commit`, `git push`, `gh pr create`, `gh pr merge`, and
  `gh release create` require human `ASK` confirmation, with bot-identity PR separation on `main`.
- Never hardcode filesystem paths (`JBC-SEC-006`). Calculate every path dynamically from known
  file, package, or injected root anchors (`Path(__file__).resolve()`, `importlib.resources`,
  `tmp_path` / `tempfile`, or `ContainedPath.from_parts(anchor, rel)`).

## Statutory Verification Workflow
- Before writing or editing non-trivial source modules (`.py`, `.ts`, `.tsx`, `.rs`, `.go`),
  dry-run candidate source buffers in memory via MCP tool `jbc_preview_source` (`0` unwaived
  `RED_TAG` violations, including whole-workspace `JBC-COG-003` / `JBC-COG-006` topology,
  encapsulation, custom codes, and inter-procedural call-flow checks) and verify contract
  non-vacuity and deductive postconditions via `jbc_prove_contracts`.
- Use `jbc_get_code`, `jbc_list_codes`, `jbc_verify_custom_code`, `jbc_onboard_custom_code`,
  `jbc_assess_lot_line`, `jbc_extract_blueprint`, `jbc_verify_blueprint_lvs`,
  `jbc_prove_contracts`, `jbc_verify_behavior_graph`, `jbc_audit_dossier`,
  `pce_record_observation`, or `jbc_query_ast_graph` to inspect normative/custom codes,
  lot-line shear, `LVS` blueprints, Z3 proofs, behavior graphs, dossiers, and learnings.
- Before ending any turn that modifies governed source files, seal the active permit via
  `pce_seal_permit`, verify clean occupancy via `jbc_inspect_differential`, and run workspace
  dynamic gates (`uv run pytest`, `uv run mypy .`, `uv run ruff check .` for Python;
  `tsc`/`vitest`, `cargo test`, or `go test` for polyglot modules).

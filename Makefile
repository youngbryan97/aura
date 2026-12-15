.PHONY: learned-worlds model-suite subject-core-integrity connectome connectome-pathology connectome-record connectome-zapbench subject-core subject-core-frozen interiority skill-scope skill-scope-baseline lock-advisories release-dry-run release-ready lint-surface lint-surface-grow product-facts threat-model red-team method-size-changed deps-generate deps-check deps-gate lockfiles lockfiles-check review-policy branch-protection branch-protection-policy typed-surface typed-surface-baseline typecheck-changed coverage coverage-check coverage-bless mutation update update-live rollback release-status lint test live-test typecheck compile quality smoke setup setup-dev setup-prod run demo demo-full demo-autonomy demo-learning triage contract-doc fmea-doc report bench courtroom baselines longevity longevity-24h longevity-4h chaos governance-lint guarded-imports lock-coverage phrase-pins lexical-debt method-size assumptions writing markers seams reachability layering layering-baseline state-ownership epistemic-independence architecture-lint gap-atlas campaigns cognitive-complexity reqproof-gate reqproof-release reqproof-progress reqproof-docket reqproof-capture inherited-inventory advisory-inventory shipped-inventory acceptance-links feed-legibility plain-feed ui-audit prompt-steering cannot-fire checkpoint-hygiene-audit cognitive-gate-audit shutdown-contract-audit gate-skill-closure-audit model-lane-contract-audit lifecycle-ownership-audit skill-catalog-audit skill-runtime-route-audit skill-portability-audit skill-readiness-audit skill-readiness-ui-audit model-load-audit resource-observation-audit security enterprise-gate enterprise-collect enterprise-strict production-gate frontend-contract architecture-map provenance decisive proof-bundle behavioral-proof qualification-seals activation-audit source-hygiene clean-bench aletheia-validate final-proof person-box-proof sovereignty-proof doctor diagnostic-bundle backup restore restore-test restore-drill memory-export memory-purge data-export data-purge log-purge closeout-audit closeout-semantic-status closeout-rubric identity-reset certify aletheia-live-proof aura-certify-boot evidence-integrity claim-constants module-size module-size-baseline rlc-figures rlc-figures-report rlc-27b-inventory rlc-27b-tissue rlc-27b-grounding rlc-27b-mtp rlc-27b-package rlc-27b-steering-plan rlc-27b-queue rlc-27b-critical-path rlc-27b-execution-plan rlc-27b-readiness rlc-27b-preflight convergence agi-gauntlet agi-gauntlet-quick


PYTHON ?= python
RUFF_SURFACE_TARGETS ?= core interface llm security senses skills executors infrastructure aura_main.py tools tests
RUFF_CRITICAL_TARGETS ?= core interface llm security senses skills executors infrastructure aura_main.py
RUFF_CRITICAL_SELECT ?= F821,F822,F823,F601
# The whole configured rule set applies to every file in this list, and the
# list only grows: tools/ruff_strict_files.py adds every file that is already
# clean and never removes one. It was seventeen hand-picked files while 4,074
# of the repository's files passed the same rules untouched.
RUFF_TARGETS ?= $(shell grep -vE '^\s*(\#|$$)' config/ruff_strict_files.txt)
# Strict-clean allowlist lives in config/mypy_strict_files.txt — an
# only-grows ratchet enforced by tests/test_mypy_strict_ratchet.py.
MYPY_TARGETS ?= $(shell grep -vE '^\s*(\#|$$)' config/mypy_strict_files.txt)
MYPY_FLAGS ?= --follow-imports=skip --explicit-package-bases
PYTEST_TARGETS ?= tests -q -m "not live and not network and not external"
# The census of where her model decides, the async write lane and the marker check are static ratchets: main went red on
# all three on 6 December 2026 without a session seeing it, since none of them ran in smoke.
# Alarms on the installation itself: they read the owner's private key and models, which no CI runner holds. CI runs
# smoke with this empty; on the installation they run in smoke as before.
SMOKE_INSTALLATION_ALARMS ?= tests/brain/test_bounded_wow_surface_live.py
SMOKE_TEST_TARGETS ?= tests/test_response_contract.py tests/test_chat_format.py tests/test_effect_closure.py tests/test_retired_external_runtime.py tests/test_cognitive_pipeline_2026.py tests/test_safe_mode_runtime.py tests/test_response_patch_retirement.py tests/test_context_assembler_runtime.py tests/test_context_limit_runtime.py tests/test_consciousness_patch_retirement.py $(SMOKE_INSTALLATION_ALARMS) tests/test_skill_discovery_contract.py::test_live_repo_source_catalog_matches_independent_rust_discovery tests/interiority tests/test_what_her_model_is_asked_for.py::test_nothing_of_hers_has_come_to_be_decided_by_her_model tests/test_async_write_lane_ratchet.py::test_no_new_blocking_writes_in_async_functions tests/test_async_write_lane_ratchet.py::test_no_new_indirect_blocking_writes_in_async_functions tests/test_boot_smoke.py::TestCodeQuality::test_no_unresolved_implementation_markers -q
ENTERPRISE_BASELINE ?= config/aura_enterprise_gate_baseline.json
ifeq ($(shell uname -s),Darwin)
TEST_CHUNKS ?= 40
TEST_MIN_FREE_GB ?= 4
else
TEST_CHUNKS ?= 6
TEST_MIN_FREE_GB ?= 0
endif

# ─── Reproducible build (one-command path for external reviewers) ────────

setup:
	@echo "Setup: creating virtualenv (.venv) and installing requirements"
	@echo "    For production installs, use 'make setup-prod' (fail-closed, no fallbacks)"
	@if [ ! -d .venv ]; then $(PYTHON) -m venv .venv; fi
	@. .venv/bin/activate; pip install -U pip wheel
	@# One install, no fallback. The chain that stood here hid the failure
	@# twice — once with 2>/dev/null and once by ending in `echo` — so a
	@# broken environment reported "Setup complete".
	@. .venv/bin/activate; pip install -r requirements/core.txt
	@. .venv/bin/activate; pip install -r requirements/english.txt
	@. .venv/bin/activate; if [ -f requirements/dev.txt ]; then pip install -r requirements/dev.txt; else pip install -e ".[dev]"; fi
	@echo "Setup complete"

setup-dev:
	@echo "Installing Aura development quality tools..."
	@. .venv/bin/activate; if [ -f requirements/dev.txt ]; then pip install -r requirements/dev.txt; else pip install -e ".[dev]"; fi
	@echo "Development tools installed"

run:
	@echo "▶️  Launching Aura (foreground)..."
	@$(PYTHON) aura_main.py --desktop

demo-autonomy:
	@echo "Running autonomy demo (60s soak)..."
	@$(PYTHON) -m tools.longevity.run_gauntlet --profile 24h_no_user --tick-s 5 || true

demo:
	@echo "Front-door demo — five load-bearing proofs, real mechanisms only..."
	@$(PYTHON) tools/front_door_demo.py

demo-full:
	@echo "Front-door demo including the real-model amplifier proof..."
	@$(PYTHON) tools/front_door_demo.py --with-model

demo-learning:
	@echo "Verifier-gated weight-compounding demo (Apple Silicon; exclusive model resources required)..."
	@echo "   A small model teaches itself verifiable reasoning with its own exact"
	@echo "   checkers, twice; every claim lands in a tamper-evident ledger."
	@$(PYTHON) tools/learning_demo.py

triage:
	@echo "Categorizing the crash-forensics record into incident classes..."
	@$(PYTHON) tools/crash_triage.py --window-days 7 --out artifacts/reliability/triage.json || true

release-preflight: release-ready
	@echo "Running the pinned release checklist..."
	@$(PYTHON) tools/release_preflight.py

nonparametric-proof:
	@echo "Proving one-shot foreground non-parametric recall on the real reflex model..."
	@$(PYTHON) tools/nonparametric_proof.py

inner-light:
	@echo " Running the inner-light consciousness-discriminator test (demo reference vs controls)..."
	@$(PYTHON) tools/inner_light_probe.py --demo

contract-doc:
	@echo "Rendering the runtime contract from health_contract.py..."
	@$(PYTHON) tools/render_health_contract.py

fmea-doc:
	@echo " Rendering the failure-mode registry from core/runtime/fmea.py..."
	@$(PYTHON) tools/render_fmea.py

report:
	@echo "Generating bench + courtroom + baseline reports..."
	@$(PYTHON) -c "import asyncio; from aura_bench.runner import run_all, write_report; r=asyncio.run(run_all()); write_report(r); print('bench done')"
	@$(PYTHON) -m aura_bench.courtroom.courtroom || true
	@$(PYTHON) -m aura_bench.baselines.runner || true
	@echo "Reports written to ~/.aura/data/bench/ and aura_bench/courtroom/report.md"

# ─── Compile / lint / test gates ─────────────────────────────────────────

compile:
	@echo "Compiling all Python files..."
	@$(PYTHON) -m compileall -q core tests
	@echo "All files compile"

lint:
	@echo "Running ruff — three passes, widest first..."
	@echo "   1. syntax errors, everywhere"
	@$(PYTHON) -m ruff check $(RUFF_SURFACE_TARGETS) --select E9
	@echo "   2. undefined and unreachable names, all production code"
	@$(PYTHON) -m ruff check $(RUFF_CRITICAL_TARGETS) --select $(RUFF_CRITICAL_SELECT)
	@echo "   3. the whole configured rule set, on the files that pass it"
	@$(PYTHON) -m ruff check $(RUFF_TARGETS)
	@echo "Ruff passed"

lint-surface:
	@echo "Checking the strict lint surface (ratchet: only grows)..."
	@$(PYTHON) tools/ruff_strict_files.py --check

lint-surface-grow:
	@echo "Adding every newly clean file to the strict lint surface..."
	@$(PYTHON) tools/ruff_strict_files.py --write

source-hygiene:
	@echo "Checking source snapshot hygiene..."
	@git rev-parse --git-dir >/dev/null 2>&1 || { \
		echo "source-hygiene requires a git checkout: cannot inspect tracked files without .git"; \
		exit 1; \
	}
	@$(PYTHON) tools/check_source_hygiene.py
	@echo "Source snapshot hygiene passed"

governance-lint:
	@echo " Running governance lint..."
	@$(PYTHON) tools/lint_governance.py

subject-core-integrity:
	@echo "Checking that nothing under measurement can see the instrument..."
	@$(PYTHON) tools/audit_no_battery_shortcuts.py --check
	@echo "Checking that no generator escapes the process seed..."
	@$(PYTHON) tools/audit_unseeded_randomness.py --check
	@echo "Checking that nothing is written and replaced in one cycle..."
	@$(PYTHON) tools/audit_overwritten_in_the_same_cycle.py --check
	@echo "Checking that no result is assembled into a mapping nothing reads..."
	@$(PYTHON) tools/audit_return_paths_into_local_dicts.py --check
	@echo "Checking every state field is in a domain or named outside it..."
	@$(PYTHON) tools/audit_state_outside_the_core.py --check
	@echo "Checking the completion tracker against what actually passes..."
	@$(PYTHON) tools/isc_completion_status.py --check

coverage:
	@echo "Measuring line + branch coverage (up to $(TEST_CHUNKS) chunks)..."
	@$(PYTHON) -m coverage erase
	@# --coverage, NOT `coverage run` around the runner: the chunks are fresh
	@# interpreters, so wrapping the runner measured only the runner and this
	@# target reported 0.00% over 419,306 statements while 27,494 tests passed.
	@# Report usable coverage after a failed chunk and preserve the failure.
	@status=0; \
		$(PYTHON) -m tools.run_test_chunks --chunks "$(TEST_CHUNKS)" --min-free-gb "$(TEST_MIN_FREE_GB)" --coverage \
			--marker "not live and not network and not external" --continue-on-failure || status=$$?; \
		$(PYTHON) -m coverage combine || exit $$?; \
		report=$$($(PYTHON) -m coverage report) || status=$$?; \
		printf '%s\n' "$$report" | tail -30 || exit $$?; \
		exit "$$status"

coverage-check:
	@echo "Coverage ratchet (floor may rise, never fall)..."
	@$(PYTHON) tools/coverage_ratchet.py check

coverage-bless:
	@$(PYTHON) tools/coverage_ratchet.py bless

mutation:
	@echo "Mutation testing the coherence chokepoints..."
	@echo "   Scoped deliberately: mutmut over 35,673 functions never finishes."
	@$(PYTHON) -m mutmut run \
		--paths-to-mutate core/brain/llm/continuity_ledger.py,core/conversation/thread_continuity.py,core/being/individual_preferences.py \
		--tests-dir tests || true
	@$(PYTHON) -m mutmut results

guarded-imports:
	@echo "Checking guarded imports resolve..."
	@$(PYTHON) tools/lint_guarded_imports.py

lock-coverage:
	@echo "Measuring lockdep coverage (ratchet: raw locks only shrink)..."
	@$(PYTHON) tools/lint_lock_coverage.py

phrase-pins:
	@echo "Counting tests that assert on production wording (ratchet: only shrinks)..."
	@$(PYTHON) tools/lint_phrase_pinned_tests.py

lexical-debt:
	@echo "Counting output-filter patterns (ratchet: only shrinks)..."
	@$(PYTHON) tools/lint_lexical_debt.py

method-size:
	@echo "Checking the outsized functions (ratchet: only shrink)..."
	@$(PYTHON) tools/lint_method_size.py

assumptions:
	@echo "Checking what the proofs assume (discharged claims must name a real checker)..."
	@$(PYTHON) tools/lint_assumptions.py

markers:
	@echo "Checking keyword markers are matched as words, not substrings..."
	@$(PYTHON) tools/lint_marker_matching.py

swallowed:
	@echo "Checking for failures whose reason is thrown away..."
	@$(PYTHON) tools/lint_swallowed_reasons.py core interface skills


learned-worlds:
	@echo "Reading every world she has learned again with the code in this checkout..."
	@nice -n 19 $(PYTHON) tools/what_she_learned_still_holds.py

writing:
	@echo " Checking prose against docs/WRITING_RULES.md..."
	@$(PYTHON) tools/lint_ai_writing.py
	@echo " Checking docstrings and comments..."
	@$(PYTHON) tools/lint_ai_writing.py --code --quiet

prompting:
	@echo "Checking that no file tells the model who to be in more words than it did..."
	@$(PYTHON) tools/where_she_is_still_prompted.py --check

seams:
	@echo "Listing the safe extraction seams in every oversized function..."
	@$(PYTHON) tools/find_extraction_seam.py --tracked

tool-contracts:
	@echo "Counting tools that do not say what they take or give back..."
	@$(PYTHON) tools/lint_tool_contracts.py

reachability:
	@echo " Counting modules nothing reaches (ratchet: only shrinks)..."
	@$(PYTHON) tools/lint_module_reachability.py

script-targets:
	@echo "Checking that shell scripts name paths that exist..."
	@$(PYTHON) tools/check_script_targets.py

raw-skill-execute:
	@echo " Checking that skills are entered through safe_execute..."
	@$(PYTHON) tools/check_raw_skill_execute.py

raw-skill-execute-baseline:
	@echo " Rewriting the raw skill execute ratchet (shrink only)..."
	@$(PYTHON) tools/check_raw_skill_execute.py --baseline

lock-advisories:
	@echo " Asking OSV about every pinned version, before CI does..."
	@$(PYTHON) tools/check_lock_advisories.py

deps-gate:
	@echo "Checking that every build installs what the contract declares..."
	@$(PYTHON) tools/check_dependency_contract.py

lockfiles:
	@echo "Regenerating the derivable lockfiles..."
	@$(PYTHON) tools/derive_lockfile.py --source requirements_lock.txt \
		--requirements requirements/sandbox.txt \
		--out requirements/lock/code-sandbox.txt
	@$(PYTHON) tools/derive_lockfile.py --source requirements_lock.txt \
		--constraints --out requirements/lock/container-constraints.txt
	@echo "   The container-runtime lock is not derivable; see"
	@echo "   config/dependency_contract.json for the pip-compile that closes it."

lockfiles-check:
	@echo "Checking the derived lockfiles are not stale..."
	@$(PYTHON) tools/derive_lockfile.py --source requirements_lock.txt \
		--requirements requirements/sandbox.txt \
		--out requirements/lock/code-sandbox.txt --check
	@$(PYTHON) tools/derive_lockfile.py --source requirements_lock.txt \
		--constraints --out requirements/lock/container-constraints.txt --check

review-policy:
	@echo "Checking ownership, templates, and that every gate is required..."
	@$(PYTHON) tools/check_review_policy.py

branch-protection:
	@echo " Comparing the live branch protection with the declared policy..."
	@$(PYTHON) tools/check_branch_protection.py

branch-protection-policy:
	@echo " Checking the branch protection policy is coherent (no network)..."
	@$(PYTHON) tools/check_branch_protection.py --offline

typed-surface:
	@echo "Checking the annotated surface (ratchet: only grows)..."
	@$(PYTHON) tools/check_typed_surface.py

typed-surface-baseline:
	@echo "Recording the annotated surface (untyped list may only shrink)..."
	@$(PYTHON) tools/check_typed_surface.py --write-baseline

typecheck-changed:
	@echo "Strict mypy over every production file this branch changed..."
	@$(PYTHON) tools/typecheck_changed.py

cognitive-complexity:
	@echo "Checking cognitive kernel complexity (ratchet only goes down)..."
	@$(PYTHON) tools/cognitive_complexity.py

architecture-lint:
	@echo " Checking organ shape rules (composition, ownership, contracts)..."
	@$(PYTHON) tools/architecture_lint.py

gap-atlas:
	@echo "Checking the comparative-review gap atlas..."
	@$(PYTHON) tools/gap_atlas.py --check

# The campaigns behind seventeen gap-atlas cards. Not a gate: these take
# minutes and rewrite docs/evidence/, so they run when a result is being
# re-established, not on every change. tests/test_gap_atlas_campaigns.py is
# the gate, and it checks that each tool still runs and that the sealed
# evidence still says what the card was closed on.
campaigns:
	@echo "Re-running the gap-atlas campaigns (rewrites docs/evidence/)..."
	@$(PYTHON) tools/campaigns/atomspace_scale.py --sizes 10000,50000,100000,500000,1000000
	@$(PYTHON) tools/campaigns/ecan_stress.py --atoms 40000 --trials 40
	@$(PYTHON) tools/campaigns/procedure_lifetime.py --tasks 64 --firings 2000000
	@$(PYTHON) tools/campaigns/procedure_lifetime.py --tasks 32 --firings 400000 \
		--sweep-decay 0.98,0.99,0.995,0.999,1.0
	@$(PYTHON) tools/campaigns/world_model_campaign.py --trials 40
	@$(PYTHON) tools/campaigns/allocation_campaign.py --trials 200
	@$(PYTHON) tools/campaigns/developmental_campaign_run.py
	@$(PYTHON) tools/campaigns/retrieval_latency_campaign.py --recalls 800
	@$(PYTHON) tools/campaigns/steering_campaign.py --tasks 400
	@$(PYTHON) tools/campaigns/tracking_campaign.py --sequences 200
	@echo "Campaigns complete; docs/evidence/ rewritten"

raw-locks:
	@$(PYTHON) tools/lint_raw_locks.py

connectome:
	@echo "Reconstructing the connectome and running every analysis..."
	@$(PYTHON) tools/connectome_report.py --sections all --neuroglancer --out artifacts/connectome

connectome-pathology:
	@echo "Diagnosing the connectome..."
	@$(PYTHON) tools/connectome_report.py --sections synaptology,microcircuit,pathology --out artifacts/connectome

connectome-record:
	@echo "Recording activity under nine workloads..."
	@$(PYTHON) tools/record_connectome_activity.py --budget 240

subject-core:
	@echo "Running the Intrinsic Subject Core battery..."
	@$(PYTHON) tools/run_subject_core.py --rounds 24 --trials 6 --out artifacts/subject_core

subject-core-frozen:
	@echo "Three runs of the battery on three declared seeds, so a criterion that changes answer says so..."
	@# 300 rounds, not 60. Synergy and irreducibility are both read as a lower
	@# bound over five held-out folds, and run_032 failed both on the bound
	@# rather than on the value: its worst triple averaged +0.0484 across folds
	@# with a fold standard deviation of 0.1232, so the bound sat at -0.0595.
	@# The rows needed to resolve a threshold of zero are (1.96 s / (sqrt(5) m))^2
	@# = 4.97 times as many, which is 300 rounds. The threshold is unchanged;
	@# this is the evidence needed to decide it. The recording is 6m22s of a
	@# 4.4 hour run, so five times the rows costs about half an hour.
	@for seed in 7 11 13; do \
		$(PYTHON) tools/run_subject_core.py --rounds 300 --trials 6 --lesion-rounds 16 \
			--seed $$seed --out artifacts/subject_core || exit 1; \
	done
	@$(PYTHON) tools/subject_core_scorecard.py --latest 3 artifacts/subject_core \
		--json artifacts/subject_core/scorecard.json \
		--markdown artifacts/subject_core/SCORECARD.md
	@echo "Which edges are missing, and what stopped each one..."
	@$(PYTHON) tools/subject_core_gaps.py artifacts/subject_core \
		--json artifacts/subject_core/gaps.json

connectome-zapbench:
	@echo "Forecasting whole-mind activity..."
	@$(PYTHON) tools/run_zapbench.py --data artifacts/connectome

layering:
	@echo " Checking architectural layering (DEPS include rules)..."
	@$(PYTHON) tools/check_layering.py

convergence:
	@echo " Checking privileged convergence surfaces..."
	@$(PYTHON) tools/lint_convergence_surface.py
	@$(PYTHON) tools/lint_dead_cross_package_imports.py

agi-gauntlet:
	@echo "Running the AGI proof gauntlet..."
	@$(PYTHON) tools/run_agi_gauntlet.py

agi-gauntlet-quick:
	@$(PYTHON) tools/run_agi_gauntlet.py --quick

state-ownership:
	@echo "Checking how many subsystems keep a private copy of canonical state..."
	@$(PYTHON) tools/check_state_ownership.py

epistemic-independence:
	@echo "Checking no mechanism sets its bar from the result it judges..."
	@$(PYTHON) tools/check_epistemic_independence.py

release-dry-run: release-ready release-preflight
	@echo "Generating the provenance and SBOM the release lane emits..."
	@$(PYTHON) tools/build_provenance.py --output-dir artifacts/provenance
	@echo ""
	@echo "Dry run complete. NOT run, because they need an Apple account:"
	@echo "   codesign --options runtime"
	@echo "   xcrun notarytool submit"
	@echo "   xcrun stapler staple"
	@echo "   A green dry run is not a release."

release-ready:
	@echo "Checking the release lane is fail-closed before a tag..."
	@$(PYTHON) tools/check_release_ready.py

skill-scope:
	@echo "Checking no skill reaches past the effect scope it declares..."
	@$(PYTHON) tools/check_skill_effect_scope.py

skill-scope-baseline:
	@echo "Recording skill scope mismatches (the list may only shrink)..."
	@$(PYTHON) tools/check_skill_effect_scope.py --write-baseline

product-facts:
	@echo "Checking the facts every file restates against the file that owns them..."
	@$(PYTHON) tools/check_product_facts.py

threat-model:
	@echo "Checking every control in the threat model names a test that exists..."
	@$(PYTHON) tools/check_threat_model.py

red-team:
	@echo "Running the attacks, from the attacker's side..."
	@$(PYTHON) -m pytest tests/security -q

method-size-changed:
	@echo "Checking no function this branch touched got bigger..."
	@$(PYTHON) tools/lint_method_size.py --changed

deps-generate:
	@echo " Regenerating the per-package DEPS from the import graph..."
	@$(PYTHON) tools/generate_deps.py --write

deps-check:
	@echo " Checking every generated DEPS still matches the import graph..."
	@$(PYTHON) tools/generate_deps.py --check

layering-baseline:
	@echo " Rewriting the layering ratchet baseline (shrink only)..."
	@$(PYTHON) tools/check_layering.py --baseline

reqproof-gate:
	@echo "Requirement-to-proof structural gate (SCOPE-001)..."
	@$(PYTHON) tools/reqproof/gate.py --mode structural

reqproof-release:
	@echo "Requirement-to-proof RELEASE gate (blocks until zero open mandatory scope)..."
	@$(PYTHON) tools/reqproof/gate.py --mode release

reqproof-progress:
	@echo "Generating evidence-weighted progress and checkpoint forecast..."
	@$(PYTHON) tools/reqproof/progress.py
	@$(PYTHON) tools/reqproof/docket.py

reqproof-docket:
	@echo "Generating the dependency-aware current requirement docket..."
	@$(PYTHON) tools/reqproof/docket.py

cannot-fire:
	@echo "Checking for mechanisms no caller can switch on..."
	@$(PYTHON) tools/lint_cannot_fire.py

inherited-inventory:
	@echo "Reconciling the inherited ledgers against the master queue..."
	@$(PYTHON) -m tools.reqproof.inherited \
		--reviews config/inherited_ledger_reviews.json \
		--output artifacts/inherited_inventory.json

advisory-inventory:
	@echo " Holding every external review item to a disposition..."
	@$(PYTHON) tools/reqproof/advisory.py --output artifacts/advisory_inventory.json

shipped-inventory:
	@echo "Counting what ships: skills, models, pages, routes..."
	@$(PYTHON) tools/reqproof/shipped.py --output artifacts/shipped_inventory.json

acceptance-links:
	@echo "Which release requirements name something you can run..."
	@$(PYTHON) tools/reqproof/acceptance.py --output artifacts/requirement_acceptance.json

ui-audit:
	@echo "Auditing every interface page, every way a person meets it..."
	@$(PYTHON) tools/audit_ui_pages.py

feed-legibility:
	@echo "How much of the neural feed a person could actually read..."
	@$(PYTHON) tools/neural_feed_legibility.py --untranslated 15

plain-feed:
	@echo "How much of the neural feed has a face in plain words (config/plain_feed.json)..."
	@$(PYTHON) tools/plain_feed.py --check --missing 15

prompt-steering:
	@echo "Text this runtime writes to steer a model, counted..."
	@$(PYTHON) tools/prompt_steering_inventory.py --show 15

reqproof-capture:
	@test -n "$(SPEC)$(SPECS)" || (echo "usage: make reqproof-capture SPEC=<checked-proof-id> or SPECS='<id> <id>'" >&2; exit 2)
	@$(PYTHON) tools/reqproof/capture.py $(foreach proof,$(if $(SPECS),$(SPECS),$(SPEC)),--spec "$(proof)") --record

checkpoint-hygiene-audit:
	@echo "Auditing clean exact-main checkpoint publication..."
	@$(PYTHON) tools/closeout/audit_checkpoint_hygiene.py

cognitive-gate-audit:
	@echo "Auditing cognitive candidate-gate coverage..."
	@$(PYTHON) tools/closeout/audit_cognitive_candidate_gates.py

shutdown-contract-audit:
	@echo "Auditing monotonic shutdown ownership and evidence surfaces..."
	@$(PYTHON) tools/closeout/audit_shutdown_contract.py

gate-skill-closure-audit:
	@echo "Auditing cognitive-gate and executable-skill closure as one system..."
	@$(PYTHON) tools/closeout/audit_gate_skill_closure.py

model-lane-contract-audit:
	@echo "Auditing atomic model-lane ownership and pressure-proof contracts..."
	@$(PYTHON) tools/closeout/audit_model_lane_contract.py

lifecycle-ownership-audit:
	@echo " Auditing bounded command, service, database, and process ownership..."
	@$(PYTHON) tools/closeout/audit_lifecycle_ownership.py

skill-catalog-audit:
	@echo "Auditing skill discovery, quarantine, and live-registry equivalence..."
	@$(PYTHON) tools/closeout/audit_skill_catalog.py

skill-runtime-route-audit:
	@echo "Auditing the production skill API, router, engine, and authority path..."
	@$(PYTHON) tools/closeout/audit_skill_runtime_route.py

skill-portability-audit:
	@echo "Auditing clean-install and Rust-absent skill portability..."
	@$(PYTHON) tools/closeout/audit_skill_portability.py

skill-readiness-audit:
	@echo "Auditing skill readiness across production routes and UI bootstrap..."
	@$(PYTHON) tools/closeout/audit_skill_readiness_surface.py

skill-readiness-ui-audit:
	@echo " Auditing skill readiness in the shipped browser shell..."
	@$(PYTHON) tools/closeout/audit_skill_readiness_ui.py

model-load-audit:
	@echo "Auditing direct model-load ownership and lane coverage..."
	@$(PYTHON) tools/closeout/audit_model_load_ownership.py

resource-observation-audit:
	@echo "Auditing host-resource observation ownership and provenance..."
	@$(PYTHON) tools/closeout/audit_resource_observation_ownership.py

integration-liveness:
	@echo "Probing optional integrations with real imports..."
	@$(PYTHON) tools/audit_integration_liveness.py

security:
	@echo "Running local security scan..."
	@$(PYTHON) tools/security_scan.py

claim-lexicon:
	@echo " Checking that loaded names say what they measure..."
	@$(PYTHON) tools/check_claim_lexicon.py --json /tmp/aura_claim_lexicon.json

evidence-integrity:
	@echo "Checking that no claim outranks its evidence..."
	@$(PYTHON) tools/check_evidence_integrity.py --json /tmp/aura_evidence_integrity.json

interiority:
	@echo "Proving the interiority layer: counterfactuals, nulls, ablation..."
	@$(PYTHON) tools/interiority_proof.py

claim-constants:
	@echo "Checking that every constant a claim cites still holds that value..."
	@$(PYTHON) tools/verify_claim_constants.py

doc-drift: reader-docs product-facts
	@echo "Checking that every file a document names is a file that exists..."
	@$(PYTHON) tools/lint_doc_drift.py --quiet
	@echo "Checking the subject-core evidence table against the runs..."
	@$(PYTHON) tools/subject_core_evidence_doc.py --check

.PHONY: reader-docs
reader-docs:
	@$(PYTHON) tools/render_reader_navigation.py --check

rlc-figures:
	@echo "Recomputing every RLC figure the documents quote from its evidence..."
	@$(PYTHON) tools/verify_rlc_figures.py --quiet

rlc-27b-inventory:
	@echo "Measuring what the 27B checkpoint swap invalidates..."
	@$(PYTHON) tools/inventory_27b_migration.py --json artifacts/migration/27b/inventory.json

rlc-27b-tissue:
	@echo "Classifying every cortex-facing tissue against the active descriptor..."
	@$(PYTHON) tools/export_active_descriptor.py --out artifacts/migration/27b/active_descriptor.json
	@$(PYTHON) tools/inventory_model_tissue_migration.py --descriptor artifacts/migration/27b/active_descriptor.json --out artifacts/migration/27b/tissue_inventory.json

rlc-27b-grounding:
	@echo "Re-deriving every grounding contract under both tokenizers..."
	@$(PYTHON) tools/verify_27b_grounding_portability.py --json artifacts/migration/27b/grounding_portability.json

rlc-27b-package:
	@echo "Materializing the fresh 27B recovery package identity..."
	@$(PYTHON) tools/materialize_27b_recovery_package.py materialize

rlc-27b-mtp:
	@echo "Checking whether the active checkpoint's MTP head is usable..."
	@$(PYTHON) tools/report_mtp_capability.py --json artifacts/migration/27b/mtp_capability.json

rlc-27b-steering-plan:
	@echo " Planning CAA steering regeneration for the active checkpoint..."
	@$(PYTHON) tools/plan_27b_steering_regeneration.py

rlc-27b-critical-path:
	@echo "Reading every CPU gate into one receipt..."
	@$(PYTHON) tools/report_27b_critical_path.py --json artifacts/migration/27b/critical_path.json

rlc-27b-queue:
	@echo " Classifying every model-dependent capability against the signed contract..."
	@$(PYTHON) tools/report_27b_migration_queue.py --json artifacts/migration/27b/migration_queue.json

rlc-27b-execution-plan:
	@echo " Counting what the recovery campaign will ask the model to do..."
	@$(PYTHON) tools/plan_27b_campaign_execution.py --json artifacts/migration/27b/execution_plan.json

rlc-27b-readiness:
	@echo "Collecting everything that still blocks the 27B recovery launch..."
	@$(PYTHON) tools/report_27b_launch_readiness.py --json artifacts/migration/27b/launch_readiness.json

rlc-27b-preflight:
	@echo "Checking the frozen 27B campaign bundle against the tree..."
	@$(PYTHON) tools/preflight_27b_recurrence_campaign.py artifacts/migration/27b/campaign_bundle.json

rlc-figures-report:
	@$(PYTHON) tools/verify_rlc_figures.py --json /tmp/aura_rlc_figures.json

doc-drift-report:
	@$(PYTHON) tools/lint_doc_drift.py --json /tmp/aura_doc_drift.json

doc-drift-baseline:
	@echo "Recording the current documentation drift baseline (it may only shrink)..."
	@$(PYTHON) tools/lint_doc_drift.py --write-baseline

test-inventory:
	@echo "Recording how many tests the tree collects (slow: full collection)..."
	@$(PYTHON) tools/record_test_inventory.py --write

module-size:
	@echo "Checking that no module grew past its size baseline..."
	@$(PYTHON) tools/lint_module_size.py

module-size-baseline:
	@echo "Recording the current module size baseline (it may only shrink)..."
	@$(PYTHON) tools/lint_module_size.py --write-baseline

enterprise-gate:
	@echo "Running enterprise static ratchet gate..."
	@AURA_TEST_MODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) tools/aura_enterprise_gate.py --root . --baseline $(ENTERPRISE_BASELINE) --fail-on-regression --skip-pytest-collect --out /tmp/aura_enterprise_gate.json
	@echo "Enterprise gate passed; report written to /tmp/aura_enterprise_gate.json"

enterprise-collect:
	@echo "Running enterprise pytest collection gate..."
	@AURA_TEST_MODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) tools/aura_enterprise_gate.py --root . --baseline $(ENTERPRISE_BASELINE) --fail-on-regression --skip-compile --out /tmp/aura_enterprise_collect_gate.json
	@echo "Enterprise collection gate passed; report written to /tmp/aura_enterprise_collect_gate.json"

enterprise-strict:
	@echo "Running strict enterprise certification gate..."
	@AURA_TEST_MODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) tools/aura_enterprise_gate.py --root . --strict

production-gate:
	@echo "Running production readiness contract..."
	@AURA_TEST_MODE=1 $(PYTHON) tools/aura_production_readiness_gate.py --out /tmp/aura_production_readiness.json
	@echo "Production readiness contract passed; report written to /tmp/aura_production_readiness.json"

frontend-contract:
	@echo " Running paired frontend access contract and production build..."
	@cd interface/static/shell && npm run test:access && npm run build

architecture-map:
	@echo "Generating operational architecture dependency map..."
	@$(PYTHON) tools/arch_map.py --write-latest --write-doc --json > /tmp/aura_architecture_map.json
	@echo "Architecture map written to artifacts/architecture/ and docs/ARCHITECTURE_MAP.md"

provenance:
	@echo "Generating SBOM and release provenance..."
	@$(PYTHON) tools/build_provenance.py --output-dir artifacts/provenance
	@echo "Provenance written to artifacts/provenance"

qualification-seals:
	@echo "Checking the code under every qualified claim..."
	@$(PYTHON) tools/lint_qualification_seals.py

activation-audit:
	@echo "Auditing active Aura loops..."
	@$(PYTHON) tools/activation_audit.py --output artifacts/activation_report.json

test:
	@echo "Running tests (bounded process chunks)..."
	@$(PYTHON) tools/run_test_chunks.py --chunks "$(TEST_CHUNKS)" --min-free-gb "$(TEST_MIN_FREE_GB)" \
		--marker "not live and not network and not external"
	@echo "Tests passed"

release-manifest:
	@echo "Building release manifest..."
	@$(PYTHON) tools/build_release_manifest.py

update:
	@echo " Release train: boring update (autostash → ff-only pull → compile sanity)..."
	@$(PYTHON) tools/release_train.py update

update-live:
	@echo " Release train: update + relaunch the live instance..."
	@$(PYTHON) tools/release_train.py update --smoke --relaunch

rollback:
	@echo "Release train: rollback to the last recorded good point..."
	@$(PYTHON) tools/release_train.py rollback

release-status:
	@$(PYTHON) tools/release_train.py status

# Single-process run (accumulates memory across ~7400 tests; the OS has
# OOM-killed it at ~83% — kept only for debugging chunk-boundary issues).
test-onepass:
	@echo "Running tests (single process — may exhaust memory)..."
	@$(PYTHON) -m pytest $(PYTEST_TARGETS)
	@echo "Tests passed"

live-test:
	@echo "Running live tests..."
	@$(PYTHON) -m pytest tests -q -m live
	@echo "Live tests passed"

typecheck:
	@echo "Running typechecker..."
	@$(PYTHON) -m mypy $(MYPY_FLAGS) $(MYPY_TARGETS)
	@echo "Typecheck passed"

# Claims that need her encoder or a model, run with them loaded: a skip fails here (U07-09). It loads her encoder and
# her record reader (DeBERTa-large), not her cortex; still, run it with her resident model stopped or with headroom.
# Only the files that carry the mark are collected: collecting every test file put another module's OpenCV guard in
# front of tests/test_finding_it_by_look.py, and the run stopped before any test.
MODEL_SUITE_FILES = $(shell grep -rlE 'pytest\.mark\.model\b' tests --include='test_*.py')
model-suite:
	@echo "Running the tests of claims that need her encoder or a model; a skip is a failure here..."
	@AURA_MODEL_SUITE=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) -m pytest -q -p no:cacheprovider \
		-m "model and not live" $(MODEL_SUITE_FILES)
	@echo "Model suite passed"

smoke:
	@echo "Running smoke suite..."
	@$(PYTHON) -m pytest $(SMOKE_TEST_TARGETS)
	@echo "Smoke suite passed"

quality: skill-scope release-ready lint-surface product-facts threat-model deps-check deps-gate lockfiles-check review-policy branch-protection-policy typed-surface source-hygiene enterprise-gate enterprise-collect production-gate frontend-contract cognitive-gate-audit shutdown-contract-audit gate-skill-closure-audit model-lane-contract-audit skill-catalog-audit skill-runtime-route-audit skill-portability-audit skill-readiness-audit model-load-audit resource-observation-audit integration-liveness architecture-map script-targets compile lint governance-lint security typecheck smoke layering state-ownership epistemic-independence module-size claim-constants interiority writing doc-drift rlc-figures evidence-integrity
	@echo "Quality gates passed"

decisive:
	@echo "Generating decisive readiness bundle..."
	@$(PYTHON) tools/proof_bundle.py --output-dir artifacts/proof_bundle/latest

aura-certify-boot:
	@echo " Running canonical boot certification..."
	@$(PYTHON) tools/certify_boot.py

aletheia-live-proof:
	@echo "Running leakage-proof Aletheia Live Proof..."
	@$(PYTHON) tools/run_aletheia_live_proof.py

certify:
	@echo "Running master certification gauntlet..."
	@$(PYTHON) tools/certify.py

behavioral-proof:
	@echo "Running behavioral proof smoke gate..."
	@$(PYTHON) tools/behavioral_proof_smoke.py --output artifacts/behavioral_proof/latest.json

proof-bundle: decisive behavioral-proof
	@echo "Proof bundle written to artifacts/proof_bundle/latest"

person-box-proof:
	@echo "Running Aura person-in-a-box proof gauntlet..."
	@set -e; \
	PROFILE="$${AURA_PERSON_BOX_PROFILE:-full}"; \
	OUT="$${AURA_PERSON_BOX_OUT:-artifacts/current/person_box_proof}"; \
	MAX_SECONDS="$${AURA_PERSON_BOX_MAX_SECONDS:-28800}"; \
	SOAK_INTERVAL="$${AURA_PERSON_BOX_SOAK_INTERVAL_SECONDS:-300}"; \
	NETWORK_FLAG=""; \
	CONTAINER_FLAG=""; \
	LIVE_MODEL_FLAG=""; \
	if [ "$${AURA_PERSON_BOX_NETWORK:-1}" = "1" ]; then NETWORK_FLAG="--network"; fi; \
	if [ "$${AURA_PERSON_BOX_REQUIRE_CONTAINER:-0}" = "1" ]; then CONTAINER_FLAG="--require-container"; fi; \
	if [ "$${AURA_PERSON_BOX_LIVE_MODEL:-1}" = "1" ]; then LIVE_MODEL_FLAG="--live-model"; fi; \
	$(PYTHON) tools/proof/run_person_in_box_gauntlet.py \
	  --profile "$$PROFILE" \
	  --out "$$OUT" \
	  --max-seconds "$$MAX_SECONDS" \
	  --soak-interval-seconds "$$SOAK_INTERVAL" \
	  --runtime-profile "$${AURA_PERSON_BOX_RUNTIME_PROFILE:-desktop}" \
	  --live-origin "$${AURA_PERSON_BOX_LIVE_ORIGIN:-api}" \
	  --live-timeout-seconds "$${AURA_PERSON_BOX_LIVE_TIMEOUT_SECONDS:-240}" \
	  $$NETWORK_FLAG \
	  $$CONTAINER_FLAG \
	  $$LIVE_MODEL_FLAG; \
	$(PYTHON) tools/proof/score_person_box_run.py "$$OUT"; \
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest tests/proof/test_person_box_artifacts.py -q
	@echo "Person-in-a-box proof artifacts written to $${AURA_PERSON_BOX_OUT:-artifacts/current/person_box_proof}"

sovereignty-proof:
	@echo "Running Aura sovereignty/reconstitution proof gauntlet..."
	@set -e; \
	PROFILE="$${AURA_SOVEREIGNTY_PROFILE:-smoke}"; \
	OUT="$${AURA_SOVEREIGNTY_OUT:-artifacts/current/aura_sovereignty_proof_bundle}"; \
	MAX_SECONDS="$${AURA_SOVEREIGNTY_MAX_SECONDS:-300}"; \
	HIDDEN_VARIANTS="$${AURA_SOVEREIGNTY_HIDDEN_VARIANTS:-4}"; \
	LIVE_RUNTIME_FLAG=""; \
	if [ "$${AURA_SOVEREIGNTY_LIVE_RUNTIME:-0}" = "1" ]; then LIVE_RUNTIME_FLAG="--live-runtime"; fi; \
	$(PYTHON) tools/proof/run_sovereign_reconstitution_gauntlet.py \
	  --profile "$$PROFILE" \
	  --out "$$OUT" \
	  --max-seconds "$$MAX_SECONDS" \
	  --hidden-variant-count "$$HIDDEN_VARIANTS" \
	  $$LIVE_RUNTIME_FLAG; \
	$(PYTHON) tools/proof/score_sovereignty_run.py "$$OUT"; \
	AURA_SOVEREIGNTY_LIVE_RUNTIME=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest tests/proof/test_sovereignty_artifacts.py -q
	@echo "Sovereignty proof artifacts written to $${AURA_SOVEREIGNTY_OUT:-artifacts/current/aura_sovereignty_proof_bundle}"

# ─── Bench / chaos / longevity ────────────────────────────────────────────

bench:
	@$(PYTHON) -c "import asyncio; from aura_bench.runner import run_all, write_report; r=asyncio.run(run_all()); write_report(r); print('bench done')"

courtroom:
	@$(PYTHON) -m aura_bench.courtroom.courtroom

baselines:
	@$(PYTHON) -m aura_bench.baselines.runner

longevity:
	@$(PYTHON) -m tools.longevity.run_gauntlet --profile 24h_no_user

longevity-24h: longevity

chaos:
	@$(PYTHON) -m tools.chaos.injector --kind random

clean-bench:
	@rm -rf ~/.aura/data/bench
	@echo "cleaned ~/.aura/data/bench"

aletheia-validate:
	@echo "Validating committed Aletheia Tier 5 evidence..."
	@$(PYTHON) tools/validate_aletheia_tier5.py \
	  --artifacts artifacts/aletheia \
	  --out artifacts/current/aletheia_tier5_validation.json
	@echo "Aletheia Tier 5 evidence validated"

# ─── Enterprise Product Targets ──────────────────────────────────────────

setup-prod:
	@echo "Production setup: creating virtualenv (.venv) and installing pinned requirements"
	@if [ ! -d .venv ]; then $(PYTHON) -m venv .venv; fi
	@. .venv/bin/activate; pip install -U pip wheel
	@. .venv/bin/activate; pip install -r requirements/core.txt
	@echo "Production setup complete (fail-closed: no fallback installs)"

doctor:
	@echo "Running clean-room doctor checks..."
	@echo "  Checking Python version (3.12 required)..."
	@$(PYTHON) -c "import sys; v=sys.version_info; assert (v.major, v.minor) == (3, 12), f'Python 3.12 required, found {v.major}.{v.minor} — see .python-version'; print(f'  Python {v.major}.{v.minor}.{v.micro}')"
	@echo "  Checking git state..."
	@git rev-parse --git-dir >/dev/null 2>&1 || { echo "  Not a git checkout: source integrity cannot be verified"; exit 1; }
	@echo "  Git checkout present (commit $$(git rev-parse --short HEAD))"
	@echo "  Checking production dependencies..."
	@$(PYTHON) -c "import fastapi, pydantic, httpx, psutil, structlog, aiosqlite, yaml; print('  Production dependencies present')"
	@echo "  Checking critical imports..."
	@$(PYTHON) -c "import aura_main; print('  aura_main imports OK')"
	@$(PYTHON) -c "from core.runtime.mode import get_mode, mode_context; print(f'  Runtime mode: {get_mode().value}')"
	@$(PYTHON) -c "from core.container import ServiceContainer; print('  ServiceContainer imports OK')"
	@$(PYTHON) -c "from core.will import UnifiedWill; print('  UnifiedWill imports OK')"
	@$(PYTHON) -c "from core.governance.will_gate import will_gated, WillRefused, audit_will_coverage; print('  Will gate imports OK')"
	@$(PYTHON) -c "from core.resilience.memory_watchdog import MemoryWatchdog; print('  MemoryWatchdog imports OK')"
	@$(PYTHON) -c "from core.organism.welfare import get_welfare_model; print('  Welfare model imports OK')"
	@$(PYTHON) -c "from core.conversation.self_claim_verifier import verify_self_claims; print('  Self-claim verifier imports OK')"
	@echo "  Checking local data paths..."
	@$(PYTHON) -c "from pathlib import Path; missing=[p for p in ('data', 'logs') if not Path(p).is_dir()]; assert not missing, f'missing local data dirs: {missing} (run from the repo root after setup)'; print('  Local data paths present')"
	@echo "  Checking compilation..."
	@$(PYTHON) -m compileall -q core aura_main.py
	@echo "  Checking test collection..."
	@AURA_TEST_MODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest -p pytest_asyncio.plugin --collect-only -q 2>/dev/null | tail -1
	@echo "Doctor checks passed"
	@echo "Code is healthy. For the runtime environment (disk/RAM/port/.env/models/lockfile): make preflight"

preflight:
	@echo "Running runtime-environment preflight..."
	@$(PYTHON) tools/runtime_preflight.py

# Dependency-vulnerability audit. Waivers are EXPLICIT and documented in
# docs/DEPENDENCY_AUDIT.md — never silently ignore a finding.
#   CVE-2025-3000: torch.jit.script memory corruption — function never
#   called anywhere in this codebase (verified by grep gate below), local
#   attack vector only, no fixed torch release exists yet.
AUDIT_WAIVERS := --ignore-vuln CVE-2025-3000
audit-deps:
	@echo "Auditing installed dependencies against known vulnerabilities..."
	@if grep -rn "torch\.jit\.script" core/ tools/ aura_main.py --include="*.py" 2>/dev/null; then \
		echo "torch.jit.script is now in use — the CVE-2025-3000 waiver no longer holds; remove it."; \
		exit 1; \
	fi
	@$(PYTHON) -m pip_audit --skip-editable --progress-spinner off $(AUDIT_WAIVERS)
	@echo "Dependency audit clean (waivers: see docs/DEPENDENCY_AUDIT.md)"

DIAGNOSTIC_BUNDLE_PATH ?= /tmp/aura_diagnostics/bundle.tar.gz

diagnostic-bundle:
	@echo "Creating diagnostic bundle..."
	@$(PYTHON) -m core.runtime.operator_cli doctor --bundle --bundle-path "$(DIAGNOSTIC_BUNDLE_PATH)"

backup:
	@echo "Creating verified state backup..."
	@$(PYTHON) tools/state_backup.py create

backup-verify:
	@echo "Restore-verifying newest backup archive..."
	@$(PYTHON) tools/state_backup.py verify

restore:
	@echo "Restoring from backup..."
	@if [ -z "$(BACKUP)" ]; then echo "Usage: make restore BACKUP=<path>"; exit 1; fi
	@$(PYTHON) tools/state_backup.py restore --archive $(BACKUP) $(if $(filter 1,$(FORCE)),--force,)

restore-drill:
	@$(PYTHON) tools/state_backup.py drill $(if $(BACKUP),--archive "$(BACKUP)",)

restore-test:
	@echo "Running restore drill: back up, damage a scratch copy, restore it, prove the repair..."
	@$(PYTHON) tools/state_backup.py create
	@$(MAKE) restore-drill

# Her data, exported or removed for real (tools/her_data.py). Until 1 December 2026 these only slept and printed that
# they were done. A purge is refused while she runs, rests on a verified backup kept apart, and wants its phrase typed.
memory-export:
	@echo "Her memories are kept across many stores, and nothing in her code names which: the export holds all her data."
	@$(PYTHON) tools/her_data.py export

memory-purge:
	@echo "Refused: nothing in her code names which of her stores are memories, so none can be removed alone."
	@echo "make data-purge removes all her data, and says what it removed and how to put it back."
	@exit 1

data-export:
	@$(PYTHON) tools/her_data.py export

data-purge:
	@$(PYTHON) tools/her_data.py purge --confirm "$(CONFIRM)"

log-purge:
	@$(PYTHON) tools/her_data.py purge-logs --confirm "$(CONFIRM)"

identity-reset:
	@echo "Refused: nothing in her code names which of her stores hold who she has become, or a first state to go"
	@echo "back to. Resetting her now could only remove everything; make data-purge does that, and says so."
	@exit 1

longevity-4h:
	@echo " Running 4-hour stability soak (real-time endurance)..."
	@$(PYTHON) -m tools.longevity.run_longevity_soak --duration-s 14400 --tick-s 30 --out artifacts/current/longevity_4h

# ─── Closeout Rubric ─────────────────────────────────────────────────────

closeout-audit:
	@echo "Running Aura closeout all-line source audit checkpoint..."
	@OUT="$${AURA_CLOSEOUT_OUT:-artifacts/current/closeout_audit}"; \
	DIRTY_FLAG=""; \
	if [ "$${AURA_CLOSEOUT_ALLOW_DIRTY:-0}" = "1" ]; then DIRTY_FLAG="--allow-dirty"; fi; \
	GATE_FLAG="--run-gates"; \
	if [ "$${AURA_CLOSEOUT_RUN_GATES:-1}" = "0" ]; then GATE_FLAG=""; fi; \
	$(PYTHON) tools/closeout/run_codebase_closeout_audit.py \
	  --out "$$OUT" \
	  $$DIRTY_FLAG \
	  $$GATE_FLAG
	@echo "Closeout audit artifacts written to $${AURA_CLOSEOUT_OUT:-artifacts/current/closeout_audit}"

closeout-semantic-status:
	@echo "Summarizing Aura semantic closeout review coverage..."
	@$(PYTHON) tools/closeout/semantic_review_ledger.py status

closeout-rubric:
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════════╗"
	@echo "║          AURA 1.0 ENTERPRISE CLOSEOUT RUBRIC               ║"
	@echo "╚══════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "Checking all 20 closeout criteria..."
	@echo ""
	@fail=0; \
	check() { \
	  label="$$1"; shift; \
	  printf "%s" "$$label"; \
	  if "$$@" >/dev/null 2>/dev/null; then echo " "; else echo " "; fail=1; fi; \
	}; \
	check "  1. Clean install (make setup)..........." make setup-prod; \
	check "  2. Canonical boot path (boot_aura_runtime)..." $(PYTHON) -c "from aura_main import boot_aura_runtime"; \
	check "  3. Mode separation (AURA_MODE)..." $(PYTHON) -c "from core.runtime.mode import get_mode; get_mode()"; \
	check "  4. Will/Authority governance..." $(PYTHON) -c "from core.will import UnifiedWill"; \
	check "  5. State gateway..." $(PYTHON) -c "from core.state.state_gateway import StateGateway"; \
	check "  6. Compilation..." make compile; \
	check "  7. Lint..." make lint; \
	check "  8. SBOM/provenance..." test -f tools/build_provenance.py; \
	check "  9. Security scan..." make security; \
	check " 10. OWASP ASVS mapping..." test -f security/OWASP_ASVS_MAPPING.md; \
	check " 11. OWASP LLM mapping..." test -f security/OWASP_LLM_MAPPING.md; \
	check " 12. Threat model..." test -f security/threat_model.md; \
	check " 13. SLO docs..." test -f docs/SLO.md; \
	check " 14. Operator guide..." test -f docs/OPERATOR_GUIDE.md; \
	check " 15. Backup/restore..." $(MAKE) restore-drill; \
	check " 16. Privacy controls..." test -f DATA_CARD.md; \
	check " 17. AI System Card..." test -f AI_SYSTEM_CARD.md; \
	check " 18. Permission matrix..." test -f security/permission_matrix.md; \
	check " 19. Human override..." test -f HUMAN_OVERRIDE_POLICY.md; \
	check " 20. Known failure modes..." test -f KNOWN_FAILURE_MODES.md; \
	echo ""; \
	echo "══════════════════════════════════════════════════════════════"; \
	exit $$fail

# ─── Gold Master Seal ─────────────────────────────────────────────────────
# Single-command verification that Aura is sealed for indefinite operation.
# This is not a test suite — it's a production readiness certification.

.PHONY: seal seal-quick

seal-quick: compile lint source-hygiene
	@echo "Running quick seal checks..."
	@$(PYTHON) -c "\
from core.governance.will_gate import audit_will_coverage; \
report = audit_will_coverage(strict=False); \
print(f'  Will coverage: {report[\"total_gated\"]} methods gated, {len(report[\"missing\"])} missing'); \
"
	@$(PYTHON) -c "\
from core.governance.feature_flags import get_feature_flags; \
flags = get_feature_flags(); \
all_flags = flags.get_all(); \
enabled = sum(1 for v in all_flags.values() if v); \
print(f'  Feature flags: {enabled}/{len(all_flags)} enabled'); \
"
	@$(PYTHON) -c "\
from core.observability.metrics import check_readiness; \
r = check_readiness(); \
print(f'  Readiness: {r[\"status\"]} ({len(r.get(\"issues\", []))} issues)'); \
"
	@echo "Quick seal checks passed"

seal: quality seal-quick
	@echo ""
	@echo "══════════════════════════════════════════════════════"
	@echo " AURA GOLD MASTER SEAL — PRODUCTION READINESS"
	@echo "══════════════════════════════════════════════════════"
	@echo ""
	@echo "  All quality gates passed."
	@echo "  All seal verification checks passed."
	@echo "  Aura passed the configured local seal gates for this profile."
	@echo "  Claims are limited to the evidence in CLAIMS_MATRIX.md."
	@echo ""
	@echo "══════════════════════════════════════════════════════"

final-proof:
	python -m compileall -q aura_main.py core aura interface skills tools scripts proof_kernel
	python tools/run_proof_step.py --name pytest_collect_guarded --timeout 900 \
	  --artifact artifacts/current/proof_steps/pytest_collect_guarded.json -- \
	  env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -p pytest_asyncio.plugin --collect-only -q
	python tools/run_proof_step.py --name pytest_collect_autoload --timeout 900 \
	  --artifact artifacts/current/proof_steps/pytest_collect_autoload.json -- \
	  pytest --collect-only -q
	python tools/run_proof_step.py --name flagship_readiness --timeout 900 \
	  --artifact artifacts/current/proof_steps/flagship_readiness.json -- \
	  python -m core.runtime.flagship_readiness --strict .
	python tools/aura_enterprise_gate.py \
	  --root . \
	  --baseline config/aura_enterprise_gate_baseline.json \
	  --fail-on-regression \
	  --out artifacts/current/enterprise_gate.json
	python tools/aura_production_readiness_gate.py \
	  --out artifacts/current/production_readiness.json
	python tools/arch_map.py \
	  --write-latest \
	  --json > artifacts/current/architecture_map.json
	python tools/production_surface_lint.py \
	  --scope production \
	  --out artifacts/current/production_surface_lint.json
	python tools/proof_integrity_lint.py \
	  --scope production \
	  --out artifacts/current/proof_integrity_lint.json
	python tools/run_proof_step.py --name live_desktop_runtime --timeout $${AURA_FINAL_PROOF_LIVE_TIMEOUT_SECONDS:-1200} \
	  --artifact artifacts/current/proof_steps/live_desktop_runtime.json -- \
	  python tools/live_boot_proof.py \
	  --mode desktop \
	  --port $${AURA_FINAL_PROOF_LIVE_PORT:-8013} \
	  --conversation-soak-turns $${AURA_FINAL_PROOF_LIVE_SOAK_TURNS:-12} \
	  --restart-continuity \
	  --boot-timeout $${AURA_FINAL_PROOF_LIVE_BOOT_TIMEOUT_SECONDS:-420} \
	  --out-dir artifacts/current/live_desktop_runtime
	python tools/run_proof_step.py --name dnu_agi_battery --timeout 7200 \
	  --artifact artifacts/current/proof_steps/dnu_agi_battery.json -- \
	  python tools/agi/run_dnu_agi_proof_battery.py \
	  --full \
	  --model-tier primary \
	  --enable-structured-proof-solver \
	  --stop-existing-runtime \
	  --out artifacts/current/agi_live
	python tools/run_proof_step.py --name dnu_bundle_validate --timeout 600 \
	  --artifact artifacts/current/proof_steps/dnu_bundle_validate.json -- \
	  python tools/agi/validate_dnu_final_bundle.py \
	  artifacts/current/agi_live
	python tools/run_proof_step.py --name agency_emergence_battery --timeout 7200 \
	  --artifact artifacts/current/proof_steps/agency_emergence_battery.json -- \
	  python tools/agency/run_agency_emergence_battery.py \
	  --full \
	  --out artifacts/current/agency_emergence_boxed_entity
	python tools/agency/validate_agency_emergence_bundle.py \
	  artifacts/current/agency_emergence_boxed_entity
	python tools/run_proof_step.py --name external_live_validation --timeout 5400 \
	  --artifact artifacts/current/proof_steps/external_live_validation.json -- \
	  python tools/external_validation/run_external_live_validation.py \
	  --full \
	  --out artifacts/current/external_live_validation
	python tools/external_validation/validate_external_live_bundle.py \
	  artifacts/current/external_live_validation
	python tools/run_proof_step.py --name unified_scenario --timeout 3600 \
	  --artifact artifacts/current/proof_steps/unified_scenario.json -- \
	  python tools/integration/run_unified_aura_scenario.py \
	  --out artifacts/current/unified_system_scenario
	python tools/integration/validate_unified_aura_scenario.py \
	  artifacts/current/unified_system_scenario
	python tools/run_proof_step.py --name continual_learning_battery --timeout 5400 \
	  --artifact artifacts/current/proof_steps/continual_learning_battery.json -- \
	  python tools/learning/run_continual_learning_battery.py \
	  --full \
	  --out artifacts/current/continual_learning
	python tools/learning/validate_continual_learning_bundle.py \
	  artifacts/current/continual_learning
	python tools/run_proof_step.py --name novel_environment_battery --timeout 5400 \
	  --artifact artifacts/current/proof_steps/novel_environment_battery.json -- \
	  python tools/environments/run_novel_environment_battery.py \
	  --full \
	  --out artifacts/current/novel_environment_adaptation
	python tools/environments/validate_novel_environment_bundle.py \
	  artifacts/current/novel_environment_adaptation
	python tools/longevity/run_longevity_soak.py \
	  --profile proof \
	  --out artifacts/current/longevity_soak
	python tools/longevity/validate_longevity_soak.py \
	  artifacts/current/longevity_soak
	python tools/receipt_coverage_validator.py \
	  --artifacts artifacts/current
	python tools/validate_aletheia_tier5.py \
	  --artifacts artifacts/aletheia \
	  --out artifacts/current/aletheia_tier5_validation.json
	python tools/artifact_consistency_validator.py \
	  --artifacts artifacts/current
	python tools/final_claim_validator.py \
	  --claims CLAIMS_MATRIX.md \
	  --artifacts artifacts/current

app:
	@echo " Ensuring Aura.app matches HEAD..."
	@$(PYTHON) tools/app_bundle_freshness.py ensure

app-check:
	@$(PYTHON) tools/app_bundle_freshness.py check

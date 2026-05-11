from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNTIME_TRIALS_INSTRUCTION_PATH = (
    _REPO_ROOT / ".github" / "instructions" / "runtime-trials.instructions.md"
)
_EXPERIMENTS_INSTRUCTION_PATH = (
    _REPO_ROOT / ".github" / "instructions" / "experiments.instructions.md"
)
_CONFIG_INSTRUCTION_PATH = (
    _REPO_ROOT / ".github" / "instructions" / "config.instructions.md"
)


def _load_instruction(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _extract_frontmatter_apply_to(content: str) -> str:
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        raise AssertionError(
            "Instruction file must start with YAML frontmatter delimiter '---'."
        )

    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("applyTo:"):
            raw_value = line.partition(":")[2].strip()
            if raw_value.startswith('"') and raw_value.endswith('"'):
                return raw_value[1:-1]
            return raw_value

    raise AssertionError(
        "Instruction file frontmatter is missing required applyTo field."
    )


def _require_contains(content: str, needle: str, message: str) -> None:
    if needle not in content:
        raise AssertionError(message)


def _require_equal(actual: str, expected: str, message: str) -> None:
    if actual != expected:
        raise AssertionError(f"{message} Expected '{expected}', got '{actual}'.")


def test_runtime_trials_instruction_applyto_scope_is_stable() -> None:
    content = _load_instruction(_RUNTIME_TRIALS_INSTRUCTION_PATH)
    apply_to = _extract_frontmatter_apply_to(content)

    _require_equal(
        apply_to,
        "{config/runtime/trials/**,scripts/ops/run_ingest_trial.py}",
        "runtime-trials instructions applyTo scope mismatch.",
    )


def test_runtime_trials_instruction_has_required_guardrails() -> None:
    content = _load_instruction(_RUNTIME_TRIALS_INSTRUCTION_PATH)

    _require_contains(
        content,
        "runtime_yaml -> env_overrides -> trial_profile -> run_payload",
        "runtime-trials instructions must declare precedence contract.",
    )
    _require_contains(
        content,
        "**DO NOT** define production infrastructure baselines in trial profiles",
        "runtime-trials instructions must block production infra baselines in trial profiles.",
    )
    _require_contains(
        content,
        "**DO NOT** commit secrets, credentials, or tokens in trial profile YAML.",
        "runtime-trials instructions must block secrets in trial profiles.",
    )


def test_experiments_instruction_applyto_scope_is_stable() -> None:
    content = _load_instruction(_EXPERIMENTS_INSTRUCTION_PATH)
    apply_to = _extract_frontmatter_apply_to(content)

    _require_equal(
        apply_to,
        "{config/runtime/experiments/**,config/runtime/models/tasks/**,scripts/quality/experiments/**}",
        "experiments instructions applyTo scope mismatch.",
    )


def test_experiments_instruction_has_required_guardrails() -> None:
    content = _load_instruction(_EXPERIMENTS_INSTRUCTION_PATH)

    _require_contains(
        content,
        "**DO NOT** define production infra defaults in experiment-plane files.",
        "experiments instructions must block production infra defaults in experiment plane.",
    )
    _require_contains(
        content,
        "**DO NOT** define global API policy baselines in experiment-plane files.",
        "experiments instructions must block global API policy baselines in experiment plane.",
    )


def test_config_instruction_contains_dual_plane_placement_matrix() -> None:
    content = _load_instruction(_CONFIG_INSTRUCTION_PATH)

    _require_contains(
        content,
        "Dual-Plane Placement Matrix",
        "config instructions must include dual-plane placement matrix section.",
    )
    _require_contains(
        content,
        "| Runtime baseline |",
        "config instructions must define runtime baseline row in matrix.",
    )
    _require_contains(
        content,
        "| Runtime trials   |",
        "config instructions must define runtime trials row in matrix.",
    )
    _require_contains(
        content,
        "| Experiment plane |",
        "config instructions must define experiment plane row in matrix.",
    )
    _require_contains(
        content,
        "| Schema layer     |",
        "config instructions must define schema layer row in matrix.",
    )


def test_config_instruction_contains_trial_precedence_contract() -> None:
    content = _load_instruction(_CONFIG_INSTRUCTION_PATH)
    precedence_contract = (
        "Effective precedence for ingest trials is `runtime_yaml -> env_overrides -> "
        "trial_profile -> run_payload`."
    )

    _require_contains(
        content,
        precedence_contract,
        "config instructions must include trial precedence contract.",
    )

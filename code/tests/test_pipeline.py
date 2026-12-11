"""Integration checks for the frozen v2 scenario and matching configuration."""

import json
from pathlib import Path

import pytest
import yaml

from ttc_replan.experiment import (
    MAIN_CONFIRMATORY_CELLS,
    MAIN_CONFIRMATORY_EXCLUDED_CELLS,
    _build_parser,
    _prepare_main_confirmatory,
    _required_seed_counts,
    _resolve_output_dir,
    _seed_paths,
    assert_main_confirmatory_invocation,
    cell_failed_all_three_cycles,
    wave3_main_clearance,
    generate_disjoint_role_seeds,
    load_seeds,
    main_confirmatory_whitelist,
    resolve_matching_cycle,
    role_seed,
)
from ttc_replan.reproducibility import path_is_ignored
from ttc_replan.scenarios import scenario_names
from ttc_replan.simulator import load_config


ROOT = Path(__file__).resolve().parents[1]


def test_config_scenarios_match_frozen_spec_and_builders():
    raw, _ = load_config(ROOT / "configs" / "config.yaml")
    spec = yaml.safe_load(
        (ROOT / "configs" / "scenarios_v2.yaml").read_text(encoding="utf-8")
    )
    spec_ids = [item["id"] for item in spec["scenarios"]]
    assert list(raw["scenarios"]) == list(scenario_names()) == spec_ids
    assert spec_ids == [
        "open-crossing",
        "maze-office",
        "corridor-hard",
        "heldout-intersection-cut-in",
    ]
    assert [float(value) for value in raw["tau_levels"]] == [
        0.3,
        0.6,
        1.0,
        1.5,
        2.5,
        4.0,
    ]
    assert spec["canonical_run_allowed"] is True
    assert raw["matching"]["acceptance_min"] == 0.95
    assert raw["matching"]["acceptance_max"] == 1.05
    assert int(raw["seeds"]["n_calibration"]) == 30
    assert int(raw["seeds"]["n_validation"]) == 30


def test_run_artifacts_do_not_count_as_source_edits(tmp_path: Path):
    root = tmp_path / "repo"
    output = root / "results" / "matching" / "v2_cv"
    output.mkdir(parents=True)
    pointer = root / "results" / "matching" / "LATEST_V2_RUN.txt"
    assert path_is_ignored(
        root, "results/matching/v2_cv/calibration_periods.yaml", [output, pointer]
    )
    assert path_is_ignored(
        root, "results/matching/LATEST_V2_RUN.txt", [output, pointer]
    )
    assert not path_is_ignored(root, "ttc_replan/experiment.py", [output, pointer])


def test_cycle1_seed_files_match_role_generator():
    expected = {
        "calibration": ("configs/seeds_calibration.txt", 30),
        "validation": ("configs/seeds_validation.txt", 30),
        "main": ("configs/seeds_main.txt", 100),
    }
    for role, (relative, count) in expected.items():
        assert load_seeds(ROOT / relative) == [role_seed(role, i) for i in range(count)]


def test_cycle2_seed_files_are_disjoint_from_reserved_roles():
    reserved: set[int] = set()
    for relative in (
        "configs/seeds_calibration.txt",
        "configs/seeds_validation.txt",
        "configs/seeds_main.txt",
        "configs/seeds_pilot.txt",
    ):
        reserved.update(load_seeds(ROOT / relative))
    assert len(reserved) == 170
    calibration, rejected_calibration = generate_disjoint_role_seeds(
        "calibration-c2", 30, reserved
    )
    validation, rejected_validation = generate_disjoint_role_seeds(
        "validation-v2", 30, reserved | set(calibration)
    )
    assert rejected_calibration == []
    assert rejected_validation == []
    assert load_seeds(ROOT / "configs/seeds_matching_wave2_calibration.txt") == calibration
    assert load_seeds(ROOT / "configs/seeds_matching_wave2_validation.txt") == validation
    assert set(calibration).isdisjoint(reserved)
    assert set(validation).isdisjoint(reserved)
    assert set(calibration).isdisjoint(validation)


def test_matching_cycle_selects_seed_files_and_run_directory():
    raw, _ = load_config(ROOT / "configs" / "config.yaml")
    cycle1 = _build_parser().parse_args(["--full", "--phase", "calibrate"])
    assert resolve_matching_cycle(raw, cycle1) == 1
    cycle1_paths = _seed_paths(raw, cycle1, 1)
    assert cycle1_paths["calibration"].name == "seeds_calibration.txt"
    assert cycle1_paths["validation"].name == "seeds_validation.txt"

    cycle2 = _build_parser().parse_args(
        ["--full", "--phase", "calibrate", "--matching-cycle", "2"]
    )
    assert resolve_matching_cycle(raw, cycle2) == 2
    cycle2_paths = _seed_paths(raw, cycle2, 2)
    assert cycle2_paths["calibration"] == ROOT / "configs" / "seeds_matching_wave2_calibration.txt"
    assert cycle2_paths["validation"] == ROOT / "configs" / "seeds_matching_wave2_validation.txt"
    assert cycle2_paths["main"] == ROOT / "configs" / "seeds_main.txt"
    output = _resolve_output_dir(
        cycle2, ROOT / "results", "calibrate", quick=False, cycle=2
    )
    assert output == (ROOT / "results" / "matching" / "matching_wave2").resolve()
    smoke = _resolve_output_dir(
        cycle2, ROOT / "results", "calibrate", quick=True, cycle=2
    )
    assert smoke.name == "smoke_matching_wave2"


def test_matching_cycle_cli_overrides_config():
    forced_cycle1 = _build_parser().parse_args(["--matching-cycle", "1"])
    assert resolve_matching_cycle({"matching": {"cycle": 2}}, forced_cycle1) == 1
    from_config = _build_parser().parse_args(["--phase", "validate"])
    assert resolve_matching_cycle({"matching": {"cycle": 2}}, from_config) == 2
    with pytest.raises(ValueError, match="1, 2, or 3"):
        resolve_matching_cycle({"matching": {"cycle": 9}}, from_config)


def test_wave3_seed_files_are_disjoint_from_earlier_batches():
    reserved_files = (
        "configs/seeds_calibration.txt",
        "configs/seeds_validation.txt",
        "configs/seeds_main.txt",
        "configs/seeds_pilot.txt",
        "configs/seeds_matching_wave2_calibration.txt",
        "configs/seeds_matching_wave2_validation.txt",
    )
    reserved: set[int] = set()
    for relative in reserved_files:
        reserved.update(load_seeds(ROOT / relative))
    assert len(reserved) == 230
    calibration, rejected_calibration = generate_disjoint_role_seeds(
        "calibration-c3", 50, reserved
    )
    validation, rejected_validation = generate_disjoint_role_seeds(
        "validation-v3", 50, reserved | set(calibration)
    )
    assert rejected_calibration == []
    assert rejected_validation == []
    assert load_seeds(ROOT / "configs/seeds_matching_wave3_calibration.txt") == calibration
    assert load_seeds(ROOT / "configs/seeds_matching_wave3_validation.txt") == validation
    assert len(calibration) == 50
    assert len(validation) == 50
    assert set(calibration).isdisjoint(reserved)
    assert set(validation).isdisjoint(reserved)
    assert set(calibration).isdisjoint(validation)
    assert set(calibration).isdisjoint(load_seeds(ROOT / "configs/seeds_main.txt"))


def test_matching_cycle_3_uses_c3_v3_and_fifty_seeds():
    raw, _ = load_config(ROOT / "configs" / "config.yaml")
    wave3 = _build_parser().parse_args(
        ["--full", "--phase", "calibrate", "--matching-cycle", "3"]
    )
    assert resolve_matching_cycle(raw, wave3) == 3
    paths = _seed_paths(raw, wave3, 3)
    assert paths["calibration"] == ROOT / "configs" / "seeds_matching_wave3_calibration.txt"
    assert paths["validation"] == ROOT / "configs" / "seeds_matching_wave3_validation.txt"
    assert paths["main"] == ROOT / "configs" / "seeds_main.txt"
    output = _resolve_output_dir(
        wave3, ROOT / "results", "calibrate", quick=False, cycle=3
    )
    assert output == (ROOT / "results" / "matching" / "matching_wave3").resolve()
    smoke = _resolve_output_dir(
        wave3, ROOT / "results", "calibrate", quick=True, cycle=3
    )
    assert smoke.name == "smoke_matching_wave3"
    full_counts = _required_seed_counts(raw["seeds"], cycle=3, is_full=True)
    assert full_counts == {"calibration": 50, "validation": 50, "main": 100}
    cycle1_counts = _required_seed_counts(raw["seeds"], cycle=1, is_full=True)
    assert cycle1_counts["calibration"] == 30
    assert cycle1_counts["validation"] == 30
    assert _required_seed_counts(raw["seeds"], cycle=3, is_full=False) == {
        "calibration": 2,
        "validation": 2,
        "main": 2,
    }


def _wave3_quality_row(scenario: str, tau: float, accepted: bool) -> dict:
    return {
        "scenario": scenario,
        "tau": tau,
        "accepted": int(accepted),
        "ratio_r_per_over_r_et": 1.0 if accepted else 0.9,
    }


_DEVELOPMENT = ("open-crossing", "maze-office", "corridor-hard")
_TAUS = (0.3, 0.6, 1.0, 1.5, 2.5, 4.0)
_HELDOUT = "heldout-intersection-cut-in"


def _wave3_quality(failed: set[tuple[str, float]]) -> list[dict]:
    rows = []
    for scenario in (*_DEVELOPMENT, _HELDOUT):
        for tau in _TAUS:
            rows.append(
                _wave3_quality_row(scenario, tau, (scenario, tau) not in failed)
            )
    return rows


def test_wave3_clearance_follows_the_preregistered_counts():
    development_pass = _wave3_quality(
        {(_HELDOUT, tau) for tau in _TAUS}
    )
    heldout_fail = wave3_main_clearance(
        development_pass,
        development_scenarios=_DEVELOPMENT,
        tau_levels=_TAUS,
    )
    assert heldout_fail["n_passed"] == 18
    assert heldout_fail["n_pairs"] == 24
    assert heldout_fail["cleared"] is True
    assert heldout_fail["full_main_cleared"] is False
    assert heldout_fail["protocol_redesign_required"] is False
    assert heldout_fail["development_scenarios_fully_passed"] is True
    assert len(heldout_fail["confirmatory_pairs"]) == 18

    all_pass = wave3_main_clearance(
        _wave3_quality(set()),
        development_scenarios=_DEVELOPMENT,
        tau_levels=_TAUS,
    )
    assert all_pass["full_main_cleared"] is True
    assert all_pass["cleared"] is False

    seventeen = _wave3_quality(
        {(_HELDOUT, tau) for tau in _TAUS} | {("open-crossing", 0.3)}
    )
    middle = wave3_main_clearance(
        seventeen,
        development_scenarios=_DEVELOPMENT,
        tau_levels=_TAUS,
    )
    assert middle["n_passed"] == 17
    assert middle["cleared"] is False
    assert middle["protocol_redesign_required"] is False
    assert middle["development_scenarios_fully_passed"] is False

    eleven = _wave3_quality(
        {(scenario, tau) for scenario in _DEVELOPMENT[:2] for tau in _TAUS}
        | {(_HELDOUT, 0.3)}
    )
    redesign = wave3_main_clearance(
        eleven,
        development_scenarios=_DEVELOPMENT,
        tau_levels=_TAUS,
    )
    assert redesign["n_passed"] == 11
    assert redesign["cleared"] is False
    assert redesign["protocol_redesign_required"] is True


def test_triple_cycle_failure_requires_every_earlier_cycle():
    assert cell_failed_all_three_cycles(False, [False, False]) is True
    assert cell_failed_all_three_cycles(True, [False, False]) is False
    assert cell_failed_all_three_cycles(False, [False, True]) is False
    assert cell_failed_all_three_cycles(False, [False, None]) is False
    assert cell_failed_all_three_cycles(False, []) is False


def test_fourteen_wave3_passes_do_not_clear_automatic_main():
    """The pre-registered 18-cell cutoff stays in force for an automatic run."""

    failed = {
        ("open-crossing", 0.3),
        ("open-crossing", 0.6),
        ("open-crossing", 1.0),
        ("maze-office", 1.0),
        *{(_HELDOUT, tau) for tau in _TAUS},
    }
    clearance = wave3_main_clearance(
        _wave3_quality(failed),
        development_scenarios=_DEVELOPMENT,
        tau_levels=_TAUS,
    )
    assert clearance["n_passed"] == 14
    assert clearance["cleared"] is False
    assert clearance["full_main_cleared"] is False
    assert clearance["protocol_redesign_required"] is False
    assert clearance["development_scenarios_fully_passed"] is False
    assert len(clearance["confirmatory_pairs"]) == 14


def test_main_confirmatory_whitelist_is_the_named_wave3_passes():
    flags = json.loads(
        (
            ROOT / "configs" / "frozen" / "main_confirmatory" / "analysis_flags.json"
        ).read_text(encoding="utf-8")
    )
    whitelist = main_confirmatory_whitelist(flags)
    assert whitelist == list(MAIN_CONFIRMATORY_CELLS)
    assert len(whitelist) == 14
    excluded = {pair for pair in MAIN_CONFIRMATORY_EXCLUDED_CELLS}
    assert not excluded.intersection(whitelist)
    heldout = [pair for pair in excluded if pair[0] == _HELDOUT]
    assert len(heldout) == 6
    spec = yaml.safe_load(
        (ROOT / "configs" / "scenarios_v2.yaml").read_text(encoding="utf-8")
    )
    assert _HELDOUT in [item["id"] for item in spec["scenarios"]]

    forged = json.loads(json.dumps(flags))
    for cell in forged["cells"]:
        if cell["scenario"] == _HELDOUT and cell["tau"] == 0.3:
            cell["confirmatory"] = True
            cell["et_per_safety_claim"] = True
    with pytest.raises(ValueError, match="outside the confirmatory whitelist"):
        main_confirmatory_whitelist(forged)


def test_main_confirmatory_invocation_refuses_full_main_paths():
    assert_main_confirmatory_invocation(
        cycle=3, phase="main", is_full=True, force_main=False
    )
    with pytest.raises(RuntimeError):
        assert_main_confirmatory_invocation(
            cycle=3, phase="all", is_full=True, force_main=False
        )
    with pytest.raises(RuntimeError):
        assert_main_confirmatory_invocation(
            cycle=3, phase="main", is_full=True, force_main=True
        )
    with pytest.raises(RuntimeError):
        assert_main_confirmatory_invocation(
            cycle=1, phase="main", is_full=True, force_main=False
        )
    parser = _build_parser()
    args = parser.parse_args(
        ["--full", "--phase", "main", "--matching-cycle", "3", "--main-confirmatory"]
    )
    assert args.main_confirmatory is True
    assert args.force_main is False


def test_main_confirmatory_prepare_copies_frozen_periods_and_blocks_full_main(tmp_path):
    raw, _ = load_config(ROOT / "configs" / "config.yaml")
    periods, whitelist, meta = _prepare_main_confirmatory(
        tmp_path,
        [str(item) for item in raw["scenarios"]],
        [float(item) for item in raw["tau_levels"]],
        n_main_seeds=100,
    )
    assert len(whitelist) == 14
    assert meta["expected_episodes"] == 2800
    assert meta["periods_sha256"]
    source = ROOT / "configs" / "frozen" / "main_confirmatory" / "calibration_periods.yaml"
    assert (tmp_path / "calibration_periods.yaml").read_bytes() == source.read_bytes()
    for scenario, tau in whitelist:
        assert periods[(scenario, float(tau))] > 0
    for scenario, tau in MAIN_CONFIRMATORY_EXCLUDED_CELLS:
        assert (scenario, float(tau)) not in whitelist
    auth = json.loads(
        (tmp_path / "main_confirmatory_authorization.json").read_text(encoding="utf-8")
    )
    assert auth["full_main_blocked"] is True
    assert auth["band_widened"] is False
    assert auth["periods_refit"] is False
    assert auth["planner"] == "D* Lite"
    assert auth["n_confirmatory_cells"] == 14
    assert auth["heldout_remains_in_scenario_list"] is True
    assert len(auth["excluded_from_et_per_safety_claim"]) == 10

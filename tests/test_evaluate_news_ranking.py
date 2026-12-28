import json
import sys

import pytest
from pydantic import ValidationError

from market_research import evaluate_news_ranking as evaluation


def test_fixed_development_baseline_and_identity_failure_are_preserved():
    report = evaluation.evaluate_ranking_cases()
    assert report["case_count"] == 9
    assert report["baseline_cases_passed"] == 2
    assert report["ranked_cases_passed"] == 8
    failures = [case["id"] for case in report["cases"] if not case["ranked"]["passed"]]
    assert failures == ["known_company_alias_limitation"]
    assert report["ranked_pairs_passed"] > report["baseline_pairs_passed"]
    filtered = next(case for case in report["cases"] if case["id"] == "upstream_filter_and_dedup")
    assert filtered["filtered_out"] == 1 and filtered["duplicates_removed"] == 1
    assert len(report["dataset_sha256"]) == 64
    assert all(len(value) == 64 for value in report["code_sha256"].values())


def test_evaluation_cli_saves_failed_cases_and_returns_nonzero(tmp_path, monkeypatch, capsys):
    output = tmp_path / "baseline.json"
    monkeypatch.setattr(sys, "argv", ["evaluate_news_ranking", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        evaluation.main()
    assert exc.value.code == 1
    assert "FAIL: known_company_alias_limitation" in capsys.readouterr().out
    report = json.loads(output.read_text())
    assert report["ranked_cases_passed"] == 8
    assert any(not case["ranked"]["passed"] for case in report["cases"])


@pytest.mark.parametrize("invalid", ["duplicate_id", "missing_reference", "contradiction", "naive_time", "self_pair"])
def test_invalid_evaluation_labels_are_rejected(tmp_path, invalid):
    dataset = json.loads(evaluation.DEFAULT_CASES.read_text())
    case = dataset["cases"][0]
    dataset["cases"] = [case]
    if invalid == "duplicate_id":
        case["candidates"][1]["id"] = case["candidates"][0]["id"]
    elif invalid == "missing_reference":
        case["must_select"] = ["does-not-exist"]
    elif invalid == "contradiction":
        case["must_select"] = case["must_exclude"] = [case["candidates"][0]["id"]]
    elif invalid == "naive_time":
        case["retrieved_at"] = "2026-12-23T12:00:00"
    else:
        key = case["candidates"][0]["id"]
        case["preferred_pairs"] = [[key, key]]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dataset))
    with pytest.raises((ValueError, ValidationError)):
        evaluation.evaluate_ranking_cases(path)

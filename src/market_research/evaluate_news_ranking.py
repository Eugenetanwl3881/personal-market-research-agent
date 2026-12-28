"""Compare ranked news selection against provider order on frozen candidates."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .news_dedup import deduplicate_news_results
from .news_filters import filter_news_results
from .news_ranking import QUERY_WEIGHT, RECENCY_WEIGHT, news_ranking_details, rank_news_results


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "evaluations" / "news_ranking_cases.json"
DEFAULT_OUTPUT = ROOT / "evaluations" / "results" / "latest_news_ranking.json"


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    title: str
    content: str = ""
    url: str
    published_date: str | None = None


class RankingCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    retrieved_at: str
    candidates: list[Candidate] = Field(min_length=1)
    preferred_pairs: list[tuple[str, str]] = Field(default_factory=list)
    must_select: list[str] = Field(default_factory=list)
    must_exclude: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)

    @field_validator("retrieved_at")
    @classmethod
    def require_fixed_aware_time(cls, value):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("Evaluation retrieval time must include a time zone.")
        return value


class RankingDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(gt=0)
    description: str
    cases: list[RankingCase] = Field(min_length=1)


def _check_order(articles: list[dict], case: RankingCase) -> dict:
    order = [article["id"] for article in articles]
    positions = {key: index for index, key in enumerate(order)}
    selected = order[:5]
    pairs = [{"preferred": left, "over": right,
              "passed": left in positions and right in positions and positions[left] < positions[right]}
             for left, right in case.preferred_pairs]
    selection_passed = set(case.must_select) <= set(selected) and not set(case.must_exclude) & set(selected)
    return {"order": order, "selected": selected, "pairs": pairs,
            "selection_passed": selection_passed, "passed": selection_passed and all(pair["passed"] for pair in pairs)}


def evaluate_ranking_cases(path: Path = DEFAULT_CASES) -> dict:
    raw = path.read_bytes()
    dataset = RankingDataset.model_validate_json(raw)
    if len({case.id for case in dataset.cases}) != len(dataset.cases):
        raise ValueError("Ranking case IDs must be unique.")
    reports = []
    for case in dataset.cases:
        candidates = [article.model_dump() for article in case.candidates]
        ids = {article["id"] for article in candidates}
        references = set(case.must_select + case.must_exclude) | {key for pair in case.preferred_pairs for key in pair}
        if len(ids) != len(candidates) or not references <= ids:
            raise ValueError(f"Case {case.id}: candidate IDs must be unique and all labels must reference candidates.")
        if set(case.must_select) & set(case.must_exclude) or len(case.must_select) > 5:
            raise ValueError(f"Case {case.id}: contradictory selection labels.")
        if any(left == right for left, right in case.preferred_pairs):
            raise ValueError(f"Case {case.id}: an article cannot rank above itself.")
        if not case.preferred_pairs and not case.must_select and not case.must_exclude:
            raise ValueError(f"Case {case.id}: at least one ordering or selection label is required.")
        filtered = filter_news_results(candidates)
        pool = deduplicate_news_results(filtered)
        ranked = rank_news_results(pool, case.query, case.retrieved_at)
        reports.append({
            **case.model_dump(), "filtered_out": len(candidates) - len(filtered),
            "duplicates_removed": len(filtered) - len(pool),
            "baseline": _check_order(pool, case), "ranked": _check_order(ranked, case),
            "scores": [{"id": article["id"], **news_ranking_details(article, case.query, case.retrieved_at)}
                       for article in ranked],
        })
    return {
        "dataset_version": dataset.version, "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ("news_ranking.py", "news_filters.py", "news_dedup.py", "news_freshness.py")},
        "weights": {"query": QUERY_WEIGHT, "recency": RECENCY_WEIGHT}, "selection_limit": 5,
        "case_count": len(reports),
        "baseline_cases_passed": sum(report["baseline"]["passed"] for report in reports),
        "ranked_cases_passed": sum(report["ranked"]["passed"] for report in reports),
        "pair_count": sum(len(report["ranked"]["pairs"]) for report in reports),
        "baseline_pairs_passed": sum(pair["passed"] for report in reports for pair in report["baseline"]["pairs"]),
        "ranked_pairs_passed": sum(pair["passed"] for report in reports for pair in report["ranked"]["pairs"]),
        "cases": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = evaluate_ranking_cases(args.cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Provider order: {report['baseline_cases_passed']}/{report['case_count']} cases passed")
    print(f"Ranked order: {report['ranked_cases_passed']}/{report['case_count']} cases passed")
    for case in report["cases"]:
        if not case["ranked"]["passed"]:
            print(f"FAIL: {case['id']} — {case['rationale']}")
    print(f"Saved: {args.output}")
    if report["ranked_cases_passed"] != report["case_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

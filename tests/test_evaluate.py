from types import SimpleNamespace
import json
import sys

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from market_research.evaluate import (
    DEFAULT_CASES_PATH,
    RetrievalCase,
    RetrievalDataset,
    evaluate_retrieval,
    normalize_evidence,
    score_case,
    threshold_value,
)
from market_research.rag import load_knowledge_documents


@pytest.fixture(scope="module")
def corpus_documents():
    """Extract real sources once for corpus-label checks in this module."""
    return load_knowledge_documents()


def make_case(**changes):
    return RetrievalCase.model_validate({
        "id": "segments", "question": "What are Apple's reportable segments?",
        "tickers": ["AAPL"], "answerable": True,
        "expected_evidence": [{"source": "apple.pdf", "pages": [50],
                               "required_terms": ["Greater China", "Japan"]}],
        "notes": "A small labelled case.", **changes,
    })


def passage(content, source="apple.pdf", page=50):
    return Document(page_content=content, metadata={"source": source, "page_number": page})


def test_correct_page_without_facts_is_not_an_evidence_hit():
    result = score_case(make_case(), [passage("The financial statements are audited.")])
    assert result["source_rank"] == 1
    assert result["evidence_rank"] is None
    assert result["passed"] is False


def test_evidence_requires_correct_source_and_page_and_normalizes_line_wraps():
    documents = [
        passage("Greater China and Japan", source="other.pdf"),
        passage("Greater China and Japan", page=80),
        passage("GREATER\nCHINA and Japan"),
    ]
    result = score_case(make_case(), documents)
    assert result["source_rank"] == 3
    assert result["evidence_rank"] == 3
    assert result["passed"] is True


def test_unknown_answer_has_separate_empty_result_expectation():
    case = make_case(answerable=False, expected_evidence=[])
    assert score_case(case, [])["passed"] is True
    assert score_case(case, [passage("Related financial information.")])["passed"] is False


def test_metrics_include_misses_and_do_not_count_errors_as_abstentions():
    cases = [make_case(), make_case(id="missing"),
             make_case(id="unknown", answerable=False, expected_evidence=[])]
    responses = iter([
        [passage("Unrelated", source="other.pdf"), passage("Greater China and Japan")],
        [],
        RuntimeError("Index unavailable"),
    ])
    ticker_scopes = []

    def scoped_copy(update):
        ticker_scopes.append(update["tickers"])

        def invoke(question):
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response

        return SimpleNamespace(invoke=invoke)

    retriever = SimpleNamespace(model_copy=scoped_copy, k=2, candidate_k=20,
                                score_threshold=0.45, mode="hybrid", vector_weight=1.0,
                                keyword_weight=2.0)
    report = evaluate_retrieval(RetrievalDataset(version=1, cases=cases), retriever)
    metrics = report["metrics"]
    assert metrics["source_hit_rate_at_k"] == 0.5
    assert metrics["evidence_hit_rate_at_k"] == 0.5
    assert metrics["mean_reciprocal_rank"] == 0.25
    assert metrics["empty_result_rate_on_unanswerable"] == 0
    assert metrics["errors"] == 1
    assert metrics["passed"] == 1
    assert ticker_scopes == [["AAPL"], ["AAPL"], ["AAPL"]]
    assert report["settings"]["mode"] == "hybrid"
    assert report["timing"]["mean_retrieval_seconds"] >= 0


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
@pytest.mark.parametrize("custom_output", [False, True])
def test_cli_passes_mode_and_saves_separate_results(tmp_path, monkeypatch, capsys, mode, custom_output):
    from market_research import evaluate
    from market_research.rag import ScoreThresholdRetriever

    cases = tmp_path / "cases.json"
    cases.write_text(RetrievalDataset(version=1, cases=[
        make_case(answerable=False, expected_evidence=[]),
    ]).model_dump_json())
    (tmp_path / "market_research_knowledge.manifest.json").write_text('{"index_signature": "same-corpus"}')
    captured = {}

    def build(**kwargs):
        captured.update(kwargs)
        return ScoreThresholdRetriever(vector_store=None, mode=kwargs["mode"],
                                       score_threshold=kwargs["score_threshold"],
                                       keyword_weight=kwargs["keyword_weight"],
                                       vector_weight=kwargs["vector_weight"])

    monkeypatch.setattr(evaluate, "build_knowledge_retriever", build)
    monkeypatch.setattr(ScoreThresholdRetriever, "_get_relevant_documents", lambda self, query: [])
    monkeypatch.setattr(evaluate, "DEFAULT_RESULTS_PATH", tmp_path / "latest.json")
    args = ["evaluate", "--mode", mode, "--cases", str(cases), "--index-dir", str(tmp_path)]
    output = tmp_path / ("custom.json" if custom_output else f"latest_{mode}.json")
    if custom_output:
        args.extend(["--output", str(output), "--threshold", "0.35",
                     "--keyword-weight", "2", "--vector-weight", "2"])
    monkeypatch.setattr(sys, "argv", args)
    assert evaluate.main() == 0
    report = json.loads(output.read_text())
    assert captured["mode"] == mode
    assert report["settings"]["mode"] == mode
    assert captured["score_threshold"] == (0.35 if custom_output else 0.45)
    assert report["settings"]["vector_score_threshold"] == captured["score_threshold"]
    assert report["settings"]["keyword_weight"] == captured["keyword_weight"] == (2 if custom_output else 1)
    assert report["settings"]["vector_weight"] == captured["vector_weight"] == (2 if custom_output else 1)
    assert report["index_signature"] == "same-corpus"
    assert report["timing"]["setup_seconds"] >= 0
    assert f"Mode: {mode}" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan", "inf", "not-a-number"])
def test_cli_rejects_invalid_threshold_before_loading(monkeypatch, value):
    from market_research import evaluate

    def forbidden(**kwargs):
        pytest.fail("Invalid cutoff initialized retrieval")

    monkeypatch.setattr(evaluate, "build_knowledge_retriever", forbidden)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--threshold", value])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("value", ["0", "0.30", "0.35", "0.40", "0.45", "1"])
def test_threshold_accepts_valid_values(value):
    assert threshold_value(value) == float(value)


@pytest.mark.parametrize("option", ["--keyword-weight", "--vector-weight"])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "invalid"])
def test_cli_rejects_invalid_fusion_weights_before_loading(monkeypatch, option, value):
    from market_research import evaluate

    def forbidden(**kwargs):
        pytest.fail("Invalid weights initialized retrieval")

    monkeypatch.setattr(evaluate, "build_knowledge_retriever", forbidden)
    monkeypatch.setattr(sys, "argv", ["evaluate", option, value])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2


def test_invalid_expectations_and_duplicate_case_ids_are_rejected():
    with pytest.raises(ValidationError, match="expected evidence"):
        make_case(answerable=False)
    with pytest.raises(ValidationError, match="unique"):
        RetrievalDataset(version=1, cases=[make_case(), make_case()])


def test_dataset_answerable_labels_are_supported_by_the_real_sources(corpus_documents):
    """Validate labels without embeddings, network, or the answer model."""
    dataset = RetrievalDataset.model_validate_json(DEFAULT_CASES_PATH.read_bytes())
    documents = corpus_documents
    for case in dataset.cases:
        for expected in case.expected_evidence:
            for page in expected.pages or [None]:
                matches = [doc for doc in documents
                           if doc.metadata["source"] == expected.source
                           and doc.metadata.get("page_number") == page]
                assert any(
                    all(normalize_evidence(term) in normalize_evidence(doc.page_content)
                        for term in expected.required_terms)
                    for doc in matches
                ), (case.id, expected.source, page)


def test_real_report_metadata_keeps_apple_and_microsoft_distinct(corpus_documents):
    documents = corpus_documents
    for company, ticker in [("apple", "AAPL"), ("microsoft", "MSFT")]:
        source = f"raw/{company}/annual_report_2025.pdf"
        pages = [document for document in documents if document.metadata["source"] == source]
        assert pages
        assert all(document.metadata["ticker"] == ticker for document in pages)
        assert all(document.metadata["ticker_scope"] == ticker for document in pages)
        assert all(document.metadata["fiscal_year"] == 2025 for document in pages)


@pytest.mark.parametrize("case_id,ticker,year", [
    ("missing-apple-report-year", "AAPL", 2023),
    ("missing-microsoft-report-year", "MSFT", 2024),
    ("missing-apple-workforce-report-year", "AAPL", 2024),
    ("missing-microsoft-cloud-report-year", "MSFT", 2023),
    ("missing-nvidia-report-company", "NVDA", 2025),
])
def test_missing_report_labels_remain_valid_for_local_corpus(case_id, ticker, year, corpus_documents):
    """Adding a requested report requires revisiting its unanswerable label."""
    dataset = RetrievalDataset.model_validate_json(DEFAULT_CASES_PATH.read_bytes())
    case = next(case for case in dataset.cases if case.id == case_id)
    assert not case.answerable
    assert case.tickers == [ticker]
    assert not any(
        doc.metadata.get("ticker") == ticker
        and doc.metadata.get("document_type") == "annual_report"
        and doc.metadata.get("fiscal_year") == year
        for doc in corpus_documents
    ), f"The requested {ticker} {year} report is now present; update {case_id}."


def test_azure_false_premise_label_is_company_specific(corpus_documents):
    """Microsoft evidence exists, but must not answer an Apple-only source request."""
    documents = corpus_documents
    apple = [doc for doc in documents if doc.metadata.get("ticker") == "AAPL"
             and doc.metadata.get("document_type") == "annual_report"]
    microsoft = [doc for doc in documents if doc.metadata.get("ticker") == "MSFT"
                 and doc.metadata.get("document_type") == "annual_report"]
    assert apple and microsoft
    assert not any("azure" in normalize_evidence(doc.page_content) for doc in apple)
    assert any("azure" in normalize_evidence(doc.page_content) for doc in microsoft)

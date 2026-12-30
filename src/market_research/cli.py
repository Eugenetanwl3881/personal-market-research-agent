import argparse
import json

from .graph import build_graph
from .logging_config import configure_logging, get_logger
from .telemetry import TelemetryRun


logger = get_logger("cli")


def _stream_graph(graph, question: str, telemetry: TelemetryRun) -> tuple[dict, bool, list[dict]]:
    """Stream one graph run and return its final state and CLI-only events."""
    final_state = {}
    streamed_answer = False
    model_completions = []
    stream_kwargs = {"stream_mode": ["updates", "custom"]}
    telemetry_config = telemetry.graph_config()
    if telemetry_config:
        stream_kwargs["config"] = telemetry_config

    print("Steps:")
    for mode, data in graph.stream({"question": question}, **stream_kwargs):
        if mode == "custom":
            if data.get("type") == "model_completion":
                model_completions.append(data)
            elif data.get("type") == "tool_call":
                print(f"- Tool requested: {data['name']} {json.dumps(data['args'])}", flush=True)
            elif data.get("type") == "tool_result":
                detail = (f", {data['news_status']}, {data['article_count']} articles"
                          if "news_status" in data else "")
                print(f"- Tool result: {data['name']} ({data['status']}{detail})", flush=True)
            elif data.get("type") == "news_search":
                if data["phase"] == "window" and data["window"] == "day" and data.get("query"):
                    print(f"- News query: {json.dumps(data['query'], ensure_ascii=False)}", flush=True)
                if data["phase"] == "identity":
                    if data["status"] == "success":
                        print(f"- Company identity: {data['ticker']} → {json.dumps(data['company_name'], ensure_ascii=False)}", flush=True)
                    else:
                        print(f"- Company identity: {data['ticker']} unavailable ({data['error_type']}); preserving original query terms", flush=True)
                elif data["status"] == "error":
                    print(f"- News search [{data['window']}]: failed ({data['error_type']})", flush=True)
                elif data["phase"] == "ranking":
                    print(f"- News ranking: {data['candidate_count']} candidates; "
                          f"{data['query_weight']:.0%} query coverage, {data['recency_weight']:.0%} recency", flush=True)
                    for article in data["articles"]:
                        label = "selected" if article["selected"] else "over limit"
                        print(f"  - Rank {article['rank']} ({label}): score {article['score']:.3f}, "
                              f"query {article['query_coverage']:.3f}, recency {article['recency']:.3f} "
                              f"— {json.dumps(article['title'], ensure_ascii=False)}", flush=True)
                elif data["phase"] == "summary":
                    print(f"- News search total: {data['returned']} returned, "
                          f"{data['filtered_out']} filtered out, {data['duplicates_removed']} duplicates removed, "
                          f"{data['limit_removed']} over limit, {data['kept']} kept "
                          f"(week fallback: {'yes' if data['fallback_used'] else 'no'})", flush=True)
                else:
                    print(f"- News search [{data['window']}]: {data['returned']} returned, "
                          f"{data['filtered_out']} filtered out, {data['duplicates_removed']} duplicates removed, "
                          f"{data['unique']} unique in window; "
                          f"{data['cross_window_duplicates_removed']} overlaps with earlier results, "
                          f"{data['limit_removed']} over limit, {data['kept']} kept overall", flush=True)
                    for reason, count in data["filter_reasons"].items():
                        print(f"  - Filtered {count}: {reason}", flush=True)
            elif data.get("type") == "answer_section":
                telemetry.record_first_answer_text(data["text"])
                print(data["text"], end="", flush=True)
                streamed_answer = True
            elif data.get("type") == "answer_token":
                telemetry.record_first_answer_text(data["text"])
                print(data["text"], end="", flush=True)
                streamed_answer = True
            continue

        final_state.update(next(iter(data.values())))
        step_updates = final_state.get("steps", [])
        if step_updates:
            print(f"- {step_updates[-1]}")

    return final_state, streamed_answer, model_completions


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Research stock prices, share costs, and recent market news."
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="The market-research question to answer.",
    )
    args = parser.parse_args()

    question = " ".join(args.question).strip()
    if not question:
        question = input("Market research question: ").strip()

    if not question:
        parser.error("A market-research question is required.")

    logger.info("research request started question_length=%d", len(question))
    telemetry = TelemetryRun(question)
    with telemetry:
        if telemetry.warning:
            print(f"Telemetry warning: {telemetry.warning}", flush=True)
        graph = build_graph()
        final_state, streamed_answer, model_completions = _stream_graph(
            graph,
            question,
            telemetry,
        )
        telemetry.record_result(final_state)
        if not streamed_answer:
            print("\nFinal answer:")
            final_answer = final_state.get("final_answer", "No final answer was produced.")
            telemetry.record_first_answer_text(final_answer)
            print(final_answer)
        else:
            print()

    if model_completions:
        print("\nModel completions:")
        for completion in model_completions:
            reason = completion["finish_reason"]
            note = " (output limit reached; answer may be incomplete)" if reason == "length" else ""
            print(f"- {completion['section']}: {reason}{note}")

    errors = final_state.get("errors", [])
    if errors:
        logger.warning("research request completed with errors error_count=%d", len(errors))
        print("\nErrors:")
        for error in errors:
            print(f"- {error}")
    else:
        logger.info("research request completed steps=%d", len(final_state.get("steps", [])))


if __name__ == "__main__":
    main()

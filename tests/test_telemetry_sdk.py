"""Real Langfuse/LangChain spans, with all exports and model HTTP kept local."""

import json
from datetime import datetime
from uuid import uuid4

import httpx
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from market_research import answer, telemetry


def test_streamed_generations_have_separate_ttft_under_one_request(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    key = "pk-local-" + uuid4().hex
    client = Langfuse(public_key=key, secret_key="sk-local-test",
                      tracer_provider=provider, span_exporter=exporter)
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", key)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-local-test")
    monkeypatch.setenv("LANGFUSE_MASK_CONTENT", "true")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setattr(telemetry, "_load_langfuse",
                        lambda: (
                            lambda: client,
                            telemetry._build_masked_callback_handler(CallbackHandler),
                        ))

    def respond(request):
        request_payload = json.loads(request.content)
        prompt_text = json.dumps(request_payload.get("messages", []))
        usage = (
            {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
            if "Summary prompt" in prompt_text
            else {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}
        )
        chunks = [
            {"role": "assistant", "content": ""},
            {"content": "First"}, {"content": " second", "finish_reason": "stop"},
            {"usage": usage},
        ]
        events = []
        for index, delta in enumerate(chunks):
            if "usage" in delta:
                payload = {
                    "id": "local-test", "object": "chat.completion.chunk", "created": 0,
                    "model": "local-test", "choices": [], "usage": delta["usage"],
                }
            else:
                payload = {
                    "id": "local-test", "object": "chat.completion.chunk", "created": 0,
                    "model": "local-test", "choices": [{"index": 0, "delta": delta,
                        "finish_reason": delta.get("finish_reason")}],
                }
            events.append("data: " + json.dumps(payload) + "\n\n")
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text="".join(events) + "data: [DONE]\n\n")

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        model = ChatOpenAI(model="local-test", api_key="local-only", http_client=http,
                           stream_usage=True)
        monkeypatch.setattr(answer, "create_model", lambda: model)

        def write(state):
            summary = answer._stream_model_text("Summary prompt", None, section="summary")
            news = answer._stream_model_text("News prompt", None, section="news")
            return {"final_answer": summary + news}

        graph = StateGraph(dict)
        graph.add_node("write_answer", write)
        graph.add_edge(START, "write_answer")
        graph.add_edge("write_answer", END)
        with telemetry.TelemetryRun("Local verification") as run:
            assert run.enabled, run.warning
            list(graph.compile().stream({}, config=run.graph_config()))

    spans = exporter.get_finished_spans()
    generations = [s for s in spans if s.attributes.get("langfuse.observation.type") == "generation"]
    assert len(generations) == 2
    assert len({s.context.trace_id for s in spans}) == 1
    answer_node = next(s for s in spans if s.name == "write_answer")
    assert all(s.parent.span_id == answer_node.context.span_id for s in generations)
    root = next(s for s in spans if s.parent is None)
    assert not any("ttft_ms_" in key for key in root.attributes)
    timestamp_key = "langfuse.observation.completion_start_time"
    for generation in generations:
        assert timestamp_key in generation.attributes, dict(generation.attributes)
        timestamp = datetime.fromisoformat(json.loads(generation.attributes[timestamp_key])).timestamp()
        assert generation.start_time / 1e9 <= timestamp <= generation.end_time / 1e9
    usages = [json.loads(generation.attributes["langfuse.observation.usage_details"])
              for generation in generations]
    assert {usage["total"] for usage in usages} == {12, 24}
    # Only generations should carry Langfuse's native first-token timestamp.
    assert all(timestamp_key not in s.attributes for s in spans if s not in generations)
    exported = " ".join(str(value) for span in spans for value in span.attributes.values())
    assert "Summary prompt" not in exported
    assert "News prompt" not in exported
    assert "First second" not in exported
    client.shutdown()

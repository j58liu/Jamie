import asyncio
import json
import time
from pathlib import Path
from subprocess import run

import httpx
import pytest

from assistant.inference_benchmark import (
    Profile,
    RequestTrace,
    Trial,
    completion,
    run_trial,
    summarize,
)


def test_completion_records_text_chunks_and_actual_token_counts():
    async def check():
        def respond(request):
            payload = json.loads(request.content)
            assert request.url.path == "/completion"
            assert payload["n_predict"] == 2
            assert payload["cache_prompt"] is False
            return httpx.Response(
                200,
                text=(
                    'data: {"content":"","stop":false}\n\n'
                    'data: {"content":"Rain","stop":false}\n\n'
                    'data: {"content":" falls","stop":false}\n\n'
                    'data: {"stop":true,"tokens_predicted":2,"tokens_evaluated":12}\n\n'
                ),
            )

        async with httpx.AsyncClient(
            base_url="http://localhost", transport=httpx.MockTransport(respond)
        ) as client:
            first = asyncio.Event()
            trace = await completion(client, time.perf_counter(), "rain", 2, first)
        assert first.is_set()
        assert trace.input_tokens == 12
        assert trace.output_tokens == 2
        assert len(trace.chunks_ms) == 2
        assert trace.started_ms <= trace.chunks_ms[0] <= trace.chunks_ms[1] <= trace.finished_ms

    asyncio.run(check())


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('data: {"content":"First","stop":false}\n\n', "incomplete stream"),
        (
            'data: {"content":"First","stop":false}\n\n'
            'data: {"stop":true,"tokens_predicted":1,"tokens_evaluated":3}\n\n',
            "requested number of tokens",
        ),
    ],
)
def test_completion_rejects_partial_results(body, message):
    async def check():
        async with httpx.AsyncClient(
            base_url="http://localhost",
            transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body)),
        ) as client:
            await completion(client, time.perf_counter(), "rain", 2)

    with pytest.raises(RuntimeError, match=message):
        asyncio.run(check())


def test_overlap_sends_background_after_first_text_and_before_foreground_finishes():
    async def check():
        background_started = asyncio.Event()
        first_sent = False

        class Foreground(httpx.AsyncByteStream):
            async def __aiter__(self):
                nonlocal first_sent
                first_sent = True
                yield b'data: {"content":"Rain","stop":false}\n\n'
                await asyncio.wait_for(background_started.wait(), 1)
                yield b'data: {"content":" falls","stop":false}\n\n'
                yield b'data: {"stop":true,"tokens_predicted":2,"tokens_evaluated":12}\n\n'

        def respond(request):
            if json.loads(request.content)["prompt"] != "long document":
                return httpx.Response(200, stream=Foreground())
            assert first_sent
            background_started.set()
            return httpx.Response(
                200,
                text=(
                    'data: {"content":"Summary","stop":false}\n\n'
                    'data: {"stop":true,"tokens_predicted":16,"tokens_evaluated":200}\n\n'
                ),
            )

        async with httpx.AsyncClient(
            base_url="http://localhost", transport=httpx.MockTransport(respond)
        ) as client:
            trial = await run_trial(client, "long document", "overlap", 2)
        assert trial.background is not None
        assert trial.foreground.chunks_ms[0] <= trial.background.started_ms
        assert trial.background.started_ms < trial.foreground.chunks_ms[-1]

    asyncio.run(check())


def test_summary_uses_chunk_gaps_and_separate_background_duration():
    front = RequestTrace(1, 40, [10, 11, 30], 5, 3)
    back = RequestTrace(12, 50, [48, 49], 50, 2)
    summary = summarize([Trial("overlap", front, back)])
    assert summary["foreground_first_text_p95_ms"] == 9
    assert summary["foreground_chunk_gap_p99_ms"] == 19
    assert summary["foreground_completion_median_ms"] == 39
    assert summary["background_completion_median_ms"] == 38


def test_stock_profile_omits_patched_flag():
    assert "--concurrent-prefill-cap" not in Profile("stock", 2048, 512).arguments()
    assert Profile("patched", 2048, 512, 128).arguments()[-2:] == [
        "--concurrent-prefill-cap",
        "128",
    ]


def test_local_launcher_can_use_opt_in_server(tmp_path, monkeypatch):
    server = tmp_path / "llama-server patched"
    server.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n")
    server.chmod(0o755)
    model = tmp_path / "model.gguf"
    model.touch()
    monkeypatch.setenv("JAMIE_LLAMA_SERVER", str(server))
    monkeypatch.setenv("JAMIE_CONCURRENT_PREFILL_CAP", "128")
    script = Path(__file__).resolve().parents[1] / "scripts/start-local-model.sh"
    result = run([script, model], check=True, capture_output=True, text=True)
    arguments = result.stdout.splitlines()
    option = arguments.index("--concurrent-prefill-cap")
    assert arguments[option + 1] == "128"

    monkeypatch.delenv("JAMIE_CONCURRENT_PREFILL_CAP")
    result = run([script, model], check=True, capture_output=True, text=True)
    assert "--concurrent-prefill-cap" not in result.stdout

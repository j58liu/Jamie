"""Measure local streaming responsiveness while a second request reads a long prompt."""

import argparse
import asyncio
import hashlib
import json
import math
import platform
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from assistant.inference_report import render_comparison
from assistant.llm.local_server import local_server

SHORT_PROMPT = "Explain how rainfall moves through a watershed, step by step.\nAnswer:"
DOCUMENT_LINE = "The report records river flow, rainfall, and soil moisture at each station.\n"
DOCUMENT_PREFIX = "Summarize the following watershed monitoring report.\n\n"
DOCUMENT_SUFFIX = "\nSummary:"
SEED = 42


@dataclass(frozen=True)
class Profile:
    name: str
    batch: int
    microbatch: int
    prefill_cap: int | None = None

    def arguments(self) -> list[str]:
        args = ["--batch-size", str(self.batch), "--ubatch-size", str(self.microbatch)]
        if self.prefill_cap is not None:
            args.extend(["--concurrent-prefill-cap", str(self.prefill_cap)])
        return args


@dataclass
class RequestTrace:
    started_ms: float
    finished_ms: float
    chunks_ms: list[float]
    input_tokens: int
    output_tokens: int

    @property
    def gaps_ms(self) -> list[float]:
        return [
            later - earlier
            for earlier, later in zip(self.chunks_ms, self.chunks_ms[1:], strict=False)
        ]


@dataclass
class Trial:
    workload: str
    foreground: RequestTrace
    background: RequestTrace | None = None


async def completion(
    client: httpx.AsyncClient,
    origin: float,
    prompt: str,
    output_tokens: int,
    first_chunk: asyncio.Event | None = None,
) -> RequestTrace:
    # The native endpoint exposes evaluated-token counts and accepts a fixed decode length.
    payload = {
        "prompt": prompt,
        "stream": True,
        "cache_prompt": False,
        "n_predict": output_tokens,
        "ignore_eos": True,
        "temperature": 0,
        "seed": SEED,
    }
    started = time.perf_counter()
    final = None
    chunks = []
    async with client.stream("POST", "/completion", json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            received = time.perf_counter()
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError(f"llama-server returned an error: {event['error']}")
            if event.get("content"):
                chunks.append((received - origin) * 1000)
                if first_chunk is not None:
                    first_chunk.set()
            if event.get("stop") is True:
                final = event
                break
    if not chunks or final is None:
        raise RuntimeError("llama-server returned an incomplete stream")
    if final.get("tokens_predicted") != output_tokens:
        raise RuntimeError("llama-server did not generate the requested number of tokens")
    return RequestTrace(
        (started - origin) * 1000,
        (time.perf_counter() - origin) * 1000,
        chunks,
        final["tokens_evaluated"],
        final["tokens_predicted"],
    )


async def run_trial(
    client: httpx.AsyncClient, document: str, workload: str, output_tokens: int
) -> Trial:
    origin = time.perf_counter()
    if workload == "foreground-only":
        return Trial(workload, await completion(client, origin, SHORT_PROMPT, output_tokens))

    first_chunk = asyncio.Event()
    async with asyncio.TaskGroup() as group:
        foreground = group.create_task(
            completion(client, origin, SHORT_PROMPT, output_tokens, first_chunk)
        )
        await first_chunk.wait()
        background = group.create_task(completion(client, origin, document, 16))
    front, back = foreground.result(), background.result()
    if not front.chunks_ms[0] <= back.started_ms < front.chunks_ms[-1]:
        raise RuntimeError("Background request did not overlap the foreground stream")
    return Trial(workload, front, back)


def percentile(values: list[float], quantile: float) -> float:
    return sorted(values)[math.ceil(quantile * len(values)) - 1]


def summarize(trials: list[Trial]) -> dict:
    foreground = [trial.foreground for trial in trials]
    gaps = [gap for trace in foreground for gap in trace.gaps_ms]
    background = [trial.background for trial in trials if trial.background is not None]
    return {
        "runs": len(trials),
        "foreground_first_text_p95_ms": percentile(
            [trace.chunks_ms[0] - trace.started_ms for trace in foreground], 0.95
        ),
        "foreground_chunk_gap_p95_ms": percentile(gaps, 0.95) if gaps else None,
        "foreground_chunk_gap_p99_ms": percentile(gaps, 0.99) if gaps else None,
        "foreground_chunk_gap_max_ms": max(gaps, default=None),
        "foreground_completion_median_ms": statistics.median(
            trace.finished_ms - trace.started_ms for trace in foreground
        ),
        "background_completion_median_ms": statistics.median(
            trace.finished_ms - trace.started_ms for trace in background
        )
        if background
        else None,
    }


async def measure(url: str, document: str, runs: int, output_tokens: int) -> dict:
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=60) as client:
        # Warm the model and HTTP connection once. Prompt and slot caching are disabled.
        await completion(client, time.perf_counter(), SHORT_PROMPT, 8)
        trials = {"foreground-only": [], "overlap": []}
        for index in range(runs):
            for workload, observations in trials.items():
                observations.append(await run_trial(client, document, workload, output_tokens))
            print(f"  completed pair {index + 1}/{runs}", flush=True)
    return {
        workload: {"summary": summarize(observations), "trials": [asdict(t) for t in observations]}
        for workload, observations in trials.items()
    }


def server_provenance(url: str) -> dict:
    with httpx.Client(base_url=url, trust_env=False, timeout=10) as client:
        response = client.get("/props")
        response.raise_for_status()
    props = response.json()
    model_path = Path(props["model_path"])
    with model_path.open("rb") as model:
        digest = hashlib.file_digest(model, "sha256").hexdigest()
    return {
        "model": model_path.name,
        "model_sha256": digest,
        "server_build": props.get("build_info"),
    }


def hardware() -> dict:
    metadata = {"platform": platform.platform()}
    if platform.system() == "Darwin":
        for label, key in (("chip", "machdep.cpu.brand_string"), ("memory_bytes", "hw.memsize")):
            result = subprocess.run(
                ["sysctl", "-n", key], capture_output=True, text=True, timeout=5, check=True
            )
            metadata[label] = result.stdout.strip()
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--model-repo", default="unsloth/Qwen3.5-2B-GGUF:Q4_K_M")
    parser.add_argument("--model", type=Path, help="Use a local GGUF instead of a cached repo.")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--document-lines", type=int, default=200)
    parser.add_argument("--context-size", type=int, default=8192)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--tuned-batch", type=int, default=128)
    parser.add_argument("--prefill-cap", type=int, help="Add a profile for the patched server.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or args.runs < 1 or args.output_tokens < 2:
        parser.error("Use a port from 1024 to 65535, at least one run, and at least two tokens.")
    if args.document_lines < 1 or args.context_size < 2048:
        parser.error("Use at least one document line and a context of at least 2048 tokens.")
    if not 1 <= args.tuned_batch <= 2048:
        parser.error("Use a tuned batch size between 1 and 2048.")
    if args.prefill_cap is not None and not 1 <= args.prefill_cap <= 2048:
        parser.error("Use a prefill cap between 1 and 2048.")
    if args.model is not None and not args.model.is_file():
        parser.error("--model must point to an existing GGUF file.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    version = subprocess.run([args.server, "--version"], capture_output=True, text=True, check=True)
    model = ["--model", str(args.model)] if args.model else ["-hf", args.model_repo]
    launch = [
        args.server,
        *model,
        "--offline",
        "--no-mmproj",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--ctx-size",
        str(args.context_size),
        "--parallel",
        "2",
        "--kv-unified",
        "--cache-ram",
        "0",
        "--no-cache-idle-slots",
        "--no-cache-prompt",
        "--gpu-layers",
        "all",
        "--flash-attn",
        "on",
        "--perf",
        "--no-ui",
        "--no-context-shift",
    ]
    profiles = [
        Profile("stock", 2048, 512),
        Profile("tuned", args.tuned_batch, min(args.tuned_batch, 512)),
    ]
    if args.prefill_cap is not None:
        profiles.append(Profile("prefill-cap", 2048, 512, args.prefill_cap))
    document = DOCUMENT_PREFIX + DOCUMENT_LINE * args.document_lines + DOCUMENT_SUFFIX
    url = f"http://127.0.0.1:{args.port}"
    report = {
        "server_version": (version.stdout + version.stderr).strip(),
        "hardware": hardware(),
        "document_lines": args.document_lines,
        "output_tokens": args.output_tokens,
        "profiles": [],
    }
    for profile in profiles:
        print(f"Starting {profile.name}", flush=True)
        command = launch + profile.arguments()
        with local_server(command, args.port, args.output_dir / f"{profile.name}.log"):
            provenance = server_provenance(url)
            results = asyncio.run(measure(url, document, args.runs, args.output_tokens))
        report["profiles"].append(
            {
                "profile": asdict(profile),
                "command": command,
                "results": results,
                **provenance,
            }
        )
        destination = args.output_dir / "report.json"
        destination.write_text(json.dumps(report, indent=2) + "\n")
        for workload, result in results.items():
            print(f"  {workload} {json.dumps(result['summary'])}", flush=True)
    chart = args.output_dir / "comparison.html"
    chart.write_text(render_comparison(report))


if __name__ == "__main__":
    main()

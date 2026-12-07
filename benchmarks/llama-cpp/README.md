# Concurrent local inference on Apple Silicon

Jamie uses two inference slots for work that can overlap. This benchmark measures a short
streaming reply on its own and alongside a second request with a long synthetic document.
It submits the second request after the first text chunk arrives. Both requests use the
same local model and fixed output lengths across profiles.

The 48-second demo replays two measured trials and explains the scheduling change.
[Watch the demo](results/apple-m2/jamie-inference-demo.mp4)

## Run the comparison

From Jamie’s repository, activate the development environment and make sure the model
`unsloth/Qwen3.5-2B-GGUF:Q4_K_M` is already cached. The benchmark also accepts
`--model /path/to/model.gguf`. It launches one server at a time on loopback, with its
own port and logs. The output directory must be new.

Run the stock and tuned profiles with your installed server.

```sh
python -m assistant.inference_benchmark --output-dir .cache/inference-stock
```

To include the experimental scheduler, first build the pinned server. This requires
Git, CMake, and Apple’s command line developer tools. The build stays in the repository’s
ignored cache directory.

```sh
jamie_root="$PWD"
llama_source="$jamie_root/.cache/llama-cpp-b10964"
git clone --depth 1 --branch b10964 https://github.com/ggml-org/llama.cpp.git "$llama_source"
git -C "$llama_source" rev-parse HEAD
git -C "$llama_source" apply "$jamie_root/benchmarks/llama-cpp/concurrent-prefill-cap.patch"
sdk="$(xcrun --show-sdk-path)"
cmake -S "$llama_source" -B "$llama_source/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-isystem $sdk/usr/include/c++/v1" \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF \
  -DGGML_METAL_EMBED_LIBRARY=ON
cmake --build "$llama_source/build" --target llama-server --parallel 6
```

The pinned upstream revision is `b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`.
Once built, one command runs all three profiles. Close GPU-intensive jobs before comparing
profiles. Use a different `--port` if another program is using 8081.

```sh
python -m assistant.inference_benchmark \
  --server .cache/llama-cpp-b10964/build/bin/llama-server \
  --runs 6 --document-lines 200 --output-tokens 96 --prefill-cap 128 \
  --output-dir .cache/inference-comparison
```

Open `comparison.html` in the output directory to see the chart. `report.json` includes
the raw client timestamps, model SHA-256, server revision and flags, and hardware.
The first-text measurement is a baseline because the overlap workload begins after that
first chunk. The pause measurements count gaps between chunks received by the client.
A chunk can contain more than one token. The chart includes the 99th percentile and
longest pause to capture rare stalls. The background completion time shows the cost of
prioritizing the live reply.

## Results on an Apple M2

Six paired trials per profile ran on an M2 with 16 GiB of memory and the same
Qwen3.5-2B Q4_K_M model. The short request generated 96 tokens. The background request
processed 3,212 prompt tokens and generated 16 tokens. All profiles used the same
patched binary, with the cap enabled only for the patch profile.

| Profile | p95 streaming pause | p99 streaming pause | Longest pause | Median background completion |
| --- | ---: | ---: | ---: | ---: |
| Stock (2,048-token batch) | 129 ms | 6,747 ms | 7,837 ms | 13.37 s |
| Tuned (128-token batch) | 580 ms | 657 ms | 963 ms | 14.30 s |
| Patch (128-token prefill cap) | 591 ms | 661 ms | 838 ms | 13.37 s |

Stock scheduling had occasional multi-second pauses. The smaller stock batch and the
patch both cut the p99 pause by about 90%. The p95 pause rose in both profiles as
the work was spread across more scheduling steps. The patch finished the background request
about 0.93 seconds sooner than the tuned profile and about as fast as stock.
The profiles ran in a fixed order on one Mac during normal desktop activity.
Small differences between the tuned and patched profiles need more runs to interpret.

[Chart](results/apple-m2/comparison.html) · [Raw measurements](results/apple-m2/report.json)

## Try the scheduler in Jamie

The server patch adds an opt-in `--concurrent-prefill-cap`. While a text generation
is active, it limits how many tokens the server adds from each splittable text-completion
prompt per scheduling step. The cap is positive, so a prompt can make progress as batch
space allows. The server uses its usual batch limit when there is no generation in progress.
The cap is disabled by default and is scoped to text-only operation without speculative
decoding.

Use both variables when starting Jamie’s model server to try the patch in the app.

```sh
JAMIE_LLAMA_SERVER="$PWD/.cache/llama-cpp-b10964/build/bin/llama-server" \
JAMIE_CONCURRENT_PREFILL_CAP=128 \
  ./scripts/start-local-model.sh
```

The benchmark calls the inference server directly. Jamie’s model routing, tools, and UI
can add latency beyond these measurements.

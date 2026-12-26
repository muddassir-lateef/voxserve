# voxserve

A real-time German voice agent whose speech recognition, language and speech synthesis models are self-hosted behind a single Ray Serve application, with every stage of a turn traced and load-tested.

> This is a benchmark and demo repository; it is not production software and nobody is running it as a service.

**Demo video:** TODO (2 to 3 minutes, live German call with the latency HUD)

```mermaid
flowchart LR
    mic([Audio in]) --> vad["VAD<br/>Silero, CPU"]
    subgraph serve [Ray Serve application]
        vad --> asr["ASR<br/>vllm | transformers | onnx"]
        asr --> llm["LLM<br/>vllm | openai_compatible"]
        llm --> tts["TTS<br/>transformers | onnx"]
    end
    tts --> out([Audio out])
    vad -. barge-in cancels .-> llm
    vad -. barge-in cancels .-> tts
    serve -. OpenTelemetry .-> traces[(Jaeger + CSV)]
```

The backend for each model is chosen in a config file. Each backend reports what it can really do, and unsupported requests fail with an error instead of silently falling back.

## Latency budget

<!-- results:latency -->
TODO: written by `bench/run_all.sh`.
<!-- /results -->

## Concurrency

<!-- results:concurrency -->
TODO: written by `bench/run_all.sh`.
<!-- /results -->

## Backend comparison

<!-- results:backends -->
TODO: written by `bench/run_all.sh`.
<!-- /results -->

### Vendor claims, tested

<!-- results:claims -->
TODO: written by `bench/run_all.sh`.
<!-- /results -->

## Quickstart

### CPU

```bash
cp .env.example .env    # add a hosted OpenAI-compatible endpoint
docker compose up --build
```

The first start downloads the models. Then call the agent with recorded audio, one file per utterance (16 kHz mono WAV):

```bash
docker compose exec app python -m bench.make_audio --config configs/cpu.yaml --out runs/caller
docker compose exec app python -m voxserve.client runs/caller/1_where.wav runs/caller/2_number.wav
```

Or open <http://localhost:8000> to call with a microphone and watch the latency of each turn live. Traces appear in Jaeger at <http://localhost:16686> and as CSV files in `runs/traces`.

On a CPU the LLM comes from a hosted endpoint, because a laptop cannot serve one at conversational speed. The backend registry makes that a config choice, not a separate code path.

### GPU

The same code with a different config file. The image is on Docker Hub, needs a 24 GB card with a CUDA 13 driver, and is started from a shell inside it:

```bash
python -m voxserve.app --config configs/gpu.yaml       # the demo, with live transcripts
python -m voxserve.app --config configs/gpu-load.yaml  # without them, for load tests
```

The first start on a new machine takes about five minutes, because vLLM and PyTorch compile kernels.

## Model choices

All selected models are open-weight under Apache 2.0.

| Leg | Model | Why |
|---|---|---|
| ASR | `Qwen/Qwen3-ASR-1.7B` | Native streaming (vLLM only), German support |
| LLM | `Qwen/Qwen3.5-4B` | Leaves room for the other two models on a 24 GB card |
| TTS | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | German support; the vendor reports a lower German word error rate for it than for the 0.6B |
| VAD | Silero VAD (ONNX) | Small and runs on a CPU |

Considered and rejected:

| Model | Reason |
|---|---|
| Whisper large-v3 / turbo | Batch-only without substantial modification; streaming has to be approximated by chunking |
| Kokoro-82M | Sources disagree on its German support, and it publishes no streaming latency figure |
| Qwen4-35B-A3B | Mixture of experts: every expert must be resident in VRAM, so it does not fit 24 GB |
| Qwen3.8-Flash-Next | Too large, and licensed `qwen-community-1.0` instead of Apache 2.0 |
| Qwen3-Omni-30B-A3B | Speech to speech, but its model card lists a minimum of about 79 GB in BF16. This is where the architecture would go next |

## Hardware and methodology

`HARDWARE="..." bench/run_all.sh` regenerates every number and both charts from scratch, inside the GPU image. The raw results, with the exact config and model revisions of each run, are in [`bench/results`](bench/results).

- **Test audio** is spoken by the TTS model itself: [50 German sentences](bench/corpus_de.txt) for speech recognition, and two caller turns for the calls. Every request gets its own inaudible noise, because vLLM caches audio it has seen and would otherwise answer replays from the cache.
- **Calls** are streamed at speaking speed over a WebSocket, from the same machine. A caller asks where a parcel is, waits for the reply, then gives the number. At each level, callers start within 5 seconds of each other, and the level repeats until it has at least 100 turns.
- **Unanswered turns count as the slowest**, so a percentile can read "no answer". Each reply has a limit of 60 seconds.
- **An audible gap** is more than 100 ms of silence inside a reply because speech arrived late.
- **Warm-up:** every backend warms up when it loads. Load tests then discard one full call. The speech recognition comparison discards five clips and one full batch. The speech synthesis test discards one sentence.
- **Percentiles** use the nearest rank, so each one is a value that was measured.
- **Word error rate** ignores case and punctuation, and treats "vier sieben eins eins" and "4711" as equal.

## Limitations

- One rented GPU and one replica per model. The results show three models sharing a card, not scaling across machines.
- The card serves one caller smoothly. From five callers on, replies contain audible gaps.
- The test audio is synthetic and clean. Some recognition errors come from the synthetic voice, so the error rates compare runtimes and say nothing about real telephone calls.
- Every caller says the same two sentences, and the reply times do not include a real network.
- The backend comparison uses the 0.6B speech recognition model, because the ONNX export exists only in that size. The application uses the 1.7B.
- Qwen3-ASR gives no word timestamps on vLLM. Only the `transformers` backend does, with a separate aligner model.
- The microphone page has only been tested with simulated audio, and no real voice was part of any measurement.

## Licence

[MIT](LICENSE)

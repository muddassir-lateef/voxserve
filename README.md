# voxserve

A real-time German voice agent whose speech recognition, language and speech synthesis models are self-hosted behind a single Ray Serve application, with every stage of a turn traced and load-tested.

> **Status: in development.** The CPU pipeline completes German calls end to end, but nothing has been benchmarked yet. Sections marked TODO are stubs. This is a benchmark and demo repository; it is not production software and nobody is running it as a service.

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

TODO: the same code with a different config file.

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

TODO: hardware, model revisions, exact configs, warmup procedure and sample counts for every number above. `bench/run_all.sh` will regenerate every figure.

## Limitations

TODO: complete once measured. Already known:

- Results will come from one rented GPU, so they show several replicas sharing a card, not scaling across machines.
- Qwen3-ASR streaming on vLLM supports neither batching nor timestamps.
- Test audio is synthetic, so error rates will not represent real telephone speech.

## Licence

[MIT](LICENSE)

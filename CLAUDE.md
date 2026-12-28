# voxserve

A real-time voice agent in German and English whose ASR, LLM and TTS models are self-hosted behind one Ray Serve application. Every millisecond of a turn is attributable to a stage, and concurrency behaviour is measured. It is a benchmark and demo repository, not a product.

**What it proves:** multi-backend serving, Ray Serve orchestration, instrumentation and measurement. The voice layer is only the delivery vehicle, so weight effort accordingly.

**Full spec:** `PROJECT_BRIEF.md` or `voxserve_PROJECT_BRIEF.md`, local and gitignored. Read it if present. Never commit it, quote its design rationale in a committed file, or remove it from `.gitignore`.

## Workflow

Work in phases and **stop at each boundary for review**.

1. **Local, CPU only, zero spend.** Everything under Architecture and Instrumentation, plus the load harness. Exit: a full German turn completes end to end on the laptop with a complete trace, and the harness runs a concurrency sweep without crashing. No GPU work is designed before this passes.
2. **Containerise and publish.** CUDA image with vLLM, pushed to Docker Hub. Verify vLLM support (gotcha 4) before booking a GPU.
3. **GPU run.** Metered, 10 to 12 GPU-hours over two or three sessions.
4. **Write-up.** README, charts, numbers.

**Status:** Phase 1 complete. Phase 2 complete: image `muddassirlateef/voxserve:gpu-83986ad`, scanned for secrets and started unchanged on an A5000, where it answered a two-turn call. Phase 3: the full benchmark ran on one A5000 on 2026-12-26; results in `bench/results`, tables and charts in the README. One caller: simple questions about 650 ms p50, parcel lookups about 1.3 s. With 2 callers 5 to 27 of 100 replies have an audible gap, with 5 most do, because a speech step that takes 42 ms alone takes 75 ms or more while the other models share the card. After an interruption the TTS stops within about 52 ms p50 and the LLM within 6 ms (`bench/cancel.py`). English was measured with one caller only (`demo_en`), about as fast as German. The demo video is attached to the GitHub release `demo-video`; it is cut locally from calls that `bench/record_call.py` records. The published image is commit `83986ad`; the numbers come from earlier builds. TTS `max_parallel` was swept at 2, 4, 8 and 16 (`parallel_*`): 8 is best and is what `gpu.yaml` uses; `gpu-load.yaml` keeps 16 because the published sweep used it. `configs/cpu-batching.yaml` has not been run through the app. Autoscaling was tested on one card (`configs/gpu-scale-*.yaml`, `scale_*` results): a second TTS copy fills the GPU but does not shorten the waits, and at 100 callers the card runs out of memory and the LLM engine dies. Every other config caps replicas at 1, except `gpu-cards-2.yaml`. Two cards were tested on 2026-12-27 (`cards_*`): with the speech model alone on the second card, 2 and 3 callers have no gaps and 5 have one in 100. With a speech copy on each card, nearly all gaps come from the copy next to the LLM (`bench/speech_copies.py`). The README keeps the prediction written before the test, including the part that was wrong. C's six gaps with one caller did not come back in a second run (`cards_apart_again`). MPS was tested on one card on 2026-12-28 (`mps_*`): with the LLM capped at 50% of the compute (`scaling.gpu_percent`), 2 and 3 callers have no gaps (39 of 202 without) and first audio is no slower; 5 callers still have 10 in 100, and a 25% cap is not better. Repeated on three more cards (`pair_*`, each with its own uncapped run): 3 callers 0 gaps in 408 replies over four cards against 124 without the cap, 4 callers 1 in 312. Uncapped runs vary a lot between cards (22 to 53 of 102), so compare a card only with itself. No config sets the cap by default, and the published image predates it. Not separated: compute against memory bandwidth, and what limits 5 callers. Open question: a faster TTS backend.

## Commands

```bash
uv sync                                          # dev environment
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
uv run pytest -m model                           # real models; run once per runtime environment
docker compose up --build                        # the app + Jaeger
python -m voxserve.app --config configs/cpu.yaml # the app, without compose
python -m bench.make_audio --config configs/cpu.yaml --out runs/caller
python -m voxserve.client runs/caller/1_where.wav runs/caller/2_number.wav

# Load test against the stub LLM
docker compose -f docker-compose.yml -f bench/compose.stub.yml up -d
docker compose exec app python -m bench.load --hardware "..." --levels 1,5,10 runs/caller/1_where.wav runs/caller/2_number.wav
```

Run Ray only in Docker. Lint, types and unit tests may run natively.

## Constraints

- Budget about $20 in total. The GPU meter starts only once the code already works.
- Development machine: 6 cores, 31 GB RAM, Windows 11, Docker Desktop on WSL2. Treat its GPU as unavailable.
- Benchmark hardware: one rented RTX A5000, 24 GB.
- In local development the LLM is not self-hosted. It uses a free hosted OpenAI-compatible endpoint, which the registry makes a config change.
- The demo is in German and English, chosen per call (`/call?language=English`, default in the config). Licence is MIT.

## Architecture

One Ray Serve app, four deployments:

```
audio in -> VAD (Silero ONNX, CPU) -> ASR -> LLM -> TTS -> audio out
```

| Leg | Backends | Local model | GPU model |
|---|---|---|---|
| ASR | `vllm` (streaming), `transformers` (batch, timestamps), `onnx` (quantized, CPU) | `Qwen/Qwen3-ASR-0.6B` | `Qwen/Qwen3-ASR-1.7B` |
| LLM | `vllm`, `openai_compatible` | hosted endpoint | `Qwen/Qwen3.5-4B`, or `Qwen/Qwen3.5-2B` if VRAM is tight |
| TTS | `transformers`, `onnx` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` |

- Each deployment has its own replica count, autoscaling bounds and GPU fraction.
- `@serve.batch` on at least ASR, with `max_batch_size` and `batch_wait_timeout_s` from config.
- Fractional `num_gpus` packs replicas onto one card.
- If VRAM is tight, shrink the LLM to 2B. Do not shrink the TTS.

### Backend registry: the centrepiece

The same model served by different runtimes, chosen by config with no code change. A backend implements `load`, `warmup`, `infer` (async iterator of chunks), `capabilities` and `unload`. Treat it as the core design, not a utility layer.

`capabilities()` reports real differences. A request a backend cannot serve raises a clear error.

### Where things live

- `backends/`: the registry, one module per backend.
- `session.py`: one call's conversation logic. It does not import Ray, so it is tested with fakes.
- `app.py`: Ray Serve deployments and the WebSocket ingress. The only module that imports Ray.
- `telemetry.py`: spans, the CSV exporter, and `Served`, which carries who did the work.
- `hud.html`: the live latency page. One file, no build step, served at `/`. It must fit 1920x980 without scrolling, because the demo video records it at that size. Its colours follow the speaker: orange for the caller and hearing them, black for the LLM, blue for the agent and making its speech. No cards, no coloured edges.
- `vad.py`, `sentences.py`, `demo.py` (the scenario and tool, one per language in `SCENARIOS`), `client.py`.

### Barge-in

If the caller resumes before hearing any reply, the turn is not a barge-in: its audio is joined to what follows (`turn.resumed`). Only audio that was sent goes into the history. `cancel_ms` in the events covers the ingress only. The real figure is when the cancelled replica span (`tts.infer`, `llm.infer`) ends, relative to the start of `barge_in`.

An interruption cancels in-flight LLM generation and TTS synthesis. Cancellation latency is measured.

## Instrumentation

OpenTelemetry, one trace per turn. Spans: `turn` (parent), `vad.speech_end`, `asr.first_partial`, `asr.final`, `llm.first_token`, `llm.complete`, `tts.first_audio`, `tts.complete`, `playback.start`.

Attributes on every span: `backend`, `model_id`, `replica_id`, `batch_size`, `concurrency`.

- Replicas add `asr.infer`, `llm.infer` and `tts.infer`, which end when the model is idle. `vad.speech_end` spans the silence before detection.
- Headline metric: `vad.speech_end` to `playback.start`.
- Report p50, p95 and p99 per stage. Never means.
- Export to Jaeger and to a flat CSV. A live HUD shows per-stage timings.

## Benchmarks (`bench/`)

1. Latency budget: single call, at least 100 turns.
2. Concurrency sweep: 1, 5, 10, 20, 50, 100 calls. Mark where time-to-first-audio p95 crosses 800 ms, and record replica counts and GPU utilisation.
3. Backend comparison: one ASR model on all three backends. Latency, throughput, memory, WER.
4. Vendor claims: ASR 0.6B "2000 times throughput at a concurrency of 128", TTS "97ms".

`bench/load.py` runs the sweep and writes `runs/load/<time>/`. Unanswered turns count as the slowest, so a percentile can be `null`. Results with `model_id: stub` used `bench/stub_llm.py`: never report them as LLM latency. `--gpu` records utilisation and memory. `bench/tts_speed.py` tests whether speech is made faster than it plays.

`bench/run_all.sh` runs everything inside the GPU image (about 2 h) and skips steps whose result exists; `bench/report.py` rewrites the README tables and `docs/*.svg` from `bench/results`. Never edit those by hand. The README opens for newcomers: banner, moving clip, `highlights` block, plain-language points, quickstart; details come after. `docs/banner-*.svg` and `docs/demo.webp` are artwork from the demo call, made locally.

Warm up before measuring and say how. State hardware, model revision and exact config for every number. Report results that contradict expectations.

## Hard rules

**Never commit, in any file, comment or commit message:**

- The name of any employer or company connected with the author, past, present or prospective, or a statement that the project is aimed at one.
- Any employer-specific detail, figure, hardware name, model name or internal finding.
- Real call audio, customer data or third-party recordings. Test audio is synthetic, from the TTS leg, or public domain.
- API keys, tokens or endpoint credentials. `.env.example` holds placeholders only.

**Claims:**

- Never describe this as production, deployed or in use by anyone. The README says so plainly.
- Never state a performance number that a script in the repo cannot regenerate. If something was not measured, say so instead of estimating.
- Label model-card figures as vendor claims until measured here, then report the measurement with its hardware.

**Engineering:**

- The CPU and GPU paths are the same code with a different config file. Any divergence is a bug.
- The registry reports capability differences honestly and refuses unsupported combinations loudly. No silent fallbacks.
- `bench/run_all.sh` regenerates every figure in the README.
- `LICENSE` holds the MIT text and nothing else, or GitHub shows it as "Other".
- CI runs lint, typecheck and the CPU tests, and stays green.

## Gotchas

1. **vLLM defaults to `gpu_memory_utilization=0.90`** and starves the other deployments. Set it explicitly on every vLLM instance. `configs/gpu.yaml` gives ASR 0.26 and the 4B LLM 0.46, and all three models fit.
2. **Ray's `num_gpus` is accounting, not enforcement.** Ray will overcommit the card and you get an OOM. The VRAM budget is ours to enforce.
3. **Keep Qwen3.5 thinking mode off.** It causes seconds of silence before first audio. Verify it under the real serving config.
4. **vLLM 0.36.0 supports both models, checked in its source, not yet on a card.** Its built-in realtime mode for Qwen3-ASR is useless here: it cuts audio into separate 5-second pieces. We send the growing audio again instead (`partial_every_ms`), as Qwen's own package does.
5. **Qwen3-ASR on vLLM gives no timestamps.** The "no batching while streaming" limit on the model card belongs to the `qwen-asr` package; the engine batches continuously, so `batch_size` on its spans is always 1 and says nothing. Anything needing timestamps routes to `transformers`, explicitly. Per the model card, timestamps also need the separate `Qwen/Qwen3-ForcedAligner-0.6B` model.
6. **RunPod's HTTP proxy may not carry WebRTC or WebSocket well.** Test transport early in Phase 3. `--source file` is the reproducible benchmark input; the live microphone is for the video only.
7. **Ray on native Windows is unreliable.** Always Docker.
8. **The local GTX 1650 cannot run any of this.** Do not design around it.

Found while scaffolding:

9. **ASR and TTS cannot share a Python environment.** `qwen-tts` 0.1.1 pins `transformers==4.57.3`; native Qwen3-ASR (the `-hf` repos) needs `>=5.13`. Use one virtualenv per runtime, selected per deployment with Ray's `runtime_env={"py_executable": ...}`. Tested on Ray 2.61.0: batching, streaming and cancellation work across environments. Every environment needs the same Ray version.
10. **The `qwen-tts` package does not stream audio, but our backend does.** The package's `non_streaming_mode=False` only simulates streaming text input. `tts_transformers.py` takes each frame's codes from a hook on the talker and decodes them in chunks (`_codec.py`, shared with the `onnx` backend). It calls private methods of the package, so keep `qwen-tts==0.1.1` pinned. Batches change a position offset stored on the model, so they run alone. The package's own loop is slower than playback even on an A5000, because it is Python-bound. `compiled: true` replaces it: `_rows.py` schedules sentences, which join and leave one shared batch between frames, and `_qwen_tts_fast.py` holds the compiled model steps and decoder. `pytest -m model -k compiled_loop` proves the codes equal the package's in float32; run it after any change there. More threads do not help: they fight over the interpreter lock.
11. **The Ray dashboard accepts jobs, so treat it as remote code execution.** Ray 2.61.0 asks for a token by default (`/api/...` answers 401); older versions had no authentication. Leave the token on, and read replica counts from the app's `/replicas` instead. Never expose port 8265 publicly. On a rented box, use an SSH tunnel.
12. **The int8 ONNX ASR is not text-identical to the original.** On three synthetic German clips it wrote "vier sieben eins eins" where transformers and the fp32 ONNX export both wrote "4711", given the same prompt. Normalise numbers before computing WER, and report the difference.
13. **The ONNX ASR decoder has a fixed batch size of 1.** The `onnx` ASR backend must not report batching.
14. **Give both ASR runtimes the same prompt.** `onnx-asr` puts the language in the system prompt; transformers prefills `language German<asr_text>`. Use the transformers form, empty system turn included. vLLM's own transcription prompt omits that turn.
15. **Pin `tokenizers<1` for the ONNX TTS environment.** Version 1.0 removed `Tokenizer.encode`, which the export's reference code uses.
16. **Load one GPU model at a time** (`_gpu.py`), including the TTS compile and warm-up. vLLM sizes its cache from the memory in use on the whole card.
17. **The GPU image is built on a RunPod pod with kaniko** (`docker/build_on_pod.sh`), never on the laptop: the connection is too slow. Its torch needs CUDA 13, so pick a host whose driver supports that. vLLM's warning that FlashInfer kernels are missing is harmless on the A5000 (Ampere), where it uses FlashAttention; on newer cards install them.
18. **The first start on a new GPU machine takes about 5 minutes.** vLLM and torch compile kernels and cache them on that machine; the 4B LLM's engine alone took 151 s. It is not a hang.
19. **Limits hide in front of the model.** Ray's `max_ongoing_requests` (our default: 8) and Python's shared thread pool (5 threads in a one-CPU replica) each kept the speech batch nearly empty while the card looked busy. Before blaming the GPU, compare the batch size inside the loop with the number of callers.
20. **Check the LLM after changing the instructions** with `bench/llm_check.py`. The 4B once announced lookups without making them and invented a status. Keep lookups and their results in the call history: without them, the 4B skipped the lookup after "Sorry, I meant 4712" in 3 of 4 calls and made up an answer. Single questions do not show this, so the check has a case with earlier turns.
21. **Never replay identical audio.** vLLM caches it: replays showed 2012 times throughput where fresh audio gave 917. `fresh()` in `bench/load.py` adds inaudible noise to every call.
22. **Check synthetic caller clips before recording with them.** The TTS sometimes pauses for a second, garbles digits or adds words, and loses count of repeated digits ("neun neun neun neun"). Transcribe each clip and compare.
23. **Ray scales on `target_ongoing_requests`, not on `max_ongoing_requests`.** It counts waiting and running requests, so a high maximum does not hide load. Lowering the maximum starves the speech batch (gotcha 19).
24. **Do not run the parcel sweep with the 2B LLM.** With the current instructions it made 0 of 50 lookups, so replies look faster only because work is skipped.
25. **Check that ECC is off on the rented card** (`nvidia-smi`: 24,564 MiB, not 23,028). ECC takes 1.5 GiB, and the published numbers come from cards without it.
26. **Start a new image on a clean machine before naming it in the README.** RunPod's base image sets `HF_HUB_ENABLE_HF_TRANSFER=1` without the package it needs, so every model download failed. Earlier tests hid this, because their scripts had downloaded the models first. The Dockerfile now sets it to 0.
27. **`gpu_percent` needs the MPS daemon** (`nvidia-cuda-mps-control -d`), started before the app. Without it the driver ignores the cap silently, so `mps.py` refuses to start. It caps compute, not memory bandwidth, and reserves nothing for the other models.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.svg">
  <img alt="voxserve: a voice agent that runs on your own GPU" src="docs/banner-light.svg" width="100%">
</picture>

<h3 align="center">Talk to it, interrupt it, and see where every millisecond goes.</h3>

<p align="center">
voxserve is a real-time voice agent in German and English.<br>
It listens, thinks and speaks with open models that you host yourself, all on one graphics card.
</p>

<p align="center">
  <a href="https://github.com/muddassir-lateef/voxserve/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/muddassir-lateef/voxserve/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-12151a"></a>
  <img alt="Ray Serve" src="https://img.shields.io/badge/orchestration-Ray%20Serve-2440e6">
  <img alt="vLLM, transformers, ONNX" src="https://img.shields.io/badge/engines-vLLM%20%C2%B7%20transformers%20%C2%B7%20ONNX-f04e16">
</p>

<p align="center">
  <a href="https://github.com/muddassir-lateef/voxserve/releases/download/demo-video/voxserve-demo.mp4"><b>Watch the demo</b></a> &nbsp;·&nbsp;
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#results">Results</a>
</p>

<a href="https://github.com/muddassir-lateef/voxserve/releases/download/demo-video/voxserve-demo.mp4"><img alt="A call on the live page: the caller asks for a parcel, three models work, and the agent answers" src="docs/demo.webp" width="100%"></a>

<p align="center">A real call in real time, on one rented RTX A5000. The caller's voice is computer-generated.<br>
<a href="https://github.com/muddassir-lateef/voxserve/releases/download/demo-video/voxserve-demo.mp4">Watch both calls with sound</a>, in English and German (3 minutes, 35 MB).</p>

<!-- results:highlights -->
| 647 ms | 1,305 ms | 21.4 GiB | 52 ms |
| :---: | :---: | :---: | :---: |
| to the first sound of a simple reply | to the first sound of a reply that needs a lookup | of GPU memory for all three models, on one 24 GB card | for the voice to stop when it is interrupted |

Typical values (p50; peak for memory) with one caller, on one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. Reply times are for the slower of German and English, and start after the 500 ms of silence that end the caller's turn. [All results](#results).
<!-- /results -->

## Highlights

- **The whole conversation on one GPU.** Speech recognition, LLM and speech synthesis share a single 24 GB card, with no outside AI service involved. (To try it without a GPU, only the LLM comes from a hosted service.)
- **It behaves like a phone call.** The agent starts speaking before its answer is complete, stops when you talk over it, and looks things up while you wait.
- **Change the engine, not the code.** The same model can run on vLLM, transformers or ONNX, chosen in a config file. What an engine cannot do is reported as an error, never hidden.
- **Every millisecond has an owner.** Each turn is one trace. A live page shows both voices, the transcript and what each model is doing, as it happens.
- **Measured until it breaks.** Load tests go from 1 to 100 callers. One caller is served smoothly. With two, some replies already have an audible gap, and with five, most do.
- **The cause, isolated.** One card shared by all three models serves one caller without gaps. A card that only makes speech serves about five. In the same calls, a speech copy next to the LLM had gaps in 26 of 46 replies, and one on its own card in 0 of 53. [How this was tested](#is-it-the-shared-card).
- **And a fix for one card.** Limiting the LLM to half of the card's compute takes one card from one caller to four, with one gap in 312 replies. With three callers, 0 of 408 replies had a gap, against 124 without the limit. Replies start about as fast as before. Per card, that is more than a second card gave. [What it costs](#can-one-card-be-enough).
- **Vendor claims, tested.** Two speed claims from the model cards, [measured again](#vendor-claims-tested) on this card.

> This is a benchmark and demo repository. It is not production software, and nobody is running it as a service.

## Quickstart

### CPU

```bash
git clone https://github.com/muddassir-lateef/voxserve && cd voxserve
cp .env.example .env    # add a hosted OpenAI-compatible endpoint
docker compose up --build
```

The first start downloads the models. Then call the agent with recorded audio, one file per utterance (16 kHz mono WAV):

```bash
docker compose exec app python -m bench.make_audio --config configs/cpu.yaml --out runs/caller
docker compose exec app python -m voxserve.client runs/caller/1_where.wav runs/caller/2_number.wav
```

Or open <http://localhost:8000>, choose German or English, and call with a microphone. The page shows both voices, the live transcript and the latency of every stage as the call happens. Traces appear in Jaeger at <http://localhost:16686> and as CSV files in `runs/traces`.

On a CPU the LLM comes from a hosted endpoint, because a laptop cannot serve one at conversational speed. The backend registry makes that a config choice, not a separate code path.

### GPU

The same code with a different config file. The image `muddassirlateef/voxserve:gpu-daf2d6f` on Docker Hub needs a 24 GB card with a CUDA 13 driver. From a shell inside it:

```bash
python -m voxserve.app --config configs/gpu.yaml       # the demo, with live transcripts
python -m voxserve.app --config configs/gpu-load.yaml  # without them, for load tests
```

The first start on a new machine took about nine minutes in our test: the models are downloaded, and vLLM and PyTorch compile kernels. The image holds the code of commit `daf2d6f`, including the benchmark scripts. It was started unchanged on a rented A5000 and answered a call of two turns, once with the standard config and once with the LLM capped at 50% of the card. The published numbers were measured with earlier builds of the same project, not with this exact image.

## How it works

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

Ray Serve runs each part as its own deployment, with its own replicas and share of the GPU:

![The Ray dashboard with all five deployments healthy, one replica each](docs/ray-dashboard.png)

## Results

Everything below was measured on one rented RTX A5000, and [`bench/run_all.sh`](bench/run_all.sh) regenerates it.

### Latency budget

<!-- results:latency -->
![Latency budget](docs/latency-budget.svg)

| Stage | p50 | p95 | p99 |
| --- | --- | --- | --- |
| Speech recognition | 145 ms | 168 ms | 192 ms |
| LLM, first sentence | 408 ms | 1,016 ms | 1,034 ms |
| Speech synthesis | 223 ms | 306 ms | 332 ms |
| **Time to first audio** | **857 ms** | **1,431 ms** | **1,456 ms** |
| of which: Greeting and question | 646 ms | 785 ms | 857 ms |
| of which: Parcel number, with lookup | 1,332 ms | 1,435 ms | 1,472 ms |

100 turns, one call at a time, on one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. The stages are ranked separately, so a column does not add up. Half of the turns need a parcel lookup, for which the LLM runs twice. The overall p50 lies between the two kinds of turn and describes neither, so read the last two rows. The clock starts when the end of speech is detected, which takes 500 ms of silence first.
<!-- /results -->

#### German and English

<!-- results:languages -->
| Language | p50 | p95 | Greeting and question, p50 | Parcel number, with lookup, p50 | Replies with an audible gap |
| --- | --- | --- | --- | --- | --- |
| German | 725 ms | 1,339 ms | 619 ms | 1,305 ms | 0 of 100 |
| English | 734 ms | 1,244 ms | 647 ms | 1,213 ms | 0 of 100 |

Time to first audio with one caller and live transcripts on (`configs/gpu.yaml`), on one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz.
<!-- /results -->

### Concurrency

<!-- results:concurrency -->
![Concurrency](docs/concurrency.svg)

The p95 first misses 800 ms at **1 caller**, the lowest level tested.

| Callers | p50 | p95 | Answered | Replies with an audible gap | GPU busy (p50) | Peak GPU memory |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 857 ms | 1,431 ms | 100 of 100 | 0 of 100 | 0% | 21.4 GiB |
| 5 | 1,088 ms | 2,489 ms | 100 of 100 | 59 of 100 | 49% | 21.3 GiB |
| 10 | 1,828 ms | 3,890 ms | 100 of 100 | 98 of 100 | 46% | 21.6 GiB |
| 20 | 4,609 ms | 8,850 ms | 120 of 120 | 119 of 120 | 51% | 22.1 GiB |
| 50 | 13,844 ms | 20,654 ms | 100 of 100 | 100 of 100 | 96% | 22.5 GiB |
| 100 | 35,065 ms | no answer | 160 of 200 | 156 of 200 | 53% | 23.4 GiB |

**Every level ran with one replica per model, because the config allows no more** (`max_replicas: 1`). This sweep does not test autoscaling. GPU busy is the median over a whole level, including the start of the calls and the pauses between rounds, so it reads low.
<!-- /results -->

### Where the time goes

<!-- results:stages -->
| p50 by stage | 1 caller | 5 callers | 10 callers | 20 callers | 50 callers | 100 callers | Growth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Speech recognition | 145 ms | 180 ms | 285 ms | 354 ms | 373 ms | 584 ms | 4 times |
| LLM, first sentence | 408 ms | 487 ms | 740 ms | 1,525 ms | 2,369 ms | 3,689 ms | 9 times |
| Speech synthesis, first audio | 223 ms | 290 ms | 750 ms | 1,110 ms | 10,944 ms | 31,107 ms | 140 times |
<!-- /results -->

From 50 callers on, **speech synthesis is most of the wait**, and it grows far faster than anything else. Up to 20 callers the LLM takes about as long or longer to reach its first sentence. Its p50 needs care: greetings are fast and parcel lookups slow, and the median falls between the two groups. As in the sweep, whose data this is, unanswered turns count as the slowest.

### The real-time cliff

A voice has a deadline that a chatbot does not: each sentence must be made faster than it plays. The application starts speaking after 240 ms of audio, and the next piece is 320 ms long. So speech must be made at 1.33 times real time, or the caller hears a gap. Below 1.00x a gap cannot be avoided, unless the caller waits longer for the reply to start.

<!-- results:realtime -->
| Sentences at once | Speed of each, p50 | Slowest 5% | Sentences with a gap | Speed of all together |
| --- | --- | --- | --- | --- |
| 1 | 1.95x | 1.84x | 0 of 8 | 1.99x |
| 2 | 1.74x | 1.62x | 0 of 16 | 3.48x |
| 4 | 1.56x | 1.46x | 1 of 32 | 5.90x |
| 8 | 1.14x | 1.05x | 57 of 64 | 8.81x |
| 16 | 0.83x | 0.77x | 128 of 128 | 12.63x |

The speed that playback needs, **1.33x real time**, is lost **between 4 and 8 sentences at once**. Real time itself, 1.00x, is lost between 8 and 16.

The speech model alone, without the LLM or speech recognition, on one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. Here every late chunk counts as a gap, however short.
<!-- /results -->

**The card is not out of throughput when voices start to break up.** Making more sentences at once keeps raising the total, but every single voice gets slower. Batching trades the speed of each voice for the speed of all, and a caller only hears their own.

**The sweep ran past this cliff, and that was our configuration mistake.** `configs/gpu-load.yaml`, which it used, allows 16 sentences at once (`max_parallel: 16`). At that number even the speech model alone has a gap in every sentence. The setting is not the whole story: in a call the speech model shares the card with the LLM, and gaps begin at 5 callers, long before 16 sentences are in progress.

### The best limit

If making many sentences at once breaks up every voice, should the speech model take fewer and let the rest wait? The same calls, with four values of `max_parallel`:

<!-- results:limits -->
**Replies with an audible gap**

| Callers | At most 2 | At most 4 | At most 8 | At most 16 |
| --- | --- | --- | --- | --- |
| 2 | 5/100 | 6/100 | 7/100 | 14/100 |
| 3 | 32/102 | 31/102 | 30/102 | 32/102 |
| 4 | 46/104 | 53/104 | 53/104 | 58/104 |
| 5 | 60/100 | 71/100 | 73/100 | 72/100 |
| 6 | 66/108 | 77/108 | 77/108 | 91/108 |
| 8 | 58/112 | 66/112 | 86/112 | 111/112 |
| 10 | 49/100 | 83/100 | 82/100 | 99/100 |
| 15 | 62/120 | 95/120 | 112/120 | 120/120 |
| 20 | 64/120 | 76/120 | 105/120 | 120/120 |

Every column has gaps, even at 2 callers.

**First audio, p50**

| Callers | At most 2 | At most 4 | At most 8 | At most 16 |
| --- | --- | --- | --- | --- |
| 2 | 1,046 ms | 964 ms | 1,072 ms | 982 ms |
| 3 | 1,305 ms | 1,027 ms | 1,061 ms | 1,056 ms |
| 4 | 1,465 ms | 1,088 ms | 1,070 ms | 1,068 ms |
| 5 | 2,319 ms | 1,387 ms | 1,116 ms | 1,309 ms |
| 6 | 3,428 ms | 1,723 ms | 1,279 ms | 1,390 ms |
| 8 | 6,712 ms | 2,738 ms | 1,372 ms | 1,428 ms |
| 10 | 9,918 ms | 4,434 ms | 2,624 ms | 2,036 ms |
| 15 | 20,200 ms | 10,485 ms | 4,137 ms | 2,692 ms |
| 20 | 29,414 ms | 15,137 ms | 5,486 ms | 4,382 ms |

Measured on one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. Peak memory of the fullest card: 22.1 GiB.

<details>
<summary>What the speech queue costs</summary>

**Speech synthesis, p50 (waiting included)**

| Callers | At most 2 | At most 4 | At most 8 | At most 16 |
| --- | --- | --- | --- | --- |
| 2 | 251 ms | 246 ms | 241 ms | 250 ms |
| 3 | 278 ms | 278 ms | 278 ms | 281 ms |
| 4 | 450 ms | 304 ms | 299 ms | 306 ms |
| 5 | 1,521 ms | 337 ms | 313 ms | 328 ms |
| 6 | 2,766 ms | 531 ms | 357 ms | 390 ms |
| 8 | 5,463 ms | 889 ms | 550 ms | 572 ms |
| 10 | 8,853 ms | 3,351 ms | 717 ms | 730 ms |
| 15 | 18,944 ms | 8,775 ms | 1,215 ms | 1,038 ms |
| 20 | 27,834 ms | 13,419 ms | 3,654 ms | 1,311 ms |

</details>
<!-- /results -->

**One A5000 serves one German call without gaps, and two with a gap in about one reply in twelve. (A second machine did worse with two callers: [27 of 100](#is-it-the-shared-card).) The limit is the real-time deadline, not memory or total throughput.** The single call is from the sweep above, which had no gaps in 100 replies.

- **No limit makes more callers gapless.** With two callers there are never more than two sentences to make, so all four settings do the same, and the gaps are there anyway. The speech model alone keeps up with four sentences at once. Next to the LLM and speech recognition it does not keep up with two callers.
- **8 is the best setting.** From eight callers on, 16 breaks up almost every reply. Limits of 2 and 4 have fewer gaps, but only because callers wait: with ten callers, a limit of 2 takes 9.9 s to the first sound and 8 takes 2.6 s. `configs/gpu.yaml` now uses 8.
- **A low limit causes gaps of its own.** The sentences of one reply are made one after another, so the second one has to queue again while the first is playing.
- **Memory was not the limit here.** These runs left almost 2 GiB of the card free. That is not true of every test: the sweep reached 23.4 GiB at its peak, and two copies of the speech model filled the card.

Each limit ran once, so small differences between columns mean nothing.

**A low limit does not remove the silence, it seems to move it to the front.** With ten callers, a limit of 2 gives 49 replies with a gap in 100 and a limit of 16 gives 99, which looks better. But the first audio then takes 9.9 s instead of 2.0 s (p50). The caller waits before the reply instead of during it, and a count of gaps does not see that. Sentences waiting in the queue would explain it, but the cause was not isolated. Lost replies do not: all were answered, except 2 of 120 with 20 callers and a limit of 2. **So neither number is enough alone.** Time to first audio misses the gaps, and the gap count misses the wait, which is why the load test here reports both.

### Scaling out

With 50 callers or more, most of the wait is for the speech model. Would a second copy of it help? Not on the same card.

<!-- results:scaling -->
| Callers | Speech copies | p50 | p95 | Answered | Replies with an audible gap | GPU busy (p50) | Peak GPU memory |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 758 ms | 1,345 ms | 100 of 100 | 0 of 100 | 39% | 17.7 GiB |
|  | 2 | 798 ms | 1,362 ms | 100 of 100 | 0 of 100 | 38% | 22.3 GiB |
| 5 | 1 | 1,036 ms | 2,306 ms | 100 of 100 | 50 of 100 | 55% | 17.6 GiB |
|  | 2 | 1,247 ms | 2,597 ms | 100 of 100 | 70 of 100 | 97% | 22.2 GiB |
| 10 | 1 | 1,311 ms | 3,301 ms | 100 of 100 | 92 of 100 | 59% | 17.9 GiB |
|  | 2 | 1,577 ms | 3,603 ms | 100 of 100 | 100 of 100 | 97% | 22.6 GiB |
| 20 | 1 | 3,567 ms | 7,868 ms | 120 of 120 | 119 of 120 | 55% | 18.2 GiB |
|  | 2 | 3,536 ms | 7,884 ms | 120 of 120 | 120 of 120 | 98% | 23.0 GiB |
| 50 | 1 | 13,719 ms | 20,087 ms | 100 of 100 | 99 of 100 | 100% | 18.7 GiB |
|  | 2 | 13,105 ms | 20,967 ms | 100 of 100 | 100 of 100 | 100% | 23.4 GiB |
| 100 | 1 | 34,599 ms | no answer | 167 of 200 | 163 of 200 | 100% | 19.7 GiB |
|  | 2 | 24,731 ms | no answer | 114 of 200 | 114 of 200 | 100% | 23.5 GiB |

**Ray scaling by itself** (`configs/gpu-scale-auto.yaml`): With 10 callers, the second copy was ready 146 s after the load began. Ray waits before it acts, and the model has to load and warm up. Calls that began before it was ready: p50 2,010 ms, p95 5,084 ms. Calls after: p50 1,615 ms, p95 3,708 ms.

Measured on one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. GPU busy counts only the time when a reply was due.
<!-- /results -->

**What this shows**

- **The card is the limit, not the number of copies.** The second copy keeps the GPU busy nearly all the time from 5 callers on, but replies do not come sooner in any useful way: slower at 5 and 10 callers, about the same at 20 and 50. The likely reason is that the copies compete for the card, with each other and with the LLM.
- **At 100 callers, two copies are worse.** Fewer turns were answered, because 85 failed with an error. The lower p50 is no gain: failed turns leave less work for the rest. That run's log was not kept, but a trial run with the same settings failed with the same kind of error, and there the card's memory was full and the LLM's engine had crashed. Ray's GPU shares are bookkeeping and do not prevent this.
- **Splitting the batch costs speed.** With 5 callers neither limit matters, because there are never 16 or even 8 sentences to make. Yet two copies had more replies with gaps than one (70 against 50 of 100). One copy makes all sentences in shared steps. Two copies are separate processes that take turns on the card, each with a smaller and less efficient batch. This measurement cannot separate the lost batching from the cost of a second process.
- **Ray scales by itself, but too slowly for a sudden rush of calls.** The slowest replies did improve once the second copy was ready. That is probably not extra speed: in that run each copy takes at most 8 sentences at a time, so one copy alone made callers queue. In the table above, one copy takes 16 and two copies take 8 each.

**What had to change to fit two copies.** These runs use the 0.6B speech recognition model instead of the 1.7B, and smaller vLLM memory limits (`configs/gpu-scale-*.yaml`), so compare them with each other and not with the sweep above.

### Is it the shared card?

**Mostly, yes. Two copies of the speech model answered the same calls at the same time, one on the LLM's card and one on a card of its own. With five callers, the copy next to the LLM had gaps in 26 of 46 replies. The other had none in 53.**

This is the cleanest comparison in this repository. Same run, same machine, same load: only the card differs, so differences between runs cannot explain it. Nor can the amount of work: the second table shows that the shared card has gaps even when it makes only one or two sentences at once, and the copy with its own card has none.

**What sharing costs:** a card shared with the LLM and speech recognition serves one caller without gaps. A card that only makes speech serves about five, with one gap of 106 ms in 100 replies. That is roughly five times the callers, for twice the cards. Between five and ten callers nothing was tested. Every reply in this test was answered, also with ten callers, so the shares can be compared.

The first table splits setup B by copy, and the second sorts replies by how busy the speech model was. The others compare three setups, one after another, on one machine with two A5000s and at most 8 sentences at once: everything on one card (A), a speech copy on each card (B), and the speech model alone on the second card (C).

<!-- results:cards -->
**Two copies of the speech model in the same calls: replies with an audible gap**

| Callers | Copy next to the LLM | Copy with a card to itself |
| --- | --- | --- |
| 1 | 0/62 | 0/37 |
| 2 | 2/47 | 0/50 |
| 3 | 15/51 | 0/50 |
| 5 | 26/46 | 0/53 |
| 10 | 35/45 | 3/55 |

6 replies used both copies and are left out.

**Replies with an audible gap, by how many sentences the copy was making at once** (two callers or more)

| At once | Shared card (A) | Shared card (B) | Own card (B) | Own card (C) |
| --- | --- | --- | --- | --- |
| 1 | 1/25 | 9/81 | 0/89 | 0/42 |
| 2 | 36/112 | 25/48 | 0/62 | 0/118 |
| 3 to 4 | 76/105 | 26/35 | 0/37 | 0/112 |
| 5 to 6 | 49/60 | 18/25 | 3/20 | 1/33 |
| 7 to 8 | - | - | - | 15/49 |
| 9 to 10 | 88/100 | - | - | 19/48 |

**All three setups**

**Replies with an audible gap**

| Callers | One card | Two cards, speech alone on one | Two cards, a speech copy on each |
| --- | --- | --- | --- |
| 1 | 0/100 | 6/100 | 0/100 |
| 2 | 27/100 | 0/100 | 2/100 |
| 3 | 53/102 | 0/102 | 15/102 |
| 5 | 82/100 | 1/100 | 27/100 |
| 10 | 88/100 | 34/100 | 38/100 |

Most callers without a single audible gap: one card: 1; two cards, speech alone on one: fewer than 1; two cards, a speech copy on each: 1.

**First audio, p50**

| Callers | One card | Two cards, speech alone on one | Two cards, a speech copy on each |
| --- | --- | --- | --- |
| 1 | 834 ms | 826 ms | 862 ms |
| 2 | 967 ms | 751 ms | 888 ms |
| 3 | 1,115 ms | 837 ms | 860 ms |
| 5 | 1,112 ms | 805 ms | 917 ms |
| 10 | 2,491 ms | 925 ms | 1,324 ms |

Measured on two RTX A5000 24 GB on RunPod, 16.1 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. Peak memory of the fullest card: 21.4 GiB.

<details>
<summary>What the speech queue costs</summary>

**Speech synthesis, p50 (waiting included)**

| Callers | One card | Two cards, speech alone on one | Two cards, a speech copy on each |
| --- | --- | --- | --- |
| 1 | 237 ms | 244 ms | 227 ms |
| 2 | 268 ms | 237 ms | 228 ms |
| 3 | 318 ms | 259 ms | 234 ms |
| 5 | 341 ms | 265 ms | 269 ms |
| 10 | 726 ms | 321 ms | 323 ms |

</details>

**Longest silence inside a reply: p50 / p95 / worst reply**

| Callers | One card | Two cards, speech alone on one | Two cards, a speech copy on each |
| --- | --- | --- | --- |
| 1 | 0 / 0 / 95 ms | 0 / 101 / 140 ms | 0 / 0 / 17 ms |
| 2 | 0 / 498 / 1,198 ms | 0 / 6 / 29 ms | 0 / 16 / 156 ms |
| 3 | 107 / 1,118 / 1,386 ms | 0 / 12 / 27 ms | 0 / 448 / 714 ms |
| 5 | 441 / 1,532 / 1,862 ms | 0 / 29 / 106 ms | 0 / 974 / 1,574 ms |
| 10 | 954 / 2,425 / 2,576 ms | 65 / 195 / 304 ms | 32 / 1,815 / 2,311 ms |

Setup C with one caller, measured again later on a newly rented machine of the same type: 0/100 replies with an audible gap, longest silence 50 ms.
<!-- /results -->

**Two methods find the same limit.** Alone on its card, the speech model starts to miss its deadline between 4 and 8 sentences at once when tested [without any calls](#the-real-time-cliff). In real calls with two callers or more, setup C had one gap in 305 replies while at most 6 sentences were being made at once, and 34 in 97 with 7 or more.

**The prediction, and what happened.** The left side was [published before the test](https://github.com/muddassir-lateef/voxserve/commit/9875fb5), so that it could not be fitted to the result. The speech model alone makes one sentence at 1.95 times real time and playback needs 1.33 times, which leaves about 32% of the card for everything else.

| Setup | Predicted if sharing the card is the cause | Measured |
| --- | --- | --- |
| A. Everything on one card | Gaps from two callers on | **As predicted** |
| B. Two cards, a copy of the speech model on each | Closer to A than to C, because one copy still sits next to the LLM | **Wrong.** The totals are closer to C. The reason given was right, though: nearly all the gaps come from the copy next to the LLM, and with five callers or more its longest silences are almost as long as in A |
| C. Two cards, the speech model alone on the second | No gaps with several callers | **As predicted with two and three callers.** With five, one reply in 100 had a gap, of 106 ms. But there were also six short gaps with one caller |

- **The rule written beforehand was "If C still has gaps, the explanation is wrong".** Taken literally, C fails it, because it has a few. So sharing the card explains most of the gaps, not all of them: from two to five callers, setup A had 162 replies with gaps and setup C had one.
- **Setup C did worse than A with one caller, which is backwards.** It had six gaps of 101 to 140 ms, just over the 100 ms that counts as audible. They were not cold starts: four came in the first reply of a call and two in the second. They came in one stretch of the run: of the 35 replies with any late audio at all, 32 were among replies 21 to 80 of 100. The copy with its own card in setup B had no gap in 37 replies with one caller. That looked like a passing disturbance, and a second run of 100 replies had no gap at all (last line of the results above). So they did not come back, but what caused them is not known.
- **What exactly the models compete for is not measured.** It could be computing time or memory bandwidth. The LLM and speech recognition moved away together, so this test cannot say how much each one contributes. [The next test](#can-one-card-be-enough) limits only the LLM.
- **Results differ between machines.** Setup A had more gaps here than the same settings in [the best limit](#the-best-limit): 27 against 7 of 100 with two callers. Compare setups within this section only. Each one ran once. [How much runs differ](#can-one-card-be-enough) is shown in the next section.

### Can one card be enough?

**Yes, for four callers instead of one, if the LLM may use at most half of the card's compute.** With that cap, four callers had one audible gap in 312 replies, of 103 ms, on three cards. Three callers had none in 408 replies, on four cards. Without the cap, three callers had 124 in 408. The first audio usually came earlier, but on one card 108 ms later.

By default, the driver lets the programs on a card take turns and gives none of them priority. [NVIDIA MPS](https://docs.nvidia.com/deploy/mps/index.html) lets them run at the same time and can cap how much of the card's compute each may use. Here only the LLM is capped, and at most 8 sentences are made at once.

<!-- results:pairs -->
**Replies with an audible gap, on four cards, each compared with itself**

| Card | 3 callers, no cap | 3 callers, LLM at 50% | 4 callers, LLM at 50% | First audio p50, 3 callers (no cap / 50%) | LLM tokens/s, 3 callers (no cap / 50%) |
| --- | --- | --- | --- | --- | --- |
| 1 | 32/102 | **0/102** | - | 1,077 ms / 927 ms | 43 / 42 |
| 2 | 28/102 | **0/102** | 0/104 | 1,066 ms / 966 ms | 42 / 38 |
| 3 | 22/102 | **0/102** | 0/104 | 993 ms / 1,101 ms | 43 / 43 |
| 4 | 42/102 | **0/102** | 1/104 | 1,149 ms / 1,007 ms | 43 / 41 |
| All | 124/408 | **0/408** | 1/312 | - | - |

Longest silence inside a reply with three callers and the cap, p50 / p95 / worst reply, card by card: 0 / 33 / 96 ms; 0 / 0 / 35 ms; 0 / 0 / 11 ms; 0 / 0 / 81 ms.

Every run of this setup without a cap, with room for at least 4 sentences at once: with 2 callers 6, 7, 7, 14, 27 of about 100 replies had a gap; with 3 callers 22, 28, 30, 31, 32, 32, 42, 53 of about 100 replies had a gap.

Card 1: two RTX A5000 24 GB on RunPod, 16.1 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz; card 2: one RTX A5000 24 GB on RunPod, 10.2 CPU cores of an AMD EPYC 7B13 64-Core Processor; card 3: one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz; card 4: one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz.
<!-- /results -->

**Why pairs:** the same setup gives quite different results from one rented card to the next, as the list of uncapped runs shows. So each card is compared with itself, in one session. On card 3 the capped run came first, so a drift over time does not explain the difference either.

**Different caps, on the first card:**

<!-- results:one-card -->
**Replies with an audible gap**

| Callers | No MPS | MPS, no cap | MPS, LLM at most 50% | MPS, LLM at most 25% |
| --- | --- | --- | --- | --- |
| 2 | 7/100 | 2/100 | 0/100 | 0/100 |
| 3 | 32/102 | 24/102 | 0/102 | 0/102 |
| 5 | 59/100 | 64/100 | 10/100 | 15/100 |

Most callers without a single audible gap: no MPS: fewer than 2; MPS, no cap: fewer than 2; MPS, LLM at most 50%: 3; MPS, LLM at most 25%: 3.

**First audio, p50**

| Callers | No MPS | MPS, no cap | MPS, LLM at most 50% | MPS, LLM at most 25% |
| --- | --- | --- | --- | --- |
| 2 | 968 ms | 824 ms | 952 ms | 1,133 ms |
| 3 | 1,077 ms | 948 ms | 927 ms | 1,162 ms |
| 5 | 993 ms | 943 ms | 982 ms | 1,297 ms |

Measured on two RTX A5000 24 GB on RunPod, 16.1 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. Peak memory of the fullest card: 21.2 GiB.

<details>
<summary>What the speech queue costs</summary>

**Speech synthesis, p50 (waiting included)**

| Callers | No MPS | MPS, no cap | MPS, LLM at most 50% | MPS, LLM at most 25% |
| --- | --- | --- | --- | --- |
| 2 | 233 ms | 234 ms | 243 ms | 224 ms |
| 3 | 268 ms | 271 ms | 267 ms | 262 ms |
| 5 | 284 ms | 330 ms | 302 ms | 306 ms |

</details>

**First audio, p95**

| Callers | No MPS | MPS, no cap | MPS, LLM at most 50% | MPS, LLM at most 25% |
| --- | --- | --- | --- | --- |
| 2 | 1,785 ms | 1,516 ms | 1,762 ms | 2,418 ms |
| 3 | 2,051 ms | 1,808 ms | 1,978 ms | 2,668 ms |
| 5 | 2,515 ms | 2,310 ms | 2,273 ms | 3,313 ms |

**Longest silence inside a reply: p50 / p95 / worst reply**

| Callers | No MPS | MPS, no cap | MPS, LLM at most 50% | MPS, LLM at most 25% |
| --- | --- | --- | --- | --- |
| 2 | 0 / 148 / 328 ms | 0 / 0 / 208 ms | 0 / 15 / 75 ms | 0 / 0 / 5 ms |
| 3 | 0 / 581 / 1,036 ms | 0 / 424 / 576 ms | 0 / 33 / 96 ms | 0 / 23 / 56 ms |
| 5 | 204 / 1,291 / 1,721 ms | 153 / 1,308 / 1,547 ms | 2 / 180 / 420 ms | 8 / 265 / 400 ms |

**LLM speed for one reply, p50 (tokens per second, waiting included)**

| Callers | No MPS | MPS, no cap | MPS, LLM at most 50% | MPS, LLM at most 25% |
| --- | --- | --- | --- | --- |
| 2 | 54 | 55 | 45 | 29 |
| 3 | 43 | 54 | 42 | 27 |
| 5 | 39 | 49 | 38 | 25 |
<!-- /results -->

The machine had two cards, but these runs used only one.

**What the 50% cap costs depends on the comparison.** Both are for three callers:

- **Against a card without MPS, which is what most people run today: little.** The gaps disappear. The LLM writes 0 to 10% fewer tokens per second for each reply, depending on the card. The first audio came earlier on three cards and later on one. With two callers, tested on one card, the LLM went from 54 to 45 tokens per second.
- **Against MPS without a cap, which shows the price of the cap alone: 22% of the LLM's speed,** 42 instead of 54 tokens per second. This was measured on one card.

At 25% the price is real in both: 25 to 29 tokens per second, and replies start later.

**For the money:** a setting does more per card than a second card. One card with the cap serves four callers, with one gap in 312 replies. Two cards, with the speech model alone on one, serve about five, with one gap in 100. That is 4 callers per card against 2.5, or 1.6 times as many. The two-card result was measured once, and both together were not tested.

**Small differences are not safe to read.** Uncapped runs differ too much from each other to say whether MPS without a cap beats no MPS, or whether 25% beats 50% with five callers. 

**The prediction, and what happened.** The left side was [published before the test](https://github.com/muddassir-lateef/voxserve/commit/9c95cc2). It assumed that the speech model needs about 68% of the card (1.33 of 1.95).

| One card, 2, 3 and 5 callers | Predicted | Measured |
| --- | --- | --- |
| No MPS | Gaps from two callers on, as before | **As predicted** |
| MPS, no cap | Fewer gaps at best: nothing protects the speech model | **As predicted:** gaps at every level. Whether there are fewer is too close to call |
| MPS, the LLM capped at 50% | Gaps remain, because 50% is less than the 68% needed | **Wrong with two and three callers**, where there were none. With five, 10 of 100 replies had one |
| MPS, the LLM capped at 25% | No gaps with two callers, and a slower LLM | **As predicted**, and none with three callers either |

- **It is the cap that helps.** MPS without a cap had 24 replies with gaps with three callers and 64 with five, close to no MPS. Whether it helps a little or not at all cannot be said from one run.
- **The 68% estimate was too simple.** It treats the card as one supply that is split in fixed shares. One possible reason is that the LLM does not compute all the time, so the speech model often gets more than half. That was not measured.
- **This makes the LLM the main cause of the gaps on a shared card.** It does not show what the two compete for: a program that computes less also uses less memory bandwidth.
- **Five callers are still too many for one card.** A stricter cap did not remove the gaps, so something else may limit it there. Speech recognition, which had no cap, is one candidate. The speech model on its own card had one gap in 100 replies with five callers.
- **The closest calls with the cap:** with three callers, the worst silence in 408 replies was 96 ms, and 100 ms counts as audible. With four callers it was 103 ms, on the card that also had the most gaps without the cap.
- **Four callers had no run without the cap on these cards.** With three callers and no cap, the same cards already had 22 to 42 gaps in 102 replies. In every uncapped test here, each step from two to five callers brought more gaps, so four would hardly do better. One caller with MPS was not tested.

**Does it hold on other cards? It did, on all three.** This prediction was also [published before the test](https://github.com/muddassir-lateef/voxserve/commit/230f297). It asks whether the effect holds on other cards, not whether it exists on the first one. More than 5 gaps with the cap, next to a normal run without it, would have meant that the claim does not hold on that card.

| On each of three more cards | Predicted replies with a gap | Measured |
| --- | --- | --- |
| 3 callers, no cap | 30 to 53 of 102 | **Partly wrong:** 28, 22 and 42. Two cards did better than expected |
| 3 callers, the LLM capped at 50% | 0 or 1 of 102 | **As predicted:** 0, 0 and 0 |
| 4 callers, the LLM capped at 50% | 1 to 8 of 104 | **Better than predicted:** 0, 0 and 1 |

**Open questions:** why uncapped runs with three callers range from 22 to 53 gaps in 102 replies, 2.4 times as many in the worst of eight runs as in the best; what limits five callers; whether the models compete for computing time or memory bandwidth; and whether the cap works as well on other types of card.

**To use it,** start the MPS daemon and set the cap in the config. The app refuses to start if a cap is set and the daemon does not answer. The published image is older than this setting, so run it from a clone of this repository. No config sets it by default.

```bash
nvidia-cuda-mps-control -d
```

```yaml
llm:
  scaling: { num_cpus: 1, num_gpus: 0.5, max_ongoing_requests: 128, gpu_percent: 50 }
```

**Other ways out:** a separate card for the speech model, which is measured above, or a faster way to run it. It runs on transformers with a compiled loop written for this project, and whether another runtime would be faster is an open question. The A5000 cannot be split into fixed parts (MIG).

### Interruptions

When the caller talks over the agent, or goes on after a pause, the work in progress is cancelled. This is how long each model kept going after the app decided to stop:

<!-- results:interruptions -->
| Model interrupted while working | Times | p50 | p95 | p99 |
| --- | --- | --- | --- | --- |
| Speech synthesis | 110 | 52 ms | 140 ms | 197 ms |
| LLM | 155 | 6 ms | 9 ms | 14 ms |

Measured with one caller on one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz.
<!-- /results -->

The app decides 160 ms after the caller starts to speak, so that a cough does not end a reply. For speech synthesis the time ends when the model has dropped the sentence. For the LLM it ends when the engine has been told to abort, and vLLM may still finish the step it is in.

### Backend comparison

<!-- results:backends -->
| Runtime | Latency p50 / p95 | Throughput | GPU memory | Host memory | WER |
| --- | --- | --- | --- | --- | --- |
| `vllm`, GPU | 81 / 120 ms | 178 times (16 at once) | 6.1 GiB | 2.8 GiB | 4.5% |
| `transformers`, GPU | 409 / 565 ms | 67 times (16 at once) | 3.5 GiB | 1.7 GiB | 5.0% |
| `transformers`, CPU | 952 / 1,394 ms | 7 times (4 at once) | none | 4.6 GiB | 4.5% |
| `onnx` fp32, CPU | 884 / 1,199 ms | 3 times (1 at once) | none | 4.2 GiB | 4.5% |
| `onnx` int8, CPU | 638 / 906 ms | 5 times (1 at once) | none | 1.7 GiB | 10.5% |

**This is the 0.6B model, not the 1.7B that the application runs:** the ONNX export exists only for the 0.6B, and every row should run the same model. It compares runtimes and does not describe the deployed system.

Qwen3-ASR-0.6B on 50 synthetic German sentences (171 s of speech), on one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. Throughput is seconds of speech transcribed per second. vLLM reserves its GPU memory up front, as configured, so that column is a setting and not a need.
<!-- /results -->

#### Vendor claims, tested

<!-- results:claims -->
| Vendor claim | Source | Measured here |
| --- | --- | --- |
| 2000 times throughput at a concurrency of 128 | Qwen3-ASR-0.6B model card | 304 times on short sentences, 917 times on 30 s recordings, 128 at once |
| End-to-end synthesis latency as low as 97 ms | Qwen3-TTS model card | First 80 ms of audio, one sentence at a time. 0.6B: 101 ms p50, 122 ms p95, but 58 of 100 sentences had a gap. 1.7B: 101 ms p50, 117 ms p95, but 32 of 100 sentences had a gap |

Measured on one RTX A5000 24 GB on RunPod, 7.7 CPU cores of an Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz; the vendor's setup may differ. The gaps are why the application starts with 240 ms of audio instead of 80 ms.
<!-- /results -->

## Model choices

All selected models are open-weight under Apache 2.0.

| Leg | Model | Why |
|---|---|---|
| ASR | `Qwen/Qwen3-ASR-1.7B` | Transcribes while the caller is still speaking (vLLM backend only), German support |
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
- **Interruptions** are a caller talking over a reply 50 times, and 50 questions with a pause of 0.45 to 0.8 seconds in the middle. Pauses inside the synthetic speech add more, and every model that was cancelled while working counts.
- **Percentiles** use the nearest rank, so each one is a value that was measured.
- **Word error rate** ignores case and punctuation, and treats "vier sieben eins eins" and "4711" as equal.

## Limitations

- **Scaling was only tested for the speech model, on one and two cards.** Everything outside [Scaling out](#scaling-out) and [the two-card test](#is-it-the-shared-card) ran with one replica per model. Each setup ran once, except setup C with one caller. More than two cards, and more than ten callers on two cards, are not measured.
- The card serves one caller smoothly. With two callers, 5 to 27 of 100 replies had an audible gap, depending on the settings and the machine, with three a third to a half, and with five most of them. [Capping the LLM](#can-one-card-be-enough) removes the gaps with three callers, measured on four A5000s, and nearly all with four. Other card types were not tested.
- The test audio is synthetic and clean. Some recognition errors come from the synthetic voice, so the error rates compare runtimes and say nothing about real telephone calls.
- English was only measured with one caller. The load test, the speech recognition comparison and the interruptions are in German.
- Every caller says the same two sentences, and the reply times do not include a real network.
- The backend comparison uses the 0.6B speech recognition model, because the ONNX export exists only in that size. The application uses the 1.7B.
- Qwen3-ASR gives no word timestamps on vLLM. Only the `transformers` backend does, with a separate aligner model.
- The microphone page has only been tested with simulated audio, and no real voice was part of any measurement.

## Licence

[MIT](LICENSE)

#!/usr/bin/env bash
# Regenerate every number and figure in the README, from scratch, on one GPU.
#
#   HARDWARE="RTX A5000 24 GB, ..." bench/run_all.sh
#
# Run it inside the GPU image, from the repository root. Results go to
# bench/results. A step whose result exists is skipped, so a run that broke off
# can continue; delete bench/results to start again. Steps run one at a time,
# because they would slow each other down.
set -euo pipefail
: "${HARDWARE:?describe the machine: it is recorded with every number}"
cd "$(dirname "$0")/.."
venvs=${VENVS:-/venvs}
out=bench/results
work=runs/bench
export PYTHONPATH=$PWD/src:$PWD PYTHONUNBUFFERED=1
mkdir -p "$out/asr" "$work"

step() { # step <result file> <command...>: keeps the output only if it succeeded
    local result=$1
    shift
    if [[ -e $result ]]; then echo "have $result"; return; fi
    echo "$(date +%T) $result"
    "$@" >"$work/partial" 2>"$work/$(basename "$result").log" ||
        { echo "FAILED: $result, see $work/$(basename "$result").log" >&2; return 1; }
    mv "$work/partial" "$result"
}

app=
stop_app() {
    [[ -n $app ]] || return 0
    kill "$app" 2>/dev/null || true
    wait "$app" 2>/dev/null || true
    "$venvs/main/bin/ray" stop --force >/dev/null 2>&1 || true
    app=
    sleep 5
}
trap stop_app EXIT

start_app() {
    "$venvs/main/bin/python" -m voxserve.app --config "$1" >"$work/app.log" 2>&1 &
    app=$!
    for _ in $(seq 300); do
        curl -sf -m 3 localhost:8000/healthz >/dev/null && return
        kill -0 "$app" 2>/dev/null || break
        sleep 3
    done
    echo "the app did not start, see $work/app.log" >&2
    return 1
}

load() { # load <name> <config> <levels> [language] [recordings]
    if [[ -e $out/$1/summary.json ]]; then echo "have $1"; return; fi
    echo "$(date +%T) $1"
    start_app "$2"
    rm -rf "${work:?}/$1"
    "$venvs/main/bin/python" -m bench.load --gpu --hardware "$HARDWARE" --levels "$3" \
        --language "${4:-German}" --min-turns "${MIN_TURNS:-100}" --out "$work/$1" \
        "${5:-runs/caller}"/1_where.wav "${5:-runs/caller}"/2_number.wav
    nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader >"$work/$1.cards"
    stop_app
    mkdir -p "$out/$1"
    cp "$work/$1"/*/{summary.json,turns.csv} "$out/$1/"
}

# Test audio, spoken by the TTS model.
[[ -e runs/caller/7_goodbye.wav ]] ||
    "$venvs/tts/bin/python" -m bench.make_audio --config configs/gpu.yaml --out runs/caller
[[ -e runs/caller-en/7_goodbye.wav ]] || "$venvs/tts/bin/python" -m bench.make_audio \
    --config configs/gpu.yaml --language English --out runs/caller-en
[[ -e runs/corpus/corpus.json ]] ||
    "$venvs/tts/bin/python" -m bench.make_corpus --config configs/gpu.yaml --out runs/corpus

# One ASR model on every runtime, and the model card's throughput claim.
compare() { # compare <environment> <entry> [options]
    local env=$1 name=$2
    shift 2
    if [[ -e $out/asr/$name.json ]]; then echo "have $name"; return; fi
    echo "$(date +%T) asr $name"
    "$venvs/$env/bin/python" -m bench.asr_compare "$name" --corpus runs/corpus \
        --hardware "$HARDWARE" --out "$out/asr" "$@" >"$work/asr_$name.log" 2>&1 ||
        { echo "FAILED: see $work/asr_$name.log" >&2; return 1; }
}
compare vllm vllm-gpu
compare vllm transformers-gpu
compare vllm transformers-cpu
compare main onnx-cpu
compare main onnx-int8-cpu
compare vllm vllm-gpu-128 --long

# Speech alone on the card: how many voices it can keep up with, then the model
# card's latency claim, with the smallest first chunk there is.
speed() { # speed <result> [options]
    local result=$1
    shift
    step "$out/$result" "$venvs/tts/bin/python" -m bench.tts_speed \
        --config configs/gpu.yaml --hardware "$HARDWARE" "$@"
}
speed tts_parallel.jsonl --parallel 1,2,4,8,16
speed tts_claim_1.7b.jsonl --parallel 1 --rounds 100 --first-chunk-frames 1
speed tts_claim_0.6b.jsonl --parallel 1 --rounds 100 --first-chunk-frames 1 \
    --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice@85e237c12c027371202489a0ec509ded67b5e4b5

# The whole application: the sweep, and the demo config with live transcripts.
load sweep configs/gpu-load.yaml 1,5,10,20,50,100
load scale_1 configs/gpu-scale-1.yaml 1,5,10,20,50,100
load scale_2 configs/gpu-scale-2.yaml 1,5,10,20,50,100
MIN_TURNS=400 load scale_auto configs/gpu-scale-auto.yaml 10

# How many sentences the speech model may make at once, against callers without gaps.
fine=2,3,4,5,6,8,10,15,20
at_once() { # at_once <number> [config]: the config with that limit, to stdout's file name
    local made=$work/at_once_$1_$(basename "${2:-configs/gpu-load.yaml}")
    sed "s/max_parallel: [0-9]*/max_parallel: $1/" "${2:-configs/gpu-load.yaml}" >"$made"
    grep -q "max_parallel: $1," "$made" && echo "$made"
}
for limit in 8 4 2 16; do load "parallel_$limit" "$(at_once "$limit")" "$fine"; done

# The same with a second card, to see whether sharing a card with the LLM causes the gaps.
# The README states the prediction. The limit is the best one from above.
if [[ $(nvidia-smi --list-gpus | wc -l) -ge 2 ]]; then
    few=1,2,3,5,10
    knee=${KNEE:?the best max_parallel from the parallel_* results}
    (export CUDA_VISIBLE_DEVICES=0 && load cards_1 "$(at_once "$knee")" "$few")
    load cards_apart "$(at_once "$knee" configs/gpu-cards-apart.yaml)" "$few"
    load cards_2 "$(at_once "$knee" configs/gpu-cards-2.yaml)" "$few"
    for setup in cards_1 cards_apart cards_2; do
        [[ -e $out/$setup/copies.csv ]] || "$venvs/main/bin/python" -m bench.speech_copies \
            --traces runs/traces --placement "$work/$setup.cards" "$out/$setup"
    done
    # The first run had a few short gaps with one caller. Do they come back?
    load cards_apart_again "$(at_once "$knee" configs/gpu-cards-apart.yaml)" 1
else
    echo "one card only: skipping cards_*"
fi

# One card again, with NVIDIA MPS: the models run at the same time instead of taking
# turns, and the LLM may use only part of the card. Does speech keep its deadline?
capped() { # capped <percent> <deployments...>: the config with that cap, to stdout's file name
    local made percent=$1
    made=$work/mps_$1_$2${3:-}.yaml
    cp "$(at_once 8)" "$made"
    shift
    for name; do
        sed -i "/^$name:/,/scaling:/s/scaling: {/scaling: { gpu_percent: $percent,/" "$made"
    done
    [[ $(grep -c "gpu_percent: $percent," "$made") -eq $# ]] && echo "$made"
}
mps() ( # mps <name> <config> [levels]
    export CUDA_VISIBLE_DEVICES=0
    load "$1" "$2" "${3:-2,3,5}"
    [[ -e $out/$1/llm.csv ]] || "$venvs/main/bin/python" -m bench.llm_speed \
        --traces runs/traces "$out/$1"
)
mps mps_off "$(at_once 8)"
if command -v nvidia-cuda-mps-control >/dev/null; then
    CUDA_VISIBLE_DEVICES=0 nvidia-cuda-mps-control -d
    mps mps_on "$(at_once 8)"
    mps mps_llm_50 "$(capped 50 llm)"
    mps mps_llm_25 "$(capped 25 llm)"
    echo quit | nvidia-cuda-mps-control

    # Does it hold on other cards? Every pair is one machine with and without the cap. The
    # published pairs each ran on a newly rented one, with PAIRS=1, PAIRS=2 and PAIRS=3.
    # The second pair starts with the cap, so that a drift over time cannot favour one side.
    pair_off() { mps "pair_$1_off" "$(at_once 8)" 3; }
    pair_50() {
        CUDA_VISIBLE_DEVICES=0 nvidia-cuda-mps-control -d
        mps "pair_$1_50" "$(capped 50 llm)" 3,4
        echo quit | nvidia-cuda-mps-control
    }
    for pair in ${PAIRS:-1 2 3}; do
        if [[ $pair = 2 ]]; then
            pair_50 2
            pair_off 2
        else
            pair_off "$pair"
            pair_50 "$pair"
        fi
        [[ -e $out/pair_${pair}_off/card.txt ]] ||
            nvidia-smi --id=0 --query-gpu=uuid,driver_version --format=csv,noheader \
                >"$out/pair_${pair}_off/card.txt"
    done
else
    echo "no NVIDIA MPS here: skipping mps_*"
fi

load demo configs/gpu.yaml 1
load demo_en configs/gpu.yaml 1 English runs/caller-en

# How fast the models stop when the caller interrupts.
if [[ -e $out/cancel.json ]]; then echo "have cancel.json"; else
    echo "$(date +%T) cancel.json"
    start_app configs/gpu.yaml
    "$venvs/main/bin/python" -m bench.cancel --hardware "$HARDWARE" --out "$out/cancel.json" \
        runs/caller/1_where.wav runs/caller/3_interrupt.wav
    stop_app
fi

"$venvs/main/bin/python" -m bench.report

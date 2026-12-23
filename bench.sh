#!/usr/bin/env bash
# bench.sh: serve one model with vLLM on THIS machine and measure it with 1, 10, 25, 50... users at once.
# Runs on a cloud GPU box, on WSL2 (Docker Desktop) or on a Linux workstation.
#
#   ./bench.sh --label "RTX 5090 on WSL" 1 10 25 50
#
# The user counts go at the end. See --help for the rest.
set -Eeuo pipefail

MODEL="meta-models/Muse-Glimmer-1.5-30B-NVFP4"
IMAGE="vllm/vllm-openai:muse-glimmer-15"
LABEL="" ; PRICE="" ; PROFILE="both" ; OUT="" ; GPUS="" ; MAX_MIN=120 ; FORCE=0 ; QUICK=0
MODEL_DIR="${HOME}/vllm-models"
MEM_UTIL="0.90" ; CTX=16384 ; PORT=8000 ; SERVE_ARGS=()
NAME="vllm-bench"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() { cat <<'H'
Usage: ./bench.sh [options] USERS [USERS ...]

  USERS                how many users at once, one run each: 1 10 25 50

Options
  --label TEXT         name shown on the results ("Lambda 1x A100 40GB")
  --profile P          chat, agent or both (default both)
                         chat : 1,000 tokens in, 250 out
                         agent: 8,000 tokens in (6,000 of them shared by all agents), 400 out
  --model REPO         Hugging Face model (default Muse Glimmer 1.5 30B, NVFP4 4-bit)
  --model-dir DIR      where the model is kept (default ~/vllm-models). Put this on
                       persistent storage to download it only once.
  --gpus N             GPUs to split the model across (default: all in the machine)
  --price X            dollars per hour, to work out cost per million tokens
  --max-minutes N      stop everything after N minutes (default 120)
  --quick              small, fast check that everything works (not for publishing)
  --serve-arg ARG      extra argument for "vllm serve" (repeat as needed)
  --image TAG          vLLM Docker image
  --out DIR            results folder (default ./results/<date>-<label>)
  --force              run even if the GPU memory is already in use
H
}
say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die()  { printf '\n\033[1;31mSTOP:\033[0m %s\n' "$*" >&2; exit 1; }
need() { [[ $# -ge 2 ]] || die "$1 needs a value"; }

USERS=()
while [[ $# -gt 0 ]]; do case "$1" in
  --label) need "$@"; LABEL="$2"; shift 2;;
  --profile) need "$@"; PROFILE="$2"; shift 2;;
  --model) need "$@"; MODEL="$2"; shift 2;;
  --model-dir) need "$@"; MODEL_DIR="$2"; shift 2;;
  --gpus) need "$@"; GPUS="$2"; shift 2;;
  --price) need "$@"; PRICE="$2"; shift 2;;
  --max-minutes) need "$@"; MAX_MIN="$2"; shift 2;;
  --serve-arg) need "$@"; SERVE_ARGS+=("$2"); shift 2;;
  --image) need "$@"; IMAGE="$2"; shift 2;;
  --out) need "$@"; OUT="$2"; shift 2;;
  --quick) QUICK=1; shift;;
  --force) FORCE=1; shift;;
  -h|--help) usage; exit 0;;
  -*) die "unknown option $1 (try --help)";;
  *) [[ "$1" =~ ^[1-9][0-9]*$ ]] || die "user count must be a whole number: $1"; USERS+=("$1"); shift;;
esac; done
[[ ${#USERS[@]} -gt 0 ]] || { usage; die "give at least one user count at the end, e.g. 1 10 25 50"; }
case "$PROFILE" in chat) PROFILES=(chat);; agent) PROFILES=(agent);; both) PROFILES=(chat agent);; *) die "--profile is chat, agent or both";; esac
[[ "$MAX_MIN" =~ ^[1-9][0-9]*$ ]] || die "--max-minutes must be a whole number"
[[ -z "$PRICE" || "$PRICE" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "--price must be a number like 1.99"
MAX_USERS=$(printf '%s\n' "${USERS[@]}" | sort -n | tail -1)

# ---------- 1. check the machine ----------
say "1/5 Checking the machine"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: no NVIDIA driver here."
command -v python3 >/dev/null || die "python3 not found."
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n 1p)   # not head: it closes the pipe early
GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n 1p)
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
GPUS="${GPUS:-$GPU_COUNT}"
[[ "$GPUS" =~ ^[1-9][0-9]*$ && "$GPUS" -le "$GPU_COUNT" ]] || die "--gpus $GPUS, but this machine has $GPU_COUNT"
WSL=0; grep -qi microsoft /proc/version 2>/dev/null && WSL=1
LABEL="${LABEL:-${GPUS}x ${GPU_NAME}}"
echo "GPU: ${GPU_COUNT}x ${GPU_NAME} | driver ${DRIVER} | using ${GPUS} | WSL: ${WSL}"
if [[ "$USED" -gt 4000 && $FORCE -eq 0 ]]; then
  die "${USED} MiB of GPU memory is already in use. Unload the model in LM Studio (or stop the other job), then try again. --force skips this check."
fi

if ! command -v docker >/dev/null; then
  [[ $WSL -eq 0 ]] || die "Docker isn't available in WSL. In Docker Desktop: Settings > Resources > WSL integration, turn on this distro."
  command -v apt-get >/dev/null || die "Install Docker and the NVIDIA Container Toolkit first."
  echo "Installing Docker and the NVIDIA Container Toolkit..."
  sudo apt-get update -qq && sudo apt-get install -y -qq docker.io nvidia-container-toolkit \
    || die "Could not install them. See docs.nvidia.com/datacenter/cloud-native/container-toolkit"
  sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
fi
DOCKER=(docker); docker info >/dev/null 2>&1 || DOCKER=(sudo docker)
"${DOCKER[@]}" info >/dev/null 2>&1 || die "Docker is installed but not running."

# The image is built for CUDA 13 (driver 580 or newer). Data center cards can use the
# compatibility libraries inside the image on older drivers; GeForce cards can't.
ENVS=()
if [[ "${DRIVER%%.*}" -lt 580 ]]; then
  [[ "$GPU_NAME" != *GeForce* ]] || die "Driver ${DRIVER} is too old for this image. Update to 580 or newer."
  echo "Driver older than 580: turning on vLLM's CUDA compatibility mode."
  ENVS+=(-e VLLM_ENABLE_CUDA_COMPATIBILITY=1)
fi
[[ -z "${HF_TOKEN:-}" ]] || ENVS+=(-e HF_TOKEN)     # by name only, so it isn't in the process list

mkdir -p "$MODEL_DIR" || die "Can't create the model folder $MODEL_DIR"
MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
SLUG=$(printf '%s' "$LABEL" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')
OUT="${OUT:-$HERE/results/$(date +%Y%m%d-%H%M)-$SLUG}"
mkdir -p "$OUT/raw"; OUT="$(cd "$OUT" && pwd)"

# ---------- always clean up ----------
SAMPLER="" ; TIMER="" ; MAIN=$$
cleanup() {
  local rc=$?; trap - EXIT; trap '' PIPE; set +e      # a closed pipe must not stop the cleanup
  [[ -z "$SAMPLER" ]] || kill "$SAMPLER" 2>/dev/null
  [[ -z "$TIMER" ]] || pkill -P "$TIMER" 2>/dev/null
  [[ -z "$TIMER" ]] || kill "$TIMER" 2>/dev/null
  "${DOCKER[@]}" logs "$NAME" > "$OUT/server.log" 2>&1
  "${DOCKER[@]}" rm -f "$NAME" >/dev/null 2>&1
  # files written by the container belong to root
  [[ -w "$OUT/raw" ]] && [[ -z "$(find "$OUT/raw" ! -user "$(id -u)" -print -quit)" ]] || sudo -n chown -R "$(id -u):$(id -g)" "$OUT" 2>/dev/null
  echo "Server stopped, GPU memory released."
  exit $rc
}
trap cleanup EXIT
trap 'echo "Stopping..."; exit 130' INT TERM
trap 'exit 141' PIPE
# Bash waits for the current command before it obeys a signal, so the timer also removes the container.
( sleep $((MAX_MIN * ${MINUTE:-60})); echo "Time limit of ${MAX_MIN} minutes reached."; kill -TERM "$MAIN"
  "${DOCKER[@]}" rm -f "$NAME" >/dev/null 2>&1 ) & TIMER=$!

# ---------- 2. software and model ----------
say "2/5 Getting vLLM (Docker image)"
"${DOCKER[@]}" pull -q "$IMAGE"
DIGEST=$("${DOCKER[@]}" image inspect --format '{{if .RepoDigests}}{{index .RepoDigests 0}}{{end}}' "$IMAGE")

say "3/5 Getting the model (skipped if it's already in $MODEL_DIR)"
T0=$(date +%s)
"${DOCKER[@]}" run --rm ${ENVS[@]+"${ENVS[@]}"} -v "$MODEL_DIR:/root/.cache/huggingface" --entrypoint python3 "$IMAGE" \
  -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$MODEL"
DL_SECONDS=$(( $(date +%s) - T0 )); echo "Model ready after ${DL_SECONDS}s."

# ---------- 3. start the server ----------
start_server() {
  "${DOCKER[@]}" rm -f "$NAME" >/dev/null 2>&1 || true
  "${DOCKER[@]}" run -d --name "$NAME" --gpus all --ipc=host -p "127.0.0.1:${PORT}:8000" \
    ${ENVS[@]+"${ENVS[@]}"} -e HF_HUB_OFFLINE=1 \
    -v "$MODEL_DIR:/root/.cache/huggingface" -v "$OUT/raw:/results" "$IMAGE" \
    "$MODEL" --served-model-name bench --tensor-parallel-size "$GPUS" \
    --max-model-len "$CTX" --max-num-seqs "$(( MAX_USERS > 64 ? MAX_USERS : 64 ))" \
    --gpu-memory-utilization "$MEM_UTIL" --limit-mm-per-prompt '{"image":0,"video":0}' \
    ${SERVE_ARGS[@]+"${SERVE_ARGS[@]}"} "$@" >/dev/null
  local t0; t0=$(date +%s)
  until curl -fsS -m 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if [[ "$("${DOCKER[@]}" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != true ]]; then
      "${DOCKER[@]}" logs --tail 40 "$NAME" >&2 || true; die "The vLLM server stopped while starting. The reason is in the lines above."
    fi
    [[ $(( $(date +%s) - t0 )) -lt 1800 ]] || die "The server wasn't ready after 30 minutes."
    sleep 5; printf '.'
  done
  LOAD_SECONDS=$(( $(date +%s) - t0 )); echo " ready after ${LOAD_SECONDS}s"
}
say "4/5 Starting the server"
start_server
# (Flag and log text checked in the vLLM source inside this image, 2026-12-23.)
# Cards older than Blackwell have no 4-bit float hardware. vLLM should pick its fast "Marlin"
# code for them; if it picked the very slow emulation instead, restart with Marlin forced.
if [[ "$("${DOCKER[@]}" logs "$NAME" 2>&1)" == *"unoptimized emulation"* ]]; then
  echo "vLLM chose the slow emulation path. Restarting with Marlin."
  start_server --linear-backend marlin
fi
"${DOCKER[@]}" logs "$NAME" > "$OUT/server.log" 2>&1   # summarize.py reads from it how the 4-bit math was done

# ---------- 4. measure ----------
say "5/5 Measuring"
for profile in "${PROFILES[@]}"; do
  if [[ $profile == chat ]]; then PREFIX=0; IN=1000; OUTLEN=250; else PREFIX=6000; IN=2000; OUTLEN=400; fi
  for u in "${USERS[@]}"; do
    n=$(( u * 4 )); (( n >= 8 )) || n=8
    if [[ $QUICK -eq 1 ]]; then n=$(( u > 2 ? u : 2 )); OUTLEN=64; fi
    f="${profile}-${u}"
    echo "--- $profile, $u at once ($n requests)"
    nvidia-smi --query-gpu=index,memory.used,temperature.gpu,power.draw,utilization.gpu \
      --format=csv,noheader,nounits -l 1 > "$OUT/raw/gpu-$f.csv" 2>/dev/null & SAMPLER=$!
    # A different seed for each run, or the prompts repeat and vLLM answers from its prefix cache.
    "${DOCKER[@]}" exec "$NAME" vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
      --endpoint /v1/completions --model "$MODEL" --served-model-name bench \
      --dataset-name random --random-prefix-len "$PREFIX" --random-input-len "$IN" --random-output-len "$OUTLEN" \
      --num-prompts "$n" --max-concurrency "$u" --num-warmups 2 --ignore-eos \
      --seed "$(( RANDOM * 32768 + RANDOM ))" --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
      --save-result --result-dir /results --result-filename "$f.json" --disable-tqdm > "$OUT/raw/$f.log" 2>&1 \
      || { tail -20 "$OUT/raw/$f.log" >&2; die "the $f run failed"; }
    kill "$SAMPLER" 2>/dev/null || true; wait "$SAMPLER" 2>/dev/null || true; SAMPLER=""
    # Rewritten after every step, so a run cut short still leaves usable results.
    python3 "$HERE/summarize.py" "$OUT" --label "$LABEL" --model "$MODEL" --image "${DIGEST:-$IMAGE}" \
      --gpu "$GPU_NAME" --gpus "$GPUS" --driver "$DRIVER" --wsl "$WSL" --price "${PRICE:-0}" --quick "$QUICK" \
      --load-seconds "$LOAD_SECONDS" --download-seconds "$DL_SECONDS"
  done
done
say "Done. Results: $OUT"
cat "$OUT/summary.md"

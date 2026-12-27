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
LABEL="" ; PRICE="" ; PROFILE="both" ; OUT="" ; GPUS="" ; COPIES=1 ; MAX_MIN=120 ; MAX_TEMP="" ; FORCE=0 ; QUICK=0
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
  --gpus N             GPUs to use (default: all in the machine). The model is split across them.
  --copies N           run N separate copies of the model and share the GPUs between them
                       (default 1). On 2 GPUs, --copies 2 puts a whole copy on each.
  --price X            dollars per hour, to work out cost per million tokens
  --max-minutes N      stop everything after N minutes (default 120)
  --max-temp C         stop after the first test if a card reached C degrees in it: a badly
                       cooled card slows itself down, and then the results say little (default: off)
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
  --copies) need "$@"; COPIES="$2"; shift 2;;
  --price) need "$@"; PRICE="$2"; shift 2;;
  --max-minutes) need "$@"; MAX_MIN="$2"; shift 2;;
  --max-temp) need "$@"; MAX_TEMP="$2"; shift 2;;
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
[[ -z "$MAX_TEMP" || "$MAX_TEMP" =~ ^[1-9][0-9]{1,2}$ ]] || die "--max-temp must be a whole number of degrees C, like 85"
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
[[ "$COPIES" =~ ^[1-9][0-9]*$ && "$COPIES" -le "$GPUS" && $((GPUS % COPIES)) -eq 0 ]] || die "--copies $COPIES doesn't fit: ${GPUS} GPU(s) can't be shared equally between that many copies."
PARALLEL=(--tensor-parallel-size "$((GPUS / COPIES))"); [[ "$COPIES" -eq 1 ]] || PARALLEL+=(--data-parallel-size "$COPIES")
WSL=0; grep -qi microsoft /proc/version 2>/dev/null && WSL=1
if [[ -z "$LABEL" ]]; then LABEL="${GPUS}x ${GPU_NAME}"; [[ "$COPIES" -eq 1 ]] || LABEL+=", ${COPIES} copies"; fi   # its own name, so it can't replace a split run
echo "GPU: ${GPU_COUNT}x ${GPU_NAME} | driver ${DRIVER} | using ${GPUS} | copies of the model: ${COPIES} | WSL: ${WSL}"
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

# ---------- Docker details, to explain a container that loses the GPU (only reads, changes nothing) ----------
BEGAN=$(date +%s)
docker_details() {
  echo "Cgroup driver and version: $("${DOCKER[@]}" info --format '{{.CgroupDriver}}, v{{.CgroupVersion}}' 2>&1)"
  echo "Docker: $("${DOCKER[@]}" version --format 'client {{.Client.Version}}, server {{.Server.Version}}' 2>&1)"
  echo "runc: $("${DOCKER[@]}" info --format '{{.RuncCommit.ID}}' 2>&1)"
  echo "NVIDIA Container Toolkit: $(if command -v nvidia-ctk >/dev/null; then nvidia-ctk --version 2>&1 | tr '\n' ' '; else echo "not installed here"; fi)"
}
systemd_reloads() {
  local log
  echo; echo "systemd reloads during the run:"
  if log=$(sudo -n journalctl --no-pager -o short-iso --since "@$BEGAN" _PID=1 2>/dev/null </dev/null) || log=$(journalctl --no-pager -o short-iso --since "@$BEGAN" _PID=1 2>/dev/null </dev/null); then
    grep -i 'reload' <<<"$log" || echo "none found (without sudo, some of the journal can be hidden)"
  else echo "the journal can't be read here"; fi
}
# Which cards these are, so the maker or the rental company can find a bad one. Only here: never in result.json, the summary or on the screen.
gpu_ids() {
  local ids
  echo; echo "GPU index, UUID, serial number, PCI address (don't publish):"
  if ids=$(nvidia-smi --query-gpu=index,uuid,serial,pci.bus_id --format=csv,noheader 2>/dev/null) && [[ -n "$ids" ]]; then echo "$ids"; else echo "nvidia-smi couldn't give them"; fi
}
{ docker_details; gpu_ids; } > "$OUT/docker.txt" || true

# ---------- always clean up ----------
SAMPLER="" ; TIMER="" ; MAIN=$$
cleanup() {
  local rc=$?; trap - EXIT; trap '' PIPE; set +e      # a closed pipe must not stop the cleanup
  [[ -z "$SAMPLER" ]] || kill "$SAMPLER" 2>/dev/null
  [[ -z "$TIMER" ]] || pkill -P "$TIMER" 2>/dev/null
  [[ -z "$TIMER" ]] || kill "$TIMER" 2>/dev/null
  "${DOCKER[@]}" logs "$NAME" > "$OUT/server.log" 2>&1
  "${DOCKER[@]}" rm -f "$NAME" >/dev/null 2>&1
  systemd_reloads >> "$OUT/docker.txt" 2>/dev/null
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
  "${DOCKER[@]}" rm -f "$NAME" "$NAME-cuda" >/dev/null 2>&1 ) & TIMER=$!

# ---------- 2. software and model ----------
say "2/5 Getting vLLM (Docker image)"
"${DOCKER[@]}" pull -q "$IMAGE"
DIGEST=$("${DOCKER[@]}" image inspect --format '{{if .RepoDigests}}{{index .RepoDigests 0}}{{end}}' "$IMAGE")

# On machines with linked cards, CUDA answers 802 ("system not yet initialized") until NVIDIA's Fabric Manager is ready.
# Asks the driver itself, so the CUDA version in the image doesn't matter. Only reads, changes nothing on the machine.
cuda_code() {
  # The first timeout runs in the container and ends a stuck check. The outer one is for Docker itself. KILL, because TERM can be ignored.
  timeout -s KILL "${CUDA_TRY:-90}" "${DOCKER[@]}" run --rm --name "$NAME-cuda" --gpus all --entrypoint timeout "$IMAGE" -s KILL 60 \
    python3 -c 'import ctypes; print(ctypes.CDLL("libcuda.so.1").cuInit(0))' 2>/dev/null | tail -n 1
  "${DOCKER[@]}" rm -f "$NAME-cuda" >/dev/null 2>&1 || true
}
fabric_details() {
  echo; echo "CUDA answered 802 (system not yet initialized). $1:"
  systemctl status nvidia-fabricmanager --no-pager -l 2>&1 | tail -n 25
  nvidia-smi -q 2>/dev/null | grep -i -A 3 'fabric' || echo "nvidia-smi says nothing about the fabric"
}
WAIT_FROM=$(date +%s); WAITED=0
while CODE=$(cuda_code) || true; [[ "$CODE" == 802 ]]; do
  if [[ $WAITED -eq 0 ]]; then
    fabric_details "NVIDIA Fabric Manager at the first try" >> "$OUT/docker.txt" || true
    echo "CUDA isn't ready on this machine yet (error 802). Trying for up to ${CUDA_WAIT:-180} seconds."; WAITED=1
  fi
  if [[ $(( $(date +%s) - WAIT_FROM )) -ge ${CUDA_WAIT:-180} ]]; then
    fabric_details "NVIDIA Fabric Manager at the last try" >> "$OUT/docker.txt" || true
    die "CUDA doesn't work on this machine (error 802, system not yet initialized). That is a problem with the machine, usually NVIDIA's Fabric Manager, not with vLLM or the model. Details: docker.txt in the results folder."
  fi
  sleep 10; printf '.'
done
if [[ -z "$CODE" ]]; then echo "Could not check CUDA first (no answer). Carrying on." | tee -a "$OUT/docker.txt"
elif [[ "$CODE" != 0 ]]; then echo "CUDA answered error $CODE in the first check. Carrying on." | tee -a "$OUT/docker.txt"
elif [[ $WAITED -eq 1 ]]; then echo " CUDA is ready after $(( $(date +%s) - WAIT_FROM ))s." | tee -a "$OUT/docker.txt"; fi

say "3/5 Getting the model (skipped if it's already in $MODEL_DIR)"
T0=$(date +%s)
"${DOCKER[@]}" run --rm ${ENVS[@]+"${ENVS[@]}"} -v "$MODEL_DIR:/root/.cache/huggingface" --entrypoint python3 "$IMAGE" \
  -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))' "$MODEL"
DL_SECONDS=$(( $(date +%s) - T0 )); echo "Model ready after ${DL_SECONDS}s."

# ---------- 3. start the server ----------
RETRIES=0
# The container can lose sight of the GPU while vLLM starts, for example when systemd reloads on the host.
# Only a new container gets it back.
gpu_lost() { grep -qi 'initialize NVML' "$1"; }
show_error() {   # the first real error, which is usually far above the last lines
  local first; echo; echo "Last lines of the server log:"; tail -n 12 "$1" | cut -c1-300
  first=$(grep -m1 -nE '(^|\] ?|\) ?)[A-Za-z_.]*(Error|Exception): ' "$1") || first=$(grep -m1 -nE 'ERROR|rror:' "$1") || first="none found"
  printf '\n\033[1mFirst error in the server log (line number first):\033[0m\n%s\n' "$(cut -c1-600 <<<"$first")"
  if gpu_lost "$1"; then printf 'Before or around it, the container lost sight of the GPU:\n%s\n' "$(grep -m1 -ni 'initialize NVML' "$1" | cut -c1-300)"; fi
}
start_server() {
  local rc=0
  launch_server "$@" || rc=$?
  if [[ $rc -eq 3 && $RETRIES -eq 0 ]]; then
    RETRIES=1; cp "$OUT/server.log" "$OUT/server-attempt-1.log"
    echo "The container lost sight of the GPU while starting. Trying once more with a new container."
    rc=0; launch_server "$@" || rc=$?
  fi
  [[ $rc -ne 0 ]] || return 0
  show_error "$OUT/server.log"
  [[ $rc -ne 3 ]] || die "The container lost sight of the GPU again, also with a new container. This is a problem between Docker and the GPU driver on this machine, not the model. Details: docker.txt and server.log in the results folder."
  die "The vLLM server stopped while starting. The first error is just above, the whole log is server.log in the results folder."
}
launch_server() {   # returns 3 when the server died after losing the GPU, 1 when it died of something else
  "${DOCKER[@]}" rm -f "$NAME" >/dev/null 2>&1 || true
  "${DOCKER[@]}" run -d --name "$NAME" --gpus all --ipc=host -p "127.0.0.1:${PORT}:8000" \
    ${ENVS[@]+"${ENVS[@]}"} -e HF_HUB_OFFLINE=1 \
    -v "$MODEL_DIR:/root/.cache/huggingface" -v "$OUT/raw:/results" "$IMAGE" \
    "$MODEL" --served-model-name bench "${PARALLEL[@]}" \
    --max-model-len "$CTX" --max-num-seqs "$(( MAX_USERS > 64 ? MAX_USERS : 64 ))" \
    --gpu-memory-utilization "$MEM_UTIL" --limit-mm-per-prompt '{"image":0,"video":0}' \
    ${SERVE_ARGS[@]+"${SERVE_ARGS[@]}"} "$@" >/dev/null 2> "$OUT/server.log" || { cat "$OUT/server.log" >&2; return 1; }
  local t0; t0=$(date +%s)
  until curl -fsS -m 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if [[ "$("${DOCKER[@]}" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != true ]]; then
      echo; "${DOCKER[@]}" logs "$NAME" > "$OUT/server.log" 2>&1 || true
      if gpu_lost "$OUT/server.log"; then return 3; fi
      return 1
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
# With several copies, vLLM counts the finished requests of each one. The count before and after a test shows how they were shared.
counters() {   # only a complete answer gets the real file name
  [[ "$COPIES" -gt 1 ]] || return 0
  if curl -fsS -m 10 "http://127.0.0.1:${PORT}/metrics" > "$OUT/raw/$1.part" 2>/dev/null; then mv "$OUT/raw/$1.part" "$OUT/raw/$1.txt"
  else rm -f "$OUT/raw/$1.part"; echo "Could not read the counters of each copy ($1)."; fi
}
# The card's own reasons for running slower (heat, power and so on), if this driver can tell. An unknown field would cost us all the others.
FIELDS=index,memory.used,temperature.gpu,power.draw,utilization.gpu
for reasons in clocks.sm,clocks_throttle_reasons.active clocks.sm,clocks_event_reasons.active; do     # the old name and the new one
  if [[ "$(nvidia-smi --query-gpu=$reasons --format=csv,noheader,nounits 2>/dev/null)" == *", 0x"* ]]; then FIELDS+=",$reasons"; break; fi
done
[[ "$FIELDS" == *reasons* ]] || echo "This driver can't tell whether a card is slowed by heat, so the results won't say."
FIRST=1
too_hot() {   # stops only after the first test. Later it warns, because then most of the run is already paid for.
  local hot
  [[ -n "$MAX_TEMP" ]] || return 0
  hot=$(awk -F', *' -v n="$GPUS" 'NF>=5 && $1+0<n && $3 ~ /^[0-9]+$/ && $3+0>m {m=$3+0; c=$1} END {if (m) print m, c}' "$1")
  [[ -n "$hot" ]] || { echo "Could not read the cards' temperature, so there is no heat check for this test."; FIRST=0; return 0; }
  if [[ $FIRST -eq 0 ]]; then
    [[ "${hot% *}" -lt "$MAX_TEMP" ]] || echo "WARNING: card ${hot#* } reached ${hot% *} C in this test (the limit is ${MAX_TEMP} C). It may be slowing itself down."
    return 0
  fi
  [[ "${hot% *}" -lt "$MAX_TEMP" ]] || die "Card ${hot#* } reached ${hot% *} C in the first test (the limit is ${MAX_TEMP} C). It is probably badly cooled and slows itself down, so this machine can't give a fair result. The measurements so far are in raw/ in the results folder."
  echo "Heat check: the hottest card reached ${hot% *} C, below ${MAX_TEMP} C."; FIRST=0
}
for profile in "${PROFILES[@]}"; do
  if [[ $profile == chat ]]; then PREFIX=0; IN=1000; OUTLEN=250; else PREFIX=6000; IN=2000; OUTLEN=400; fi
  for u in "${USERS[@]}"; do
    n=$(( u * 4 )); (( n >= 8 )) || n=8
    if [[ $QUICK -eq 1 ]]; then n=$(( u > 2 ? u : 2 )); OUTLEN=64; fi
    f="${profile}-${u}"
    echo "--- $profile, $u at once ($n requests)"
    nvidia-smi --query-gpu="$FIELDS" \
      --format=csv,noheader,nounits -l 1 > "$OUT/raw/gpu-$f.csv" 2>/dev/null & SAMPLER=$!
    counters "before-$f"
    # A different seed for each run, or the prompts repeat and vLLM answers from its prefix cache.
    "${DOCKER[@]}" exec "$NAME" vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
      --endpoint /v1/completions --model "$MODEL" --served-model-name bench \
      --dataset-name random --random-prefix-len "$PREFIX" --random-input-len "$IN" --random-output-len "$OUTLEN" \
      --num-prompts "$n" --max-concurrency "$u" --num-warmups 2 --ignore-eos \
      --seed "$(( RANDOM * 32768 + RANDOM ))" --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
      --save-result --result-dir /results --result-filename "$f.json" --disable-tqdm > "$OUT/raw/$f.log" 2>&1 \
      || { tail -20 "$OUT/raw/$f.log" >&2; die "the $f run failed"; }
    kill "$SAMPLER" 2>/dev/null || true; wait "$SAMPLER" 2>/dev/null || true; SAMPLER=""
    counters "after-$f"
    too_hot "$OUT/raw/gpu-$f.csv"
    # Rewritten after every step, so a run cut short still leaves usable results.
    python3 "$HERE/summarize.py" "$OUT" --label "$LABEL" --model "$MODEL" --image "${DIGEST:-$IMAGE}" \
      --gpu "$GPU_NAME" --gpus "$GPUS" --copies "$COPIES" --driver "$DRIVER" --wsl "$WSL" --price "${PRICE:-0}" --quick "$QUICK" --retries "$RETRIES" --max-temp "${MAX_TEMP:-0}" \
      --load-seconds "$LOAD_SECONDS" --download-seconds "$DL_SECONDS"
  done
done
say "Done. Results: $OUT"
cat "$OUT/summary.md"

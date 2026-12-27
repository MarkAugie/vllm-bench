#!/usr/bin/env bash
# lambda.sh: rent a Lambda Cloud GPU, run bench.sh on it, copy the results home, terminate it.
# Runs on YOUR computer. The API key never goes to the rented machine.
#
#   ./lambda.sh list
#   ./lambda.sh run --type gpu_1x_a100_sxm4 1 10 25 50
set -Eeuo pipefail
API="${LAMBDA_API:-https://cloud.lambda.com/api/v1}"
KEYFILE="${LAMBDA_KEY_FILE:-$HOME/.config/vllm-bench/lambda.key}"
STATE="$HOME/.local/state/vllm-bench"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLL="${POLL_SECONDS:-10}"
SEARCH="${SEARCH_SECONDS:-120}"   # how long to look for a machine that should be on the account
SSH_GAP="${SSH_GAP:-5}"           # seconds between the checks that a new machine keeps answering
SSH_RETRY="${SSH_RETRY:-180}"     # how long to retry a step when the connection fails
CONSOLE="https://cloud.lambda.ai/instances"

usage() { cat <<'H'
Usage:
  ./lambda.sh list                      GPUs available right now, with prices
  ./lambda.sh status                    what is running on your account (it is billing)
  ./lambda.sh terminate ID              stop one
  ./lambda.sh run [options] USERS...    the whole job: rent, measure, copy home, terminate

Options for run
  --type NAME          instance type (default gpu_1x_a100_sxm4), see "list"
  --region NAME        default: a California region if it has one free, else any
  --filesystem NAME    Lambda filesystem that keeps the model between runs (sets the region)
  --ssh-key NAME       name of your SSH key in the Lambda console (only if you have several)
  --identity FILE      your private key file (default: whatever ssh normally uses)
  --max-minutes N      terminate no matter what after N minutes (default 120)
  Anything else (--profile, --quick, --label, --model, --serve-arg ...) goes to bench.sh.

API key: put it in ~/.config/vllm-bench/lambda.key (chmod 600) or in LAMBDA_API_KEY.
H
}
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mSTOP:\033[0m %s\n' "$*" >&2; exit 1; }
for c in curl jq ssh scp; do command -v $c >/dev/null || die "$c is missing: sudo apt install curl jq openssh-client"; done

KEY="${LAMBDA_API_KEY:-}"; unset LAMBDA_API_KEY   # so ssh, scp and the rest never get it
load_key() {
  [[ -n "$KEY" ]] || { [[ -r "$KEYFILE" ]] && KEY="$(tr -d '[:space:]' < "$KEYFILE")"; } || true
  [[ -n "$KEY" ]] || die "No API key. Make one in the Lambda console (API keys), then save it in $KEYFILE"
}
# api METHOD PATH [JSON]: prints the body. The key goes in through a pipe, so "ps" can't show it.
# Returns 4 when Lambda clearly said no (HTTP 4xx), 1 when the outcome is unknown.
api() {
  local method=$1 path=$2 body=${3:-} out code
  for _ in 1 2 3; do
    out=$(curl -sS -m 60 -X "$method" -w $'\n%{http_code}' -K <(printf 'header = "Authorization: Bearer %s"\n' "$KEY") \
          -H 'Content-Type: application/json' ${body:+-d "$body"} "$API$path") || out=$'\n000'
    code=${out##*$'\n'}; out=${out%$'\n'*}
    [[ $code == 200 ]] && { printf '%s' "$out"; return 0; }
    # never repeat a launch that may have worked
    if [[ $path != */launch && ( $code == 429 || $code == 5* || $code == 000 ) ]]; then sleep 3; continue; fi
    break
  done
  echo "Lambda API: HTTP $code $(jq -r '.error.message // empty' <<<"$out" 2>/dev/null)" >&2
  if [[ $code == 4?? && $code != 408 ]]; then return 4; fi
  return 1
}
valid_id() { [[ "$1" =~ ^[A-Za-z0-9_-]+$ && "$1" != null ]]; }
# status_of ID: its status, or "absent". Fails when the list itself can't be read.
status_of() { api GET /instances 2>/dev/null | jq -er --arg i "$1" 'if (.data|type)=="array" then ([.data[]|select(.id==$i)|.status][0] // "absent") else empty end' 2>/dev/null; }
# id_by_name NAME: the ID, or nothing. Fails when the list itself can't be read.
id_by_name() { api GET /instances 2>/dev/null | jq -er --arg n "$1" 'if (.data|type)=="array" then ([.data[]|select(.name==$n)|.id|strings][0] // "absent") else empty end' 2>/dev/null; }
SEEN_ID=""      # an ID that Lambda itself has shown on this account
ENDED_ID=""     # an ID whose terminate call Lambda answered with 200
# terminate ID: 0 = it was on the account and is now terminating or gone. 1 = not proven. 2 = never seen, so nothing is proven.
# Missing from the list counts as gone only after a terminate call that Lambda accepted.
terminate() {
  local id=$1 st out end
  valid_id "$id" || return 2
  end=$(( $(date +%s) + SEARCH ))
  while :; do
    st=$(status_of "$id") || st=""
    [[ -z "$st" || "$st" == absent ]] || SEEN_ID=$id
    if out=$(api POST /instance-operations/terminate "$(jq -nc --arg i "$id" '{instance_ids:[$i]}')" 2>/dev/null); then ENDED_ID=$id; else out=""; fi
    if jq -e --arg i "$id" 'any(.data.terminated_instances[]?; .id==$i)' <<<"$out" >/dev/null 2>&1; then SEEN_ID=$id; fi
    sleep 2
    st=$(status_of "$id") || st=""
    case "$st" in
      terminating|terminated) SEEN_ID=$id; return 0;;
      absent) [[ "$SEEN_ID" != "$id" || "$ENDED_ID" != "$id" ]] || return 0;;
      "") ;;
      *) SEEN_ID=$id;;
    esac
    [[ $(date +%s) -lt $end ]] || break
    sleep "$POLL"
  done
  [[ "$SEEN_ID" == "$id" ]] && return 1
  return 2
}
# find_machine NAME: look for it for a while, because a new machine can be slow to appear.
# Sets FOUND. Returns 0 = found, 1 = the list was readable and it never showed up, 2 = can't tell.
find_machine() {
  local got end readable=0
  FOUND=""; end=$(( $(date +%s) + SEARCH ))
  while :; do
    if got=$(id_by_name "$1"); then
      readable=1
      if valid_id "$got" && [[ "$got" != absent ]]; then FOUND=$got; SEEN_ID=$got; return 0; fi
    else readable=0; fi
    [[ $(date +%s) -lt $end ]] || break
    sleep "$POLL"
  done
  [[ $readable == 1 ]] && return 1
  return 2
}

CMD="${1:-}"; [[ $# -eq 0 ]] || shift
case "$CMD" in
  list) load_key; api GET /instance-types | jq -r '.data | to_entries | map(.value) | sort_by(.instance_type.price_cents_per_hour)[]
          | [.instance_type.name, "$\(.instance_type.price_cents_per_hour/100)/h", (.regions_with_capacity_available|map(.name)|join(" ")|if .=="" then "(none free)" else . end)] | @tsv' | column -t -s $'\t'; exit;;
  status) load_key; api GET /instances | jq -r 'if (.data|length)==0 then "Nothing is running." else .data[]|[.id,.name//"-",.instance_type.name,.status,.ip//"-"]|@tsv end'; exit;;
  terminate) load_key; [[ -n "${1:-}" ]] || die "which one? see ./lambda.sh status"; if terminate "$1"; then echo "Terminated."; else die "Not confirmed: $1 is still there, or was never seen on this account. Check $CONSOLE"; fi; exit;;
  _watchdog) # second line of defence: separate process, ends the machine even if the main script dies.
    # It starts before the launch, so it knows the machine by its unique name.
    # It tries every minute until Lambda confirms, for up to a day. It gives up early only if the list
    # can be read and the machine has been missing from it for 10 minutes in a row.
    KEY="$(cat)"; sleep "$2"
    note() { echo "$(date '+%F %T') watchdog: $*"; }
    EVERY="${WATCH_EVERY:-60}" MISSING_FOR="${WATCH_MISSING:-600}" GIVE_UP=$(( $(date +%s) + ${WATCH_FOR:-86400} ))
    SEARCH=0 LAST="" MISSING_SINCE=""      # SEARCH=0: terminate makes one try, the loop is here
    while [[ $(date +%s) -lt $GIVE_UP ]]; do
      if ! GOT=$(id_by_name "$1"); then note "couldn't read the list, trying again"; MISSING_SINCE=""
      elif valid_id "$GOT" && [[ "$GOT" != absent ]]; then
        LAST=$GOT SEEN_ID=$GOT MISSING_SINCE=""
        if terminate "$GOT"; then note "$1 ($GOT) terminated"; exit 0; fi
        note "$1 ($GOT) not confirmed as terminated, trying again"
      elif [[ -n "$LAST" && "$ENDED_ID" == "$LAST" ]]; then note "$1 ($LAST) terminated"; exit 0
      else
        MISSING_SINCE="${MISSING_SINCE:-$(date +%s)}"
        if [[ $(( $(date +%s) - MISSING_SINCE )) -ge $MISSING_FOR ]]; then note "no machine called $1 on the account for $MISSING_FOR seconds, stopping"; exit 0; fi
        note "no machine called $1 in the list, looking again"
      fi
      sleep "$EVERY"
    done
    note "gave up. $1 may still be billing: $CONSOLE"; exit 1;;
  run) ;;
  -h|--help|"") usage; exit;;
  *) usage; die "unknown command $CMD";;
esac

TYPE=gpu_1x_a100_sxm4 REGION="" FS="" SSHKEY="" IDENT="" MAX_MIN=120 LABEL="" PASS=() COPIES="" GPUS=""
while [[ $# -gt 0 ]]; do case "$1" in
  --type) TYPE="${2:?}"; shift 2;; --region) REGION="${2:?}"; shift 2;;
  --filesystem) FS="${2:?}"; shift 2;; --ssh-key) SSHKEY="${2:?}"; shift 2;;
  --identity) IDENT="${2:?}"; shift 2;; --max-minutes) MAX_MIN="${2:?}"; shift 2;;
  --label) LABEL="${2:?}"; shift 2;; --price|--out|--model-dir) die "$1 is set by this script";;
  *) PASS+=("$1"); shift;;
esac; done
[[ "$MAX_MIN" =~ ^[1-9][0-9]*$ ]] || die "--max-minutes must be a whole number"
[[ ${#PASS[@]} -gt 0 && "${PASS[-1]}" =~ ^[1-9][0-9]*$ ]] || die "end the command with the user counts, e.g. 1 10 25 50"
# These would only be refused on the rented machine, after paying for its start.
if [[ ${#PASS[@]} -ge 2 ]]; then case "${PASS[-2]}" in   # that last number belongs to the option, so the user counts are missing
  --gpus|--copies|--max-temp|--profile|--model|--serve-arg|--image) die "end the command with the user counts, e.g. 1 10 25 50";;
esac; fi
for i in "${!PASS[@]}"; do case "${PASS[i]}" in
  --copies) COPIES="${PASS[i+1]:-}"; [[ "$COPIES" =~ ^[1-9][0-9]*$ ]] || die "--copies must be a whole number";;
  --gpus) GPUS="${PASS[i+1]:-}"; [[ "$GPUS" =~ ^[1-9][0-9]*$ ]] || die "--gpus must be a whole number";;
  --max-temp) [[ "${PASS[i+1]:-}" =~ ^[1-9][0-9]{1,2}$ ]] || die "--max-temp must be a whole number of degrees C, like 85";;
esac; done
[[ -t 0 || "${ASSUME_YES:-}" == 1 ]] || die "Run this in a terminal: it asks before it spends money."
load_key

say "1/6 Finding a machine"
INFO=$(api GET /instance-types | jq -ec --arg t "$TYPE" '.data[$t]') || die "Lambda has no instance type $TYPE. Try ./lambda.sh list"
CENTS=$(jq -r .instance_type.price_cents_per_hour <<<"$INFO"); PRICE=$(jq -n "$CENTS/100")
HAS=$(jq -r '.instance_type.specs.gpus // empty' <<<"$INFO")      # not told? then bench.sh checks it on the machine
if [[ "$HAS" =~ ^[1-9][0-9]*$ ]]; then
  [[ "${GPUS:-1}" -le "$HAS" ]] || die "--gpus $GPUS, but $TYPE has $HAS. Nothing rented."
  [[ $(( ${GPUS:-$HAS} % ${COPIES:-1} )) -eq 0 ]] || die "--copies $COPIES doesn't fit: ${GPUS:-$HAS} GPU(s) can't be shared equally between that many copies. Nothing rented."
fi
if [[ -n "$FS" ]]; then
  FSR=$( (api GET /filesystems 2>/dev/null || api GET /file-systems) | jq -er --arg n "$FS" '[.data[]|select(.name==$n)|.region.name][0] // empty') || die "No filesystem named $FS"
  [[ -z "$REGION" || "$REGION" == "$FSR" ]] || die "Filesystem $FS is in $FSR, so the machine must be there too."
  REGION=$FSR
fi
FREE=$(jq -r '.regions_with_capacity_available[]|[.name,.description]|@tsv' <<<"$INFO")
[[ -n "$FREE" ]] || die "No $TYPE is free anywhere right now. Try ./lambda.sh list"
if [[ -n "$REGION" ]]; then [[ $'\n'"$(cut -f1 <<<"$FREE")"$'\n' == *$'\n'"$REGION"$'\n'* ]] || die "No $TYPE free in $REGION. Free now: $(cut -f1 <<<"$FREE" | xargs)"
else REGION=$(grep -i california <<<"$FREE" || true); REGION="${REGION:-$FREE}"; REGION="${REGION%%$'\n'*}"; REGION="${REGION%%$'\t'*}"; fi
if [[ -z "$SSHKEY" ]]; then
  KEYS=$(api GET /ssh-keys | jq -r '.data[].name'); [[ $(grep -c . <<<"$KEYS") -eq 1 ]] || die "Say which SSH key with --ssh-key. You have: $(xargs <<<"$KEYS")"
  SSHKEY=$KEYS
fi
if [[ -z "$LABEL" ]]; then
  LABEL="Lambda $(jq -r '.instance_type.description // .instance_type.name' <<<"$INFO")"
  [[ "${COPIES:-1}" == 1 ]] || LABEL+=", ${COPIES} copies"   # its own name, so it can't replace a split run
fi
printf '%s in %s at $%s/hour.  Most this can cost (%s minutes): $%s plus tax\n' "$TYPE" "$REGION" "$PRICE" "$MAX_MIN" "$(jq -n "($CENTS*$MAX_MIN/60|ceil)/100")"
if [[ "${ASSUME_YES:-}" != 1 ]]; then read -rp "Type yes to rent it: " a; [[ "$a" == yes ]] || die "Nothing rented."; fi

STAMP=$(date +%Y%m%d-%H%M%S); NAME="vllm-bench-$STAMP"; ID="" IP="" DOG="" LAUNCHED=0 REFUSED=0
mkdir -p "$STATE"; chmod 700 "$STATE"
SLUG=$(printf '%s' "$LABEL" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')
OUT="$HERE/results/$STAMP-$SLUG"
SSHO=(-o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$STATE/hosts-$STAMP" -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o BatchMode=yes)
[[ -z "$IDENT" ]] || SSHO+=(-i "$IDENT" -o IdentitiesOnly=yes)
rsh() { ssh "${SSHO[@]}" "ubuntu@$IP" "$@" </dev/null; }
fetch() { mkdir -p "$OUT"; scp -q -r "${SSHO[@]}" "ubuntu@$IP:vllm-bench/out/." "$OUT/" </dev/null; }

stop_watchdog() { [[ -z "$DOG" ]] || { pkill -P "$DOG"; kill "$DOG"; } 2>/dev/null; DOG=""; }
warn_billing() {   # the watchdog is left running on purpose
  printf '\n\033[1;31mCOULD NOT CONFIRM IT STOPPED. %s It may still be billing.\nLook for %s and terminate it by hand: %s\033[0m\n' "$1" "$NAME" "$CONSOLE"
  [[ -z "$DOG" ]] || echo "The separate timer keeps running. From 5 minutes after the time limit it tries every minute. Its log: $STATE/watchdog-$STAMP.log"
}
finish() {
  local rc=$? found; trap - EXIT; trap '' INT TERM HUP PIPE; set +e
  # Nobody reading our output any more (a closed pipe)? Clean up all the same, and keep the ending in a file.
  if ! printf '\n' 2>/dev/null; then
    echo "Output closed. Cleaning up; the ending is in $STATE/ending-$STAMP.log" 2>/dev/null >&2
    exec > "$STATE/ending-$STAMP.log" 2>&1; [[ $rc -ne 0 ]] || rc=1
  fi
  if [[ $LAUNCHED -eq 1 && -z "$ID" ]]; then
    echo "No usable answer to the launch. Looking for $NAME on the account for up to $SEARCH seconds..."
    find_machine "$NAME"; found=$?
    if [[ $found -eq 0 ]]; then ID=$FOUND; echo "Found it: $ID"
    elif [[ $found -eq 1 && $REFUSED -eq 1 ]]; then echo "Lambda refused the launch and no such machine appeared. Nothing was rented."; stop_watchdog
    else warn_billing "The launch answer was lost or unclear, and the machine hasn't shown up."; fi
    [[ $rc -ne 0 ]] || rc=1
  elif [[ $LAUNCHED -eq 0 ]]; then stop_watchdog; fi
  if [[ -n "$ID" ]]; then
    if [[ -n "$IP" && ! -s "$OUT/result.json" ]]; then for _ in 1 2 3; do fetch 2>/dev/null && break; sleep "$POLL"; done; fi
    say "6/6 Terminating $ID"
    if terminate "$ID"; then
      echo "Terminated. Billing has stopped."; stop_watchdog
    else warn_billing "Machine $ID."; rc=1; fi
  fi
  if [[ -s "$OUT/result.json" ]]; then echo "Results: $OUT"; cat "$OUT/summary.md"; elif [[ -s "$OUT/docker.txt" ]]; then echo "No result.json. What was saved (raw files, logs, docker.txt): $OUT"; [[ $rc -ne 0 ]] || rc=1
  else echo "No results came back."; [[ $rc -ne 0 ]] || rc=1; fi
  exit $rc
}
trap finish EXIT
trap 'echo; echo "Stopping early..."; exit 130' INT TERM HUP
trap 'exit 141' PIPE

say "2/6 Renting it"
# The timer starts first, so no machine can exist without it.
START=$(date +%s); DEADLINE=$(( START + MAX_MIN * 60 ))
nohup setsid "$HERE/lambda.sh" _watchdog "$NAME" "$(( MAX_MIN * 60 + 300 ))" < <(printf %s "$KEY") > "$STATE/watchdog-$STAMP.log" 2>&1 & DOG=$!
sleep 0.3; kill -0 "$DOG" 2>/dev/null || die "The safety timer didn't start, so nothing was rented. See $STATE/watchdog-$STAMP.log"
LAUNCHED=1 LRC=0
ANSWER=$(api POST /instance-operations/launch "$(jq -nc --arg r "$REGION" --arg t "$TYPE" --arg k "$SSHKEY" --arg n "$NAME" --arg f "$FS" \
  '{region_name:$r,instance_type_name:$t,ssh_key_names:[$k],name:$n,quantity:1,file_system_names:(if $f=="" then [] else [$f] end)}')") || LRC=$?
[[ $LRC -ne 4 ]] || REFUSED=1
NEW_ID=$(jq -r '.data.instance_ids[0] | strings' <<<"$ANSWER" 2>/dev/null) || NEW_ID=""
valid_id "$NEW_ID" || die "The launch failed, or its answer had no usable machine ID."
ID=$NEW_ID
echo "Instance $ID. A separate timer will also terminate it, 5 minutes after the limit."

say "3/6 Waiting for it to start (usually 3 to 15 minutes)"
until [[ -n "$IP" ]] && rsh true 2>/dev/null; do
  [[ $(date +%s) -lt $DEADLINE ]] || die "It never became reachable by SSH."
  sleep "$POLL"; printf '.'
  INFO=$(api GET "/instances/$ID" 2>/dev/null) || INFO=""
  [[ "$(jq -r '.data.id // empty' <<<"$INFO" 2>/dev/null)" != "$ID" ]] || SEEN_ID=$ID
  IP=$(jq -r 'select(.data.status=="active")|.data.ip // empty' <<<"$INFO" 2>/dev/null) || IP=""
done; echo " $IP"
# A new machine can answer once and then drop connections while it finishes starting.
# Go on only after 3 more answers in a row.
STEADY=0 TOLD=0
while [[ $STEADY -lt 3 ]]; do
  [[ $(date +%s) -lt $DEADLINE ]] || die "It answered once, but SSH never became steady."
  sleep "$SSH_GAP"
  if rsh true 2>/dev/null; then STEADY=$((STEADY + 1)); else
    STEADY=0; [[ $TOLD -eq 1 ]] || printf "It stopped answering. Waiting until it's steady."; TOLD=1; printf '.'
  fi
done
[[ $TOLD -eq 0 ]] || echo
# patiently WHAT COMMAND...: repeat a step that is safe to repeat, for up to SSH_RETRY seconds, never past the time limit.
patiently() {
  local what=$1 end; shift
  end=$(( $(date +%s) + SSH_RETRY )); [[ $end -le $DEADLINE ]] || end=$DEADLINE
  until "$@"; do
    [[ $(date +%s) -lt $end ]] || die "Gave up: $what kept failing."
    echo "Failed: $what. Trying again."; sleep "$POLL"
  done
}

# On the RENTED machine only, over ssh. A systemd reload there can cut a running container off from the GPU.
# NVIDIA's documented workaround: let Docker manage cgroups itself.
# docs.nvidia.com/datacenter/cloud-native/container-toolkit (Troubleshooting)
# This is here and not in bench.sh, so that bench.sh can never do this on somebody's own computer.
prevent_gpu_loss() {
  ssh "${SSHO[@]}" "ubuntu@$IP" bash -s <<'REMOTE'
main() {
  F="${DOCKER_DAEMON_JSON:-/etc/docker/daemon.json}"     # the variable is only for the tests
  if [ -z "${DOCKER_DAEMON_JSON:-}" ] && grep -qi microsoft /proc/version; then echo "This is WSL, not a rented machine."; return 1; fi
  command -v docker >/dev/null || { echo "Docker isn't installed yet."; return 1; }
  # After a lost connection, the first try may still be busy here (two restarts of 120 s at most). One at a time.
  if command -v flock >/dev/null; then
    exec 9>"${DOCKER_LOCK:-/tmp/vllm-bench-docker.lock}"     # the variable is only for the tests
    flock -w 260 9 || { echo "Another try is still busy."; return 1; }
  fi
  sudo -n python3 -c '
import json, os, shutil, sys
f = sys.argv[1]; key = "native.cgroupdriver="
text = open(f).read() if os.path.exists(f) else ""
d = json.loads(text) if text.strip() else {}
opts = d.get("exec-opts", [])
if not isinstance(opts, list): sys.exit("exec-opts is not a list")
d["exec-opts"] = [o for o in opts if not o.startswith(key)] + [key + "cgroupfs"]
os.makedirs(os.path.dirname(f), exist_ok=True)
old, none = f + ".before-vllm-bench", f + ".none-before-vllm-bench"    # made once, so a second try keeps the real original
if not os.path.exists(old) and not os.path.exists(none): shutil.copy2(f, old) if os.path.exists(f) else open(none, "w").close()
with open(f + ".new", "w") as out: out.write(json.dumps(d, indent=4) + "\n")
os.replace(f + ".new", f)
' "$F" || { echo "Could not change $F."; return 1; }
  if ! sudo -n timeout 120 systemctl restart docker; then
    echo "Docker did not restart. Putting the old settings back."
    if [ -e "$F.before-vllm-bench" ]; then sudo -n mv "$F.before-vllm-bench" "$F"; else sudo -n rm -f "$F" "$F.none-before-vllm-bench"; fi
    sudo -n systemctl reset-failed docker; sudo -n timeout 120 systemctl restart docker; return 1
  fi
  now=$(sudo -n docker info --format "{{.CgroupDriver}}")
  [ "$now" = cgroupfs ] || { echo "Docker still reports the cgroup driver as: $now"; return 1; }
  echo "Docker on the rented machine now uses cgroupfs, so a system reload can't cut off the GPU."
}
main </dev/null
REMOTE
}

say "4/6 Running the benchmark (safe to lose the connection)"
# Again only when the connection failed (ssh returns 255). A "no" from the machine itself is final.
protect_gpu() {
  local rc end=$(( $(date +%s) + SSH_RETRY )); [[ $end -le $DEADLINE ]] || end=$DEADLINE
  while :; do
    rc=0; prevent_gpu_loss || rc=$?
    [[ $rc -eq 255 && $(date +%s) -lt $end ]] || return "$rc"
    echo "Failed: the Docker setting (connection lost). Trying again."; sleep "$POLL"
  done
}
protect_gpu || printf '\033[1;33mWARNING:\033[0m the Docker setting that protects the GPU connection was not applied. Carrying on without it.\n'
patiently "making the folder" rsh mkdir -p vllm-bench
patiently "copying the scripts" scp -q "${SSHO[@]}" "$HERE/bench.sh" "$HERE/summarize.py" "ubuntu@$IP:vllm-bench/"
ARGS=(--label "$LABEL" --price "$PRICE" --out out --max-minutes "$MAX_MIN")
[[ -z "$FS" ]] || ARGS+=(--model-dir "/lambda/nfs/$FS/vllm-models")
# Safe to repeat: only one call can ever make the folder "started", and only that call starts bench.sh.
# So if the answer is lost, the next try sees that it's already running. run.log appears when it really started.
# If the machine made the folder but never got to the start, nothing runs: this gives up and the machine is terminated.
patiently "starting the benchmark" rsh "cd vllm-bench || exit 1
if mkdir started 2>/dev/null; then nohup setsid bash -c 'bash bench.sh \"\$@\"; echo \$? > exit-code' _ $(printf '%q ' "${ARGS[@]}" "${PASS[@]}") > run.log 2>&1 & fi
for i in 1 2 3 4 5; do [ ! -e run.log ] || exit 0; sleep 1; done; exit 1"
SEEN=0 RC=""
# Print the log lines not shown yet. A line still being written waits for its end, unless called with "all".
show_log() {
  local new
  new=$(rsh "tail -n +$((SEEN + 1)) vllm-bench/run.log && echo x" 2>/dev/null) || return 1
  new=${new%x}      # the x keeps the last line break, which $( ) would drop
  if [[ "${1:-}" != all ]]; then
    [[ "$new" == *$'\n'* ]] || return 0
    new=${new%$'\n'*}$'\n'
  fi
  printf '%s' "$new"; SEEN=$(( SEEN + $(printf '%s' "$new" | wc -l) ))
}
while [[ -z "$RC" ]]; do
  [[ $(date +%s) -lt $(( DEADLINE - 120 )) ]] || { echo "Time limit reached."; break; }
  sleep "$POLL"
  show_log || true
  RC=$(rsh "cat vllm-bench/exit-code 2>/dev/null || true" 2>/dev/null) || RC=""
done
# What was written after the last look, such as the error that stopped it.
for _ in 1 2 3; do show_log all && break; sleep "$POLL"; done

say "5/6 Copying the results home"
for _ in 1 2 3 4 5; do fetch && break; echo "copy failed, trying again"; sleep "$POLL"; done
rsh "cat vllm-bench/run.log" > "$OUT/run.log" 2>/dev/null || true
echo "Rented for $(( ($(date +%s) - START) / 60 )) minutes, about \$$(jq -n "($(date +%s)-$START)*$CENTS/3600|ceil/100") before tax."
[[ "$RC" == 0 ]] || exit 1

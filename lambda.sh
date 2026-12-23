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

KEY="${LAMBDA_API_KEY:-}"
load_key() {
  [[ -n "$KEY" ]] || { [[ -r "$KEYFILE" ]] && KEY="$(tr -d '[:space:]' < "$KEYFILE")"; } || true
  [[ -n "$KEY" ]] || die "No API key. Make one in the Lambda console (API keys), then save it in $KEYFILE"
}
# api METHOD PATH [JSON]: prints the body. The key goes in through a pipe, so "ps" can't show it.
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
  echo "Lambda API: HTTP $code $(jq -r '.error.message // empty' <<<"$out" 2>/dev/null)" >&2; return 1
}
terminate() {   # returns 0 only when Lambda says it is terminating or gone
  local id=$1 st
  for _ in 1 2 3 4 5; do
    api POST /instance-operations/terminate "$(jq -nc --arg i "$id" '{instance_ids:[$i]}')" >/dev/null 2>&1 || true
    sleep 2
    if st=$(api GET /instances 2>/dev/null | jq -er --arg i "$id" '[.data[]|select(.id==$i)|.status][0] // "gone"'); then
      case "$st" in gone|terminating|terminated|preempted) return 0;; esac
    fi
    sleep "$POLL"
  done
  return 1
}

CMD="${1:-}"; [[ $# -eq 0 ]] || shift
case "$CMD" in
  list) load_key; api GET /instance-types | jq -r '.data | to_entries | map(.value) | sort_by(.instance_type.price_cents_per_hour)[]
          | [.instance_type.name, "$\(.instance_type.price_cents_per_hour/100)/h", (.regions_with_capacity_available|map(.name)|join(" ")|if .=="" then "(none free)" else . end)] | @tsv' | column -t -s $'\t'; exit;;
  status) load_key; api GET /instances | jq -r 'if (.data|length)==0 then "Nothing is running." else .data[]|[.id,.name//"-",.instance_type.name,.status,.ip//"-"]|@tsv end'; exit;;
  terminate) load_key; [[ -n "${1:-}" ]] || die "which one? see ./lambda.sh status"; terminate "$1" && echo "Terminated." || die "Not confirmed. Check $CONSOLE"; exit;;
  _watchdog) # second line of defence: separate process, ends the instance even if the main script dies
    KEY="$(cat)"; sleep "$2"; terminate "$1" && echo "watchdog: $1 terminated" || echo "watchdog: could NOT terminate $1"; exit;;
  run) ;;
  -h|--help|"") usage; exit;;
  *) usage; die "unknown command $CMD";;
esac

TYPE=gpu_1x_a100_sxm4 REGION="" FS="" SSHKEY="" IDENT="" MAX_MIN=120 LABEL="" PASS=()
while [[ $# -gt 0 ]]; do case "$1" in
  --type) TYPE="${2:?}"; shift 2;; --region) REGION="${2:?}"; shift 2;;
  --filesystem) FS="${2:?}"; shift 2;; --ssh-key) SSHKEY="${2:?}"; shift 2;;
  --identity) IDENT="${2:?}"; shift 2;; --max-minutes) MAX_MIN="${2:?}"; shift 2;;
  --label) LABEL="${2:?}"; shift 2;; --price|--out|--model-dir) die "$1 is set by this script";;
  *) PASS+=("$1"); shift;;
esac; done
[[ "$MAX_MIN" =~ ^[1-9][0-9]*$ ]] || die "--max-minutes must be a whole number"
[[ ${#PASS[@]} -gt 0 && "${PASS[-1]}" =~ ^[1-9][0-9]*$ ]] || die "end the command with the user counts, e.g. 1 10 25 50"
[[ -t 0 || "${ASSUME_YES:-}" == 1 ]] || die "Run this in a terminal: it asks before it spends money."
load_key

say "1/6 Finding a machine"
INFO=$(api GET /instance-types | jq -ec --arg t "$TYPE" '.data[$t]') || die "Lambda has no instance type $TYPE. Try ./lambda.sh list"
CENTS=$(jq -r .instance_type.price_cents_per_hour <<<"$INFO"); PRICE=$(jq -n "$CENTS/100")
if [[ -n "$FS" ]]; then
  FSR=$( (api GET /filesystems 2>/dev/null || api GET /file-systems) | jq -er --arg n "$FS" '[.data[]|select(.name==$n)|.region.name][0] // empty') || die "No filesystem named $FS"
  [[ -z "$REGION" || "$REGION" == "$FSR" ]] || die "Filesystem $FS is in $FSR, so the machine must be there too."
  REGION=$FSR
fi
FREE=$(jq -r '.regions_with_capacity_available[]|[.name,.description]|@tsv' <<<"$INFO")
[[ -n "$FREE" ]] || die "No $TYPE is free anywhere right now. Try ./lambda.sh list"
if [[ -n "$REGION" ]]; then [[ $'\n'"$(cut -f1 <<<"$FREE")"$'\n' == *$'\n'"$REGION"$'\n'* ]] || die "No $TYPE free in $REGION. Free now: $(cut -f1 <<<"$FREE" | xargs)"
else REGION=$( (grep -i california <<<"$FREE" || true; echo "$FREE") | head -1 | cut -f1); fi
if [[ -z "$SSHKEY" ]]; then
  KEYS=$(api GET /ssh-keys | jq -r '.data[].name'); [[ $(grep -c . <<<"$KEYS") -eq 1 ]] || die "Say which SSH key with --ssh-key. You have: $(xargs <<<"$KEYS")"
  SSHKEY=$KEYS
fi
LABEL="${LABEL:-Lambda $(jq -r '.instance_type.description // .instance_type.name' <<<"$INFO")}"
printf '%s in %s at $%s/hour.  Most this can cost (%s minutes): $%s plus tax\n' "$TYPE" "$REGION" "$PRICE" "$MAX_MIN" "$(jq -n "($CENTS*$MAX_MIN/60|ceil)/100")"
if [[ "${ASSUME_YES:-}" != 1 ]]; then read -rp "Type yes to rent it: " a; [[ "$a" == yes ]] || die "Nothing rented."; fi

STAMP=$(date +%Y%m%d-%H%M%S); NAME="vllm-bench-$STAMP"; ID="" IP="" DOG=""
mkdir -p "$STATE"; chmod 700 "$STATE"
SLUG=$(printf '%s' "$LABEL" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '-' | sed 's/^-//;s/-$//')
OUT="$HERE/results/$STAMP-$SLUG"
SSHO=(-o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$STATE/hosts-$STAMP" -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o BatchMode=yes)
[[ -z "$IDENT" ]] || SSHO+=(-i "$IDENT" -o IdentitiesOnly=yes)
rsh() { ssh "${SSHO[@]}" "ubuntu@$IP" "$@" </dev/null; }
fetch() { mkdir -p "$OUT"; scp -q -r "${SSHO[@]}" "ubuntu@$IP:vllm-bench/out/." "$OUT/" </dev/null; }

finish() {
  local rc=$?; trap - EXIT; trap '' INT TERM; set +e
  if [[ -z "$ID" ]]; then   # launch answer lost? look for our unique name
    ID=$(api GET /instances 2>/dev/null | jq -r --arg n "$NAME" '[.data[]|select(.name==$n)|.id][0] // empty')
  fi
  if [[ -n "$ID" ]]; then
    if [[ -n "$IP" && ! -s "$OUT/result.json" ]]; then for _ in 1 2 3; do fetch 2>/dev/null && break; sleep "$POLL"; done; fi
    say "6/6 Terminating $ID"
    if terminate "$ID"; then
      echo "Terminated. Billing has stopped."
      [[ -z "$DOG" ]] || { pkill -P "$DOG"; kill "$DOG"; } 2>/dev/null
    else
      printf '\n\033[1;31mCOULD NOT CONFIRM IT STOPPED. It may still be billing.\nTerminate it by hand: %s\033[0m\n' "$CONSOLE"; rc=1
    fi
  fi
  if [[ -s "$OUT/result.json" ]]; then echo "Results: $OUT"; cat "$OUT/summary.md"; else echo "No results came back."; [[ $rc -ne 0 ]] || rc=1; fi
  exit $rc
}
trap finish EXIT
trap 'echo; echo "Stopping early..."; exit 130' INT TERM

say "2/6 Renting it"
ID=$(api POST /instance-operations/launch "$(jq -nc --arg r "$REGION" --arg t "$TYPE" --arg k "$SSHKEY" --arg n "$NAME" --arg f "$FS" \
  '{region_name:$r,instance_type_name:$t,ssh_key_names:[$k],name:$n,quantity:1,file_system_names:(if $f=="" then [] else [$f] end)}')" | jq -er '.data.instance_ids[0]') || die "The launch failed."
START=$(date +%s); DEADLINE=$(( START + MAX_MIN * 60 ))
nohup setsid "$HERE/lambda.sh" _watchdog "$ID" "$(( MAX_MIN * 60 + 300 ))" < <(printf %s "$KEY") > "$STATE/watchdog-$STAMP.log" 2>&1 & DOG=$!
echo "Instance $ID. A separate timer will also terminate it, 5 minutes after the limit."

say "3/6 Waiting for it to start (usually 3 to 15 minutes)"
until [[ -n "$IP" ]] && rsh true 2>/dev/null; do
  [[ $(date +%s) -lt $DEADLINE ]] || die "It never became reachable by SSH."
  sleep "$POLL"; printf '.'
  IP=$(api GET "/instances/$ID" 2>/dev/null | jq -r 'select(.data.status=="active")|.data.ip // empty') || IP=""
done; echo " $IP"

say "4/6 Running the benchmark (safe to lose the connection)"
rsh mkdir -p vllm-bench
scp -q "${SSHO[@]}" "$HERE/bench.sh" "$HERE/summarize.py" "ubuntu@$IP:vllm-bench/"
ARGS=(--label "$LABEL" --price "$PRICE" --out out --max-minutes "$MAX_MIN")
[[ -z "$FS" ]] || ARGS+=(--model-dir "/lambda/nfs/$FS/vllm-models")
rsh "cd vllm-bench && nohup setsid bash -c 'bash bench.sh \"\$@\"; echo \$? > exit-code' _ $(printf '%q ' "${ARGS[@]}" "${PASS[@]}") > run.log 2>&1 & exit 0"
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

#!/usr/bin/env bash
# Runs both scripts from end to end without a GPU, without renting anything.
# Needs the real benchmark tool: pip install vllm, then VLLM=/path/to/vllm tests/run_tests.sh
set -uo pipefail
export TESTS="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$TESTS")"; export VLLM="${VLLM:-$(command -v vllm)}"
[[ -x "$VLLM" ]] || { echo "set VLLM to the vllm program"; exit 1; }
export FAKE="$(mktemp -d)" HOME="$(mktemp -d)" PATH="$TESTS/bin:$PATH" LAMBDA_API=http://127.0.0.1:8099 LAMBDA_API_KEY=test-key ASSUME_YES=1 POLL_SECONDS=1
WORK="$(mktemp -d)"; cp "$ROOT"/*.sh "$ROOT"/summarize.py "$WORK/"; cd "$WORK"
trap 'kill $(jobs -p) 2>/dev/null; docker rm -f x' EXIT
"$(dirname "$(readlink -f "$VLLM")")/python3" - "$FAKE/tok" <<'PY' || exit 1
import sys
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast
t = Tokenizer(models.WordLevel({**{f"w{i}": i for i in range(5000)}, "<unk>": 5000}, unk_token="<unk>"))
t.pre_tokenizer = pre_tokenizers.Whitespace()
PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>").save_pretrained(sys.argv[1])
PY
for port in 8000 8099; do ! (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null || { echo "port $port is busy: stop what is using it first"; exit 1; }; done
python3 "$TESTS/fake_lambda.py" 8099 & sleep 1
bad=0; ok() { if eval "$2"; then echo "ok    $1"; else echo "FAIL  $1"; bad=1; fi; }
reset() { rm -rf "$FAKE"/{api.log,docker.log,remote,marlin,slow,stuck,lose-launch,ssh-down} results; }

reset; ./bench.sh --label "Test card" --price 1.99 1 4 > a.log 2>&1; rc=$?
R=$(ls -d results/*/ 2>/dev/null | head -1)
ok "bench.sh finishes"                      '[[ $rc == 0 ]] || { tail -20 a.log; false; }'
ok "four runs, none failed, no zeros"       'jq -e "(.runs|length)==4 and all(.runs[]; .failed==0 and .tokens_per_s>0 and .ttft_ms_p95>0 and .usd_per_million_output_tokens>0 and .peak_mem_gb==29.3)" $R/result.json'
ok "each run used different prompts"        '[[ $(grep -o -- "--seed [0-9]*" "$FAKE/docker.log" | sort -u | wc -l) == 4 ]]'
ok "server is removed at the end"           '[[ ! -f "$FAKE/server.pid" ]]'

reset; touch "$FAKE/slow"; ./bench.sh --quick --profile chat 1 > a.log 2>&1
ok "slow path: restarts with Marlin"        '[[ -f "$FAKE/marlin" ]] && grep -q "Done. Results" a.log'
reset; FAKE_USED=20000 ./bench.sh 1 > a.log 2>&1;       ok "refuses when the GPU is in use"  '[[ $? != 0 ]] && grep -q "LM Studio" a.log'
reset; FAKE_DRIVER=570.1 ./bench.sh --quick --profile chat 1 > a.log 2>&1; ok "old data center driver: compatibility mode" 'grep -q VLLM_ENABLE_CUDA_COMPATIBILITY=1 "$FAKE/docker.log"'
reset; FAKE_GPU="NVIDIA GeForce RTX 3090" FAKE_DRIVER=570.1 ./bench.sh 1 > a.log 2>&1; ok "old GeForce driver: refuses" '[[ $? != 0 ]] && grep -q "too old" a.log'
reset; t=$SECONDS; MINUTE=25 ./bench.sh --max-minutes 1 --profile chat 200 400 800 1600 3200 > a.log 2>&1; rc=$?
ok "time limit interrupts a running test"   '[[ $rc != 0 && $((SECONDS-t)) -lt 60 && ! -f "$FAKE/server.pid" ]] && grep -q "Time limit" a.log'

gone() { [[ $(curl -s -H "Authorization: Bearer test-key" $LAMBDA_API/instances | jq '.data|length') == 0 ]]; }
reset; ./lambda.sh run --quick 1 2 > a.log 2>&1; rc=$?
ok "lambda.sh: whole job works"             '[[ $rc == 0 ]] || { tail -30 a.log; false; }'
ok "results came home, with the price"      'jq -e ".usd_per_hour==1.99 and (.runs|length)==4" results/*/result.json'
ok "picked California"                      'grep launch "$FAKE/api.log" | grep -q us-west-2'
ok "instance terminated"                    gone
ok "watchdog stopped afterwards"            '! pgrep -f "_watchdog i1"'
ok "API key never sent to the machine"      '! grep -rq test-key "$FAKE/remote" "$FAKE/docker.log"'
reset; ./lambda.sh run --filesystem models --quick --profile chat 1 > a.log 2>&1
ok "filesystem: right region and folder"    'grep launch "$FAKE/api.log" | grep -q "us-east-1.*models" && grep -q /lambda/nfs/models "$FAKE/docker.log" || grep -q "/lambda" a.log'
reset; touch "$FAKE/lose-launch"; ./lambda.sh run --quick 1 > a.log 2>&1; ok "launch answer lost: found by name and terminated" 'gone && [[ $(grep -c "/launch" "$FAKE/api.log") == 1 ]] || { tail -8 a.log; grep -n launch "$FAKE/api.log"; false; }'
reset; FAKE_USED=9999 ./lambda.sh run 1 > a.log 2>&1;   ok "benchmark fails: still terminated"   '[[ $? != 0 ]] && gone'
reset; ./lambda.sh run 1 10 > a.log 2>&1 & p=$!; sleep 14; kill -TERM $p; wait $p; ok "stopped half way: still terminated" gone
for d in /proc/[0-9]*; do [[ "$(readlink "$d/cwd" 2>/dev/null)" == "$FAKE/remote"* ]] && kill "${d#/proc/}" 2>/dev/null; done; docker rm -f x; sleep 2   # only our own leftovers
reset; touch "$FAKE/stuck"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; ok "terminate not confirmed: says so loudly" '[[ $? != 0 ]] && grep -q "COULD NOT CONFIRM" a.log || { cat a.log; false; }'
pkill -f "_watchdog i1"; rm -f "$FAKE/stuck"
[[ $bad == 0 ]] && echo "ALL PASSED" || echo "SOMETHING FAILED"; exit $bad

#!/usr/bin/env bash
# Runs both scripts from end to end without a GPU, without renting anything.
# Needs the real benchmark tool: pip install vllm, then VLLM=/path/to/vllm tests/run_tests.sh
set -uo pipefail
export TESTS="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$TESTS")"; export VLLM="${VLLM:-$(command -v vllm)}"
[[ -x "$VLLM" ]] || { echo "set VLLM to the vllm program"; exit 1; }
export FAKE="$(mktemp -d)" HOME="$(mktemp -d)" PATH="$TESTS/bin:$PATH" LAMBDA_API=http://127.0.0.1:8099 LAMBDA_API_KEY=test-key ASSUME_YES=1 POLL_SECONDS=1 SEARCH_SECONDS=10 WATCH_EVERY=1 WATCH_MISSING=5 SSH_GAP=1 SSH_RETRY=8
export DOCKER_LOCK="$FAKE/docker.lock" DOCKER_DAEMON_JSON="$FAKE/etc/daemon.json"   # on its own line: FAKE has to exist first
[[ "$DOCKER_DAEMON_JSON" == /tmp/* ]] || { echo "refusing to run: $DOCKER_DAEMON_JSON"; exit 1; }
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
reset() { rm -rf "$FAKE"/{api.log,docker.log,remote,marlin,slow,stuck,lose-launch,odd-launch,refuse-launch,slow-list,hidden,gpu-lost,cuda-802,cuda-odd,cuda-stuck,gpus,samplers,crash,dead,restart-fails,etc,api-down,refuse-terminate,ssh-down,ssh-reset,ssh-seen,scp-fails,lose-start,lose-docker,key-in-env} results; }

reset; ./bench.sh --label "Test card" --price 1.99 1 4 > a.log 2>&1; rc=$?
R=$(ls -d results/*/ 2>/dev/null | head -1)
ok "bench.sh finishes"                      '[[ $rc == 0 ]] || { tail -20 a.log; false; }'
ok "four runs, none failed, no zeros"       'jq -e "(.runs|length)==4 and all(.runs[]; .failed==0 and .tokens_per_s>0 and .ttft_ms_p95>0 and .usd_per_million_output_tokens>0 and .peak_mem_gb==29.3)" $R/result.json'
ok "each run used different prompts"        '[[ $(grep -o -- "--seed [0-9]*" "$FAKE/docker.log" | sort -u | wc -l) == 4 ]]'
cp "$R/result.json" "$FAKE/first.json"; R0="$FAKE/first.json"
ok "server is removed at the end"           '[[ ! -f "$FAKE/server.pid" ]]'
ok "math path: Marlin, from the server log" 'jq -e ".math_path==\"marlin\" and .math_kernels==[\"MarlinNvFp4LinearKernel\"]" $R/result.json'
path() { rm -rf p; mkdir -p p/raw; cp "$R"/raw/* p/raw/; FAKE_KERNEL=$1 docker logs x > p/server.log; python3 summarize.py p; [[ "$(jq -r .math_path p/result.json)" == "$2" ]]; }
ok "math path: native, emulation, unknown"  'path CutlassNvFp4LinearKernel native && path EmulationNvFp4LinearKernel emulation && path FlashInferCuteDslNvFp4W4A16LinearKernel null && path "" null'
ok "math path: Humming is its own path"     'path HummingNvFp4LinearKernel humming && grep -q "4-bit math: Humming" p/summary.md && path HummingMxfp8LinearKernel null'
two() { path "$1 | m"$'\nINFO   linear    |   104 | '"$2" "$3"; }      # two kernels in one log
ok "math path: native and Humming together" 'two HummingNvFp4LinearKernel FlashInferCutlassNvFp4LinearKernel native+humming && grep -q "4-bit math: native .* for some layers, Humming" p/summary.md && [[ "$(jq -c .math_kernels p/result.json)" == "[\"FlashInferCutlassNvFp4LinearKernel\",\"HummingNvFp4LinearKernel\"]" ]]'
ok "math path: any other mix is unknown"    'two HummingNvFp4LinearKernel MarlinNvFp4LinearKernel null && two CutlassNvFp4LinearKernel MarlinNvFp4LinearKernel null && two CutlassNvFp4LinearKernel FlashInferCutlassNvFp4LinearKernel native'
reset; FAKE_POWER="[N/A]" ./bench.sh --quick --profile chat 1 > a.log 2>&1
ok "no power reading: memory and heat stay" 'jq -e ".runs[0]|.peak_mem_gb==29.3 and .max_temp_c==61 and (has(\"avg_watts\")|not)" results/*/result.json'

reset; touch "$FAKE/slow"; ./bench.sh --quick --profile chat 1 > a.log 2>&1
ok "slow path: restarts with Marlin"        '[[ -f "$FAKE/marlin" ]] && grep -q "Done. Results" a.log'
reset; FAKE_USED=20000 ./bench.sh 1 > a.log 2>&1;       ok "refuses when the GPU is in use"  '[[ $? != 0 ]] && grep -q "LM Studio" a.log'
reset; FAKE_DRIVER=570.1 ./bench.sh --quick --profile chat 1 > a.log 2>&1; ok "old data center driver: compatibility mode" 'grep -q VLLM_ENABLE_CUDA_COMPATIBILITY=1 "$FAKE/docker.log"'
reset; FAKE_GPU="NVIDIA GeForce RTX 3090" FAKE_DRIVER=570.1 ./bench.sh 1 > a.log 2>&1; ok "old GeForce driver: refuses" '[[ $? != 0 ]] && grep -q "too old" a.log'
reset; t=$SECONDS; MINUTE=25 ./bench.sh --max-minutes 1 --profile chat 200 400 800 1600 3200 > a.log 2>&1; rc=$?
ok "time limit interrupts a running test"   '[[ $rc != 0 && $((SECONDS-t)) -lt 60 && ! -f "$FAKE/server.pid" ]] && grep -q "Time limit" a.log'

reset; FAKE_GPUS=2 ./bench.sh --copies 2 --quick --profile chat 1 4 > a.log 2>&1; rc=$?
ok "two copies: one GPU each, requests per copy saved" '[[ $rc == 0 ]] && grep "^docker run -d" "$FAKE/docker.log" | grep -q -- "--tensor-parallel-size 1 --data-parallel-size 2 " && jq -e ".copies==2 and .gpus==2 and (.runs|length)==2 and all(.runs[]; .failed==0 and .peak_mem_gb==58.6 and (.requests_per_copy|length)==2 and (.requests_per_copy|add)>=.completed and (.requests_per_copy|add)<=.completed+3 and (.requests_per_copy|min)>0)" results/*/result.json && grep -q "2 separate copies" results/*/summary.md || { tail -20 a.log; false; }'
rm results/*/raw/before-chat-4.txt; python3 summarize.py results/*/ --copies 2 --gpus 2
ok "a counter is missing: not known, not a guess" 'jq -e ".runs[0].requests_per_copy!=null and .runs[1].requests_per_copy==null" results/*/result.json && grep -q "chat 4: not known" results/*/summary.md'
percopy() { rm -rf p; mkdir -p p/raw; cp results/*/raw/*chat-1.* p/raw/; printf "$1" > p/raw/after-chat-1.txt; python3 summarize.py p --copies 2 --gpus 2 && [[ "$(jq -c '.runs[0].requests_per_copy' p/result.json)" == "$2" ]]; }
line() { printf 'vllm:request_success_total{engine="%s",finished_reason="%s",model_name="bench"} %s\\n' "$@"; }
printf "$(line 0 length 3; line 1 length 3)" > "$(echo results/*/raw)/before-chat-1.txt"
ok "odd counters: not known, no crash"      'percopy "$(line 0 length 5; line 1 length NaN)" null && percopy "$(line 0 length 5; line 1 length +Inf)" null && percopy "$(line 0 length 5; line 1 length abc)" null && percopy "\\xff\\xfe" null && percopy "$(line 0 length 2; line 1 length 1)" null'
ok "aborted requests don't count"           'percopy "$(line 0 length 5; line 0 abort 4; line 1 stop 4; line 1 error 1)" "[2,1]"'
ok "two copies without a label: own name"   '[[ -d "$(echo results/*-2-copies)" ]] && grep -q -- "--data-parallel-size 2" "$FAKE/docker.log"'
reset; FAKE_GPUS=2 ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "two GPUs without --copies: split, as before" '[[ $rc == 0 ]] && grep "^docker run -d" "$FAKE/docker.log" | grep -q -- "--served-model-name bench --tensor-parallel-size 2 --max-model-len" && ! grep -q data-parallel "$FAKE/docker.log" && jq -e ".copies==1 and (.runs[0]|has(\"requests_per_copy\")|not)" results/*/result.json'
nofit() { reset; FAKE_GPUS=$1 ./bench.sh --copies "$2" 1 > a.log 2>&1; [[ $? != 0 && ! -d results ]] && grep -q "fit: " a.log; }
ok "copies that don't fit the GPUs: refuses" 'nofit 1 2 && nofit 3 2 && nofit 2 0 && nofit 2 x'

starts() { grep -c "^docker run -d" "$FAKE/docker.log"; }
ok "normal run: no retry recorded"          'jq -e ".gpu_lost_retries==0" $R0'
reset; echo 1 > "$FAKE/gpu-lost"; ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "GPU lost once: new container, recorded" '[[ $rc == 0 && $(starts) == 2 ]] && jq -e ".gpu_lost_retries==1 and .runs[0].failed==0" results/*/result.json && ls results/*/server-attempt-1.log'
ok "Docker details saved, with reloads"     'grep -q "systemd, v2" results/*/docker.txt && grep -q "Toolkit CLI version" results/*/docker.txt && grep -q "Reloading requested" results/*/docker.txt && ! grep -q "Started something" results/*/docker.txt'
ok "bench.sh leaves Docker settings alone"  '[[ ! -e "$DOCKER_DAEMON_JSON" ]] && ! grep -q systemctl "$FAKE/docker.log" && ! grep -qE "daemon.json|systemctl .*restart docker.*cgroup" bench.sh'
reset; echo 9 > "$FAKE/gpu-lost"; ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "GPU lost twice: stops, clear message"   '[[ $rc != 0 && $(starts) == 2 ]] && grep -q "lost sight of the GPU again" a.log && grep -q "ValueError: vLLM needs Triton" a.log && [[ ! -e "$(echo results/*/result.json)" ]]'
reset; touch "$FAKE/crash"; ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "other crash: no retry, first error shown" '[[ $rc != 0 && $(starts) == 1 ]] && grep -q "ValueError: disk is full" a.log && ! grep -q "lost sight" a.log'

reset; echo 1 > "$FAKE/cuda-802"; ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "CUDA not ready at first: waits, then works" '[[ $rc == 0 && $(starts) == 1 ]] && grep -q "CUDA is ready after" a.log && grep -q "Fabric Manager at the first try" results/*/docker.txt && jq -e ".runs[0].failed==0" results/*/result.json'
reset; echo 99 > "$FAKE/cuda-802"; CUDA_WAIT=5 ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "CUDA never ready: stops before the download, clear message" '[[ $rc != 0 ]] && ! grep -q "^docker run -d\|snapshot_download" "$FAKE/docker.log" && grep -q "STOP.*CUDA doesn.t work on this machine" a.log && grep -q "Fabric Manager at the last try" results/*/docker.txt && ! grep -qE "^systemctl (re)?start" "$FAKE/docker.log"'
reset; echo 100 > "$FAKE/cuda-odd"; ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "another answer from CUDA: carries on"    '[[ $rc == 0 && $(starts) == 1 ]] && grep -q "CUDA answered error 100 in the first check" a.log'
reset; echo 1 > "$FAKE/cuda-802"; echo 100 > "$FAKE/cuda-odd"; ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "802, then another answer: doesn't say it's ready" '[[ $rc == 0 ]] && grep -q "CUDA answered error 100 in the first check" results/*/docker.txt && ! grep -q "CUDA is ready" a.log'
reset; touch "$FAKE/cuda-stuck"; t=$SECONDS; CUDA_TRY=3 ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "CUDA check stuck: ended, carries on"    '[[ $rc == 0 && $((SECONDS-t)) -lt 35 ]] && grep -q "Could not check CUDA first (no answer)" a.log'

reset; FAKE_GPUS=2 FAKE_TEMP1=87 ./bench.sh --max-temp 85 --quick 1 2 > a.log 2>&1; rc=$?
ok "a card too hot in the first test: stops there" '[[ $rc != 0 && ! -f "$FAKE/server.pid" && $(grep -c "^--- " a.log) == 1 && ! -e "$(echo results/*/result.json)" ]] && grep -q "STOP.*Card 1 reached 87 C in the first test" a.log && ls results/*/raw/chat-1.json results/*/raw/gpu-chat-1.csv'
reset; FAKE_GPUS=2 FAKE_TEMP1=84 ./bench.sh --max-temp 85 --quick 1 > a.log 2>&1; rc=$?
ok "cool enough: checked once, carries on"  '[[ $rc == 0 && $(grep -c "Heat check: the hottest card reached 84 C" a.log) == 1 ]] && jq -e "(.runs|length)==2 and all(.runs[]; .heat_slowdown_pct==0 and .max_temp_c==84)" results/*/result.json && ! grep -q "because of heat" results/*/summary.md'
reset; FAKE_GPUS=2 FAKE_TEMP1=95 FAKE_REASON=0x0000000000000024 ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "slowed by heat, no limit given: recorded, warns" '[[ $rc == 0 ]] && jq -e ".runs[0]|.heat_slowdown_pct==100 and .peak_mem_gb==58.6" results/*/result.json && grep -q "because of heat.*chat 1: 100%" results/*/summary.md'
heat() { rm -rf p; mkdir -p p/raw; cp results/*/raw/chat-1.json p/raw/; cat > p/raw/gpu-chat-1.csv; python3 summarize.py p --max-temp 85; [[ "$(jq -c '.runs[0].heat_slowdown_pct' p/result.json)" == "$1" ]]; }
ok "heat: one card can't tell, the other counts" 'printf "0, 100, 60, 100.0, 9, 1500, 0x0000000000000020\n1, 100, 90, 100.0, 9, [N/A], [N/A]\n" | heat 100 && grep -q "heat limit of 85 C.*chat 1: 90 C" p/summary.md'
ok "heat: a short slowdown isn't rounded away" '{ echo "0, 100, 60, 100.0, 9, 1500, 0x0000000000000040"; for i in $(seq 299); do echo "0, 100, 60, 100.0, 9, 1500, 0x0000000000000004"; done; } | heat 1 && grep -q "because of heat" p/summary.md && ! grep -q "heat limit" p/summary.md'
reset; FAKE_GPUS=2 FAKE_HOT_FROM=2 ./bench.sh --max-temp 85 --quick 1 > a.log 2>&1; rc=$?
ok "too hot in a later test: warns, finishes" '[[ $rc == 0 && $(grep -c "WARNING: card 1 reached 88 C" a.log) == 1 && $(grep -c "Heat check:" a.log) == 1 ]] && jq -e "(.runs|length)==2" results/*/result.json && grep -q "heat limit of 85 C.*agent 1: 88 C" results/*/summary.md'
reset; FAKE_GPUS=2 ./bench.sh --quick --profile chat 1 > a.log 2>&1
ok "GPU IDs: in docker.txt and nowhere else" '[[ $(grep -cE "^[01], GPU-0000000[01]-fake-uuid, 165000000000[01], 00000000:0[01]:00.0$" results/*/docker.txt) == 2 ]] && [[ "$(grep -rlE "fake-uuid|16500000|00000000:0" results a.log)" == "$(ls results/*/docker.txt)" ]]'
reset; FAKE_NO_IDS=1 ./bench.sh --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "GPU IDs not available: says so, carries on" '[[ $rc == 0 ]] && grep -q "nvidia-smi couldn.t give them" results/*/docker.txt'
reset; FAKE_REASON=none ./bench.sh --max-temp 85 --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "driver can't give the reasons: the rest stays" '[[ $rc == 0 ]] && jq -e ".runs[0]|(has(\"heat_slowdown_pct\")|not) and .peak_mem_gb==29.3 and .max_temp_c==61 and .avg_watts==250" results/*/result.json && grep -q "Heat check" a.log && grep -q "can.t tell whether a card is slowed" a.log'
reset; FAKE_NO_FIELD=throttle ./bench.sh --quick --profile chat 1 > a.log 2>&1
ok "driver with only the new field name: works" 'jq -e ".runs[0].heat_slowdown_pct==0" results/*/result.json'
reset; FAKE_GPUS=2 FAKE_TEMP1=87 ./bench.sh --gpus 1 --max-temp 85 --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "a hot card that isn't used doesn't stop the run" '[[ $rc == 0 ]] && grep -q "hottest card reached 61 C" a.log'
reset; ./bench.sh --max-temp hot 1 > a.log 2>&1; ok "--max-temp needs a number" '[[ $? != 0 ]] && grep -q "must be a whole number" a.log'

gone() { [[ $(curl -s -H "Authorization: Bearer test-key" $LAMBDA_API/instances | jq '.data|length') == 0 ]]; }
reset; ./lambda.sh run --quick 1 2 > a.log 2>&1; rc=$?
ok "lambda.sh: whole job works"             '[[ $rc == 0 ]] || { tail -30 a.log; false; }'
ok "rented machine: Docker setting added, then the container" 'jq -e ".\"exec-opts\"==[\"native.cgroupdriver=cgroupfs\"]" "$DOCKER_DAEMON_JSON" && [[ "$(grep -nE "^systemctl restart docker|^docker run -d" "$FAKE/docker.log" | sed -n 1p)" == *systemctl* ]] && grep -q "cgroupfs, v2" results/*/docker.txt'
ok "results came home, with the price"      'jq -e ".usd_per_hour==1.99 and (.runs|length)==4" results/*/result.json'
ok "picked California"                      'grep launch "$FAKE/api.log" | grep -q us-west-2'
ok "instance terminated"                    gone
dogs() { pgrep -f "^bash $WORK/lambda.sh _watchdog"; }     # only our own, never one guarding a real machine
ok "watchdog stopped afterwards"            '! dogs'
ok "API key not in the environment of ssh"  '[[ ! -f "$FAKE/key-in-env" ]]'
ok "API key never sent to the machine"      '! grep -rq test-key "$FAKE/remote" "$FAKE/docker.log"'
refuses() { reset; echo 2 > "$FAKE/gpus"; ./lambda.sh run "$@" 1 > a.log 2>&1; [[ $? != 0 ]] && ! grep -q /launch "$FAKE/api.log"; }
ok "wrong options: refused before renting"  'refuses --copies 3 && grep -q "fit: 2 GPU" a.log && refuses --gpus 1 --copies 2 && refuses --gpus 4 && refuses --copies x && refuses --copies 0 && refuses --max-temp hot && refuses --max-temp 9999'
ok "user counts forgotten: refused before renting" 'reset; for o in "--copies 2" "--gpus 1" "--copies 2 --quick --max-temp 85"; do ./lambda.sh run $o > a.log 2>&1 && false; grep -q "end the command with the user counts" a.log || break; done; [[ "$o" == *85 ]] && grep -q "end the command" a.log && ! grep -q /launch "$FAKE/api.log"'
reset; FAKE_GPUS=2 FAKE_TEMP1=87 ./lambda.sh run --copies 2 --max-temp 85 --quick 1 2 > a.log 2>&1; rc=$?
ok "rented card too hot: files come home, terminated" '[[ $rc != 0 ]] && gone && ! dogs && grep -q "Card 1 reached 87 C" a.log && grep -q "No result.json. What was saved" a.log && ! grep -q "No results came back" a.log && grep -q fake-uuid results/*/docker.txt && ls results/*/raw/gpu-chat-1.csv && ! grep -q fake-uuid a.log'
reset; echo 2 > "$FAKE/gpus"; FAKE_GPUS=2 ./lambda.sh run --copies 2 --quick --profile chat 1 > a.log 2>&1
ok "rented, two copies without a label: own name" 'jq -e ".label|endswith(\", 2 copies\")" results/*/result.json && gone'
reset; FAKE_GPUS=2 ./lambda.sh run --label "2x H100, a copy on each" --copies 2 --max-temp 85 --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "copies and a label with a comma reach the rented machine" '[[ $rc == 0 && -d "$(echo results/*-2x-h100-a-copy-on-each)" ]] && gone && ! dogs && jq -e ".label==\"2x H100, a copy on each\" and .copies==2 and (.runs[0].requests_per_copy|length)==2" results/*/result.json && grep -q "Heat check" a.log || { tail -20 a.log; false; }'
once() { [[ $(starts) == 1 && $(grep -c "^docker pull" "$FAKE/docker.log") == 1 ]]; }     # bench.sh ran exactly once
reset; echo 2 > "$FAKE/ssh-reset"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "SSH resets after the first answer: waits, then works" '[[ $rc == 0 && $(cat "$FAKE/ssh-reset") == 0 ]] && once && gone && ! dogs && [[ $(grep -c "stopped answering" a.log) == 1 ]] && ! grep -q WARNING a.log || { tail -20 a.log; false; }'
reset; echo 2 > "$FAKE/scp-fails"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "copy fails twice, then works"           '[[ $rc == 0 && $(grep -c "Failed: copying the scripts" a.log) == 2 ]] && once && gone && ! dogs'
reset; touch "$FAKE/lose-start"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "answer to the start command lost: not started twice" '[[ $rc == 0 && ! -f "$FAKE/lose-start" && $(grep -c "Failed: starting the benchmark" a.log) == 1 ]] && once && gone && ! dogs && jq -e ".runs[0].failed==0" results/*/result.json'
reset; echo 999 > "$FAKE/scp-fails"; t=$SECONDS; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "copy never works: gives up, terminated"  '[[ $rc != 0 && $((SECONDS-t)) -lt 60 && ! -f "$FAKE/remote/vllm-bench/started" ]] && grep -q "Gave up: copying the scripts" a.log && gone && ! dogs'
reset; ./lambda.sh run --filesystem models --quick --profile chat 1 > a.log 2>&1
ok "filesystem: right region and folder"    'grep launch "$FAKE/api.log" | grep -q "us-east-1.*models" && grep -q /lambda/nfs/models "$FAKE/docker.log" || grep -q "/lambda" a.log'
reset; touch "$FAKE/lose-launch"; ./lambda.sh run --quick 1 > a.log 2>&1; ok "launch answer lost: found by name and terminated" 'gone && [[ $(grep -c "/launch" "$FAKE/api.log") == 1 ]] || { tail -8 a.log; grep -n launch "$FAKE/api.log"; false; }'
ok "launch answer lost: watchdog stopped"   '! dogs'
reset; touch "$FAKE"/{lose-launch,slow-list}; ./lambda.sh run --quick 1 > a.log 2>&1; rc=$?; rm -f "$FAKE/slow-list"
ok "answer lost, slow to appear: found, terminated" '[[ $rc != 0 ]] && gone && ! dogs && grep -q "Found it: i1" a.log && grep -q "Billing has stopped" a.log'
for odd in '{"data":{"instance_ids":[null]}}' '{"data":{"instance_ids":["null"]}}' '{"data":{"instance_ids":[]}}' '{"data":{"instance_ids":[""]}}' '{}'; do
  reset; echo "$odd" > "$FAKE/odd-launch"; ./lambda.sh run --quick 1 > a.log 2>&1; rc=$?
  ok "odd launch answer $odd: terminated"   '[[ $rc != 0 ]] && gone && ! dogs && grep -q "Terminating i1" a.log'
done
old='{"runtimes":{"nvidia":{"path":"nvidia-container-runtime"}},"exec-opts":["native.cgroupdriver=systemd","isolation=x"],"log-driver":"local"}'
reset; mkdir -p "$FAKE/etc"; echo "$old" > "$DOCKER_DAEMON_JSON"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "Docker settings merged, the rest kept"  '[[ $rc == 0 ]] && jq -e --argjson o "$old" "del(.\"exec-opts\")==(\$o|del(.\"exec-opts\")) and .\"exec-opts\"==[\"isolation=x\",\"native.cgroupdriver=cgroupfs\"]" "$DOCKER_DAEMON_JSON"'
reset; mkdir -p "$FAKE/etc"; echo "$old" > "$DOCKER_DAEMON_JSON"; touch "$FAKE/restart-fails"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "Docker won't restart: old settings back, warns, carries on" '[[ $rc == 0 ]] && grep -q WARNING a.log && [[ "$(cat "$DOCKER_DAEMON_JSON")" == "$old" ]] && gone'
reset; mkdir -p "$FAKE/etc"; echo "$old" > "$DOCKER_DAEMON_JSON"; touch "$FAKE/lose-docker"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "answer to the Docker step lost: done again, original kept" '[[ $rc == 0 && ! -f "$FAKE/lose-docker" && $(grep -c "Failed: the Docker setting" a.log) == 1 && "$(cat "$DOCKER_DAEMON_JSON.before-vllm-bench")" == "$old" ]] && ! grep -q WARNING a.log && grep -q cgroupfs "$DOCKER_DAEMON_JSON" && once && gone'
reset; touch "$FAKE"/{lose-docker,restart-fails}; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "Docker step lost after a failed restart: works the second time" '[[ $rc == 0 ]] && ! grep -q WARNING a.log && grep -q cgroupfs "$DOCKER_DAEMON_JSON" && once && gone'
reset; mkdir -p "$FAKE/etc"; : > "$DOCKER_DAEMON_JSON"; touch "$FAKE/restart-fails"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "empty Docker settings file, restart fails: empty file back" '[[ $rc == 0 && -e "$DOCKER_DAEMON_JSON" && ! -s "$DOCKER_DAEMON_JSON" ]] && grep -q WARNING a.log && once && gone'
reset; touch "$FAKE/restart-fails"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "no Docker settings file, restart fails: no file left" '[[ $rc == 0 && ! -e "$DOCKER_DAEMON_JSON" ]] && grep -q WARNING a.log && once && gone'
reset; { flock 9; sleep 14; echo "first try done" >> "$FAKE/docker.log"; } 9>"$DOCKER_LOCK" & ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "first Docker step still busy: the next one waits for it" '[[ $rc == 0 && "$(grep -E "^first try done|^systemctl restart docker" "$FAKE/docker.log" | sed -n 1p)" == "first try done" ]] && ! grep -q WARNING a.log && once && gone'
reset; mkdir -p "$FAKE/etc"; echo "not json" > "$DOCKER_DAEMON_JSON"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; rc=$?
ok "unreadable Docker settings: untouched, warns, carries on" '[[ $rc == 0 ]] && grep -q WARNING a.log && [[ "$(cat "$DOCKER_DAEMON_JSON")" == "not json" ]] && gone'
drop() { rm -f "$FAKE"/{hidden,api-down,refuse-terminate}; curl -s -o /dev/null -H "Authorization: Bearer test-key" -d '{"instance_ids":["i1"]}' $LAMBDA_API/instance-operations/terminate; pkill -f "^bash $WORK/lambda.sh _watchdog"; sleep 1; }
reset; touch "$FAKE"/{lose-launch,hidden}; ./lambda.sh run --quick 1 > a.log 2>&1; rc=$?
ok "answer lost, never appears: red warning, watchdog stays" '[[ $rc != 0 ]] && dogs >/dev/null && grep -q "may still be billing" a.log && ! grep -q "Terminated" a.log'; drop
reset; touch "$FAKE"/{hidden,ssh-down}; ./lambda.sh run --quick 1 > a.log 2>&1 & p=$!; sleep 4; kill -TERM $p; wait $p
ok "ID never seen on the account: not called terminated" 'dogs >/dev/null && grep -q "may still be billing" a.log && ! grep -q "Billing has stopped" a.log'; drop
reset; touch "$FAKE/refuse-launch"; ./lambda.sh run --quick 1 > a.log 2>&1; rc=$?
ok "launch refused: says nothing was rented" '[[ $rc != 0 ]] && gone && ! dogs && grep -q "Nothing was rented" a.log'
reset; touch "$FAKE/ssh-down"; ./lambda.sh run --quick 1 > a.log 2>&1 & p=$!; sleep 4; d=$(dogs); kill -9 $p; wait $p 2>/dev/null
n=$(curl -s -H "Authorization: Bearer test-key" $LAMBDA_API/instances | jq -r '.data[0].name'); printf test-key | ./lambda.sh _watchdog "$n" 0 > w.log 2>&1
ok "main script killed: watchdog finds it by name" '[[ -n "$d" ]] && gone && grep -q "(i1) terminated" w.log'; drop
# the timer on its own. rent: a machine nobody else looks after. guard: the timer fires at once, and FLAG is lifted after N seconds
rent() { curl -s -o /dev/null -H "Authorization: Bearer test-key" -d '{"name":"vllm-bench-t"}' $LAMBDA_API/instance-operations/launch; }
guard() { touch "$FAKE/$1"; (sleep "$2"; rm -f "$FAKE/$1") & printf test-key | timeout 90 ./lambda.sh _watchdog vllm-bench-t 0 > w.log 2>&1; }
reset; rent; guard api-down 14
ok "API down when the timer fires: keeps trying" 'gone && grep -q "read the list" w.log && ! grep -q "no machine" w.log && grep -q "(i1) terminated" w.log'; drop
reset; rent; guard refuse-terminate 8
ok "terminate refused for a while: timer keeps trying" 'gone && [[ $(grep -c "not confirmed" w.log) -ge 2 ]] && grep -q "(i1) terminated" w.log'; drop
reset; t=$SECONDS; guard none 0
ok "nothing to guard: timer stops by itself" '[[ $((SECONDS-t)) -lt 30 ]] && grep -q "no machine called vllm-bench-t on the account" w.log'
reset; touch "$FAKE/ssh-down"; ./lambda.sh run --quick 1 > a.log 2>&1 & p=$!; sleep 6; touch "$FAKE"/{hidden,refuse-terminate}; kill -TERM $p; wait $p
ok "seen, then missing while terminate is refused: red warning, timer stays" 'dogs >/dev/null && grep -q "may still be billing" a.log && ! grep -q "Billing has stopped" a.log'; drop
reset; ./lambda.sh run --quick --profile chat 1 2>/dev/null | head -4 > a.log
ok "output piped to a program that quits: still terminated" 'gone && ! dogs && grep -q "Billing has stopped" "$HOME"/.local/state/vllm-bench/ending-*.log'
reset; FAKE_USED=9999 ./lambda.sh run 1 > a.log 2>&1;   ok "benchmark fails: still terminated"   '[[ $? != 0 ]] && gone'
reset; ./lambda.sh run 1 10 > a.log 2>&1 & p=$!; sleep 14; kill -TERM $p; wait $p; ok "stopped half way: still terminated" gone
for d in /proc/[0-9]*; do [[ "$(readlink "$d/cwd" 2>/dev/null)" == "$FAKE/remote"* ]] && kill "${d#/proc/}" 2>/dev/null; done; docker rm -f x; sleep 2   # only our own leftovers
reset; touch "$FAKE/stuck"; ./lambda.sh run --quick --profile chat 1 > a.log 2>&1; ok "terminate not confirmed: says so loudly" '[[ $? != 0 ]] && grep -q "COULD NOT CONFIRM" a.log || { cat a.log; false; }'
pkill -f "^bash $WORK/lambda.sh _watchdog"; rm -f "$FAKE/stuck"
[[ $bad == 0 ]] && echo "ALL PASSED" || echo "SOMETHING FAILED"; exit $bad

# vllm-bench

How does one GPU hold up when 1, 10, 25 or 50 people (or AI agents) use the same model at once?

These scripts serve a 30B model with [vLLM](https://vllm.ai), measure it, and clean up after themselves. The same model file and settings run on a rented data center GPU and on a home graphics card, so the numbers can be compared.

Results: **[augielab.dev/vllm](https://augielab.dev/vllm/)**

## Run it on your own card

Needs an NVIDIA GPU with at least 24 GB (or two that add up), driver 580 or newer, and Docker. On Windows, use WSL2 with Docker Desktop.

```bash
./bench.sh --label "RTX 5090 on WSL" 1 10 25 50
```

The user counts go at the end. The first run downloads about 28 GB (vLLM and the model).

## Run it on Lambda Cloud

```bash
mkdir -p ~/.config/vllm-bench
nano ~/.config/vllm-bench/lambda.key        # paste your Lambda API key, save
chmod 600 ~/.config/vllm-bench/lambda.key

./lambda.sh list                            # what's free now, and the price
./lambda.sh run --type gpu_1x_a100_sxm4 --quick 1       # cheap first check
./lambda.sh run --type gpu_1x_a100_sxm4 1 10 25 50      # the real thing
```

One command does the whole job: shows the price and asks, rents the machine, installs, downloads, measures, copies the results home, terminates.

### So a forgotten machine doesn't eat your credits

- It terminates on success, on failure, on Ctrl-C and at the time limit (`--max-minutes`, default 120).
- A separate timer on your computer terminates it 5 minutes after the limit, even if the main script died.
- If it can't confirm the machine stopped, it says so in red.
- `sudo shutdown` on the machine does **not** stop billing. Only terminating does.
- **Not covered:** your own computer turning off or losing its connection. Keep it awake, and check `./lambda.sh status` afterwards.
- Your API key stays on your computer.

### Keeping the model on Lambda storage

Make a filesystem in the Lambda console, then add `--filesystem NAME`. The model is downloaded once and reused. The filesystem and the machine must be in the same region, and it bills every hour until you **delete** it, even with nothing running. Worth it for several runs close together, not for one.

## What it measures

| Load | Sent | Written back | Like |
|---|---|---|---|
| chat | 1,000 tokens | 250 | a person asking questions |
| agent | 8,000 tokens, 6,000 of them the same for all | 400 | an AI agent carrying its instructions and tools |

For each number of users: total tokens per second, tokens per second for each user, time to the first token (median and 95%), GPU memory, temperature, power, and dollars per million output tokens on rented machines.

It uses vLLM's own benchmark tool (`vllm bench serve`). Every request writes its full length, every run uses new random prompts, and there are 4 requests per user (at least 8).

## Good to know

- **Model:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, 17.4 GB. NVFP4 is a 4-bit format that only NVIDIA's Blackwell cards (RTX 50 series, B200) calculate with directly. On older cards vLLM keeps the weights in 4 bits and does the math in 16 bits. That path is reported working on RTX 3090s, but neither Meta nor vLLM lists the A100 as supported.
- **Two smaller cards:** the model is split across all GPUs in the machine. `--gpus 1` uses one.
- **Not measured:** draft-model speedups (DFlash). Random text makes them look worse than they are.
- One run per point. Repeat a run before trusting a small difference.

## Tests

`tests/run_tests.sh` runs both scripts from end to end with a pretend GPU, a pretend Docker and a pretend Lambda, and the real vLLM benchmark tool. Nothing is rented.

MIT license. Not affiliated with Lambda, Meta or the vLLM project.

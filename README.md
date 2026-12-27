# vllm-bench

How does one GPU hold up when 1, 10, 25 or 50 people (or AI agents) use the same model at once?

These scripts serve a 30B model with [vLLM](https://vllm.ai), measure it, and clean up after themselves. The same model file and settings are used on every machine, rented or at home, so the numbers can be compared. That makes it a test of the same file on every card, not of each card at its best.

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

- It terminates on success, on failure, on Ctrl-C, at the time limit (`--max-minutes`, default 120), and when the output is piped to a program that quits.
- A separate timer on your computer starts before the machine is rented. It finds the machine by its unique name and terminates it 5 minutes after the limit, even if the main script died. It tries every minute until Lambda confirms, for up to a day. It stops early only if the machine has been missing from a readable list for 10 minutes.
- If Lambda's answer to the launch is lost or makes no sense, it looks for that name for 2 minutes and terminates what it finds.
- It says "Terminated" only if Lambda showed that machine on your account and it is now terminating, or gone after a terminate call that Lambda accepted. If it can't confirm that, it says so in red.
- A new machine can drop connections while it finishes starting. The script waits until it has answered 3 more times in a row, then retries each step (Docker setting, folder, copy, start) for up to 3 minutes if the connection drops. If the Docker setting still can't be applied, it warns and carries on. If the folder, copy or start still fails, it gives up and terminates the machine, even if the benchmark had just started. The benchmark is never started twice.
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

For each number of users: total tokens per second, tokens per second for each user, time to the first token (median and 95%), GPU memory reserved, temperature, power, and dollars per million output tokens on rented machines.

- **Memory reserved** is what vLLM claims for itself: about 90% of the card, whatever the load. It isn't what the model needs.
- **Cost** is the hourly price divided by the tokens written, as if the machine were this busy the whole hour. Tokens read are not counted separately. Starting up, downloads, idle time and tax are left out.

It uses vLLM's own benchmark tool (`vllm bench serve`). Every request writes its full length, every run uses new random prompts, and there are 4 requests per user (at least 8).

## Good to know

- **Model:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, 17.4 GB. NVFP4 is a 4-bit format that only NVIDIA's Blackwell cards (RTX 50 series, B200) calculate with directly. This file asks for that in its feed-forward layers only. Its attention layers and output layer are stored in 4 bits, but their activations stay in 16. On older cards vLLM keeps the weights in 4 bits and does the math in 16 bits. That path ("Marlin") worked on an A100 and is reported working on RTX 3090s, but Meta lists this file for Blackwell cards only. `result.json` records which path vLLM used: `native`, `marlin`, `humming` (what it chose on an H100), `native+humming` (native for some layers and Humming for the others, what it chose on an RTX 5090), `emulation`, or `null` if its log doesn't say.
- **If the container loses the GPU:** on some machines a system reload cuts a running container off from the GPU ([NVIDIA's explanation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/troubleshooting.html)). If that happens while the server starts, `bench.sh` tries once more with a new container and `result.json` says so (`gpu_lost_retries`). On rented machines only, `lambda.sh` also applies NVIDIA's workaround to Docker first. `bench.sh` never does that on your own computer. `docker.txt` in the results has the details.
- **CUDA not ready (error 802):** a rented machine with linked cards can start before NVIDIA's Fabric Manager is ready, or with it broken. `bench.sh` checks this before it downloads the model, tries for up to 3 minutes, then stops with a clear message. The state of the service is in `docker.txt`. It never restarts or changes anything there.
- **A card that runs too hot:** a badly cooled card slows itself down, and on a rented machine you can get one. `--max-temp 85` stops the run after the first test if a card reached 85 °C in it. It's off unless you ask for it. After such a stop there is no `result.json`, only the raw files. In later tests it only warns. If the driver can tell, `result.json` also says how much of each test a card was slowed by heat (`heat_slowdown_pct`, worst card), and `summary.md` warns about it.
- **Which cards were used:** `docker.txt` also has each GPU's UUID, serial number and PCI address, so a rental company can find a bad card. They aren't in `result.json` or `summary.md`. Don't share `docker.txt` publicly.
- **Several cards:** the model is split across all GPUs in the machine. `--gpus 1` uses one. `--copies 2` runs two separate copies instead and shares the GPUs between them, so on two cards each gets a whole copy (the model has to fit on one). vLLM sends each request to the copy with the fewest unfinished ones. With 1 user both are always free, so one copy can get most or all of the requests; that isn't a fault. vLLM also starts one front-end process per copy instead of one in total. We keep that default, so it is part of what the test compares. `result.json` records the number of copies and how many requests each one finished, including the few extra ones the benchmark tool sends first. Without `--label`, the name ends in ", 2 copies", so it can't replace the split run when you publish it.
- **Not measured:** draft-model speedups (DFlash). Random text makes them look worse than they are.
- One run per point. Repeat a run before trusting a small difference.

## Tests

`tests/run_tests.sh` runs both scripts from end to end with a pretend GPU, a pretend Docker and a pretend Lambda, and the real vLLM benchmark tool. Nothing is rented.

MIT license. Not affiliated with Lambda, Meta or the vLLM project.

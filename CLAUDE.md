# Rules for Claude Code

- `lambda.sh run` **spends money**. Show the type, region, price and time limit, and wait for a yes in the chat. That yes is for one run. Then start it with `ASSUME_YES=1` inside `tmux`, so it survives this session closing.
- After every Lambda run, check `./lambda.sh status` and say whether anything is still billing.
- Never print, copy or commit the API key. It belongs in `~/.config/vllm-bench/lambda.key`.
- Never invent, round up or fill in a result. Numbers come from `result.json`. Say it if requests failed or a run was cut short.
- Never publish a `--quick` run.
- Keep the model, settings and loads the same on every machine. If one has to change for a card, say so on the page.
- After changing a script: `shellcheck -S warning *.sh`, then `tests/run_tests.sh`.
- After any change to the scripts or the /vllm/ page, commit it to a branch and have the fable-reviewer agent check it. Fix what it finds and repeat, up to 3 rounds. Then give Mark one report and wait for him to type merge.

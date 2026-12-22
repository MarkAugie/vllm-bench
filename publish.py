#!/usr/bin/env python3
"""Copy a finished result into the AugieLab website folder.   ./publish.py results/<run> ~/projects/augielab
Running it again for a machine with the same label replaces the old result."""
import json, pathlib, re, sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
run, site = pathlib.Path(sys.argv[1]).expanduser(), pathlib.Path(sys.argv[2]).expanduser() / "vllm" / "results"
d = json.loads((run / "result.json").read_text())
if d["quick"]:
    sys.exit("This was a --quick check. Do a full run before publishing.")
if not d["runs"] or any(r["failed"] for r in d["runs"]):
    sys.exit("Not publishing: there are no runs, or some requests failed. Look at summary.md first.")
if not site.is_dir():
    sys.exit(f"{site} not found. Is that the augielab folder, on the right branch?")
name = re.sub(r"[^a-z0-9]+", "-", d["label"].lower()).strip("-") + ".json"
(site / name).write_text(json.dumps(d, indent=1) + "\n")
index = site / "index.json"
files = json.loads(index.read_text())
if name not in files:
    files.append(name)          # new machines go last, so colors on the page never change
index.write_text(json.dumps(files, indent=1) + "\n")
print(f"Added {site / name}\nNow commit and push it in the augielab repo.")

import json
from pathlib import Path

log_p = Path(r"D:\Research\results\icml_v6\C055_thinking_mode\v1_timeout\small-model-c055-thinking-mode.log")
log = json.loads(log_p.read_text(encoding="utf-8"))
milestones = []
for e in log:
    d = e.get("data", "")
    if any(tok in d for tok in ("[C055", "Traceback", "Error:", "C055 THINKING")):
        milestones.append((round(e.get("time", 0.0), 1), d.strip()))
for t, msg in milestones:
    print(f"{t:8.1f}s | {msg}")
print("TOTAL LOG ENTRIES:", len(log), "LAST TIME:", round(log[-1].get("time", 0.0), 1))
print("LAST MSG:", log[-1].get("data", "")[:300])

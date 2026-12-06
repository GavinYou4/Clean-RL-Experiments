from pathlib import Path
import re
from statistics import mean, stdev

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
BUDGET = 499_712
BIN_SIZE = 10_000
EPISODE = re.compile(r"global_step=(\d+),\s*episodic_return=\[?([\d.eE+-]+)")


def read_seed(path):
    """Average episode returns within each 10,000-step window for one seed."""
    bins = {}
    for line in path.read_text().splitlines():
        match = EPISODE.search(line)
        if match:
            step = int(match.group(1))
            reward = float(match.group(2))
            end = min(((step - 1) // BIN_SIZE + 1) * BIN_SIZE, BUDGET)
            bins.setdefault(end, []).append(reward)

    if not bins:
        raise ValueError(f"No episode returns found in {path}")

    return {end: mean(rewards) for end, rewards in bins.items()}


fig, ax = plt.subplots(figsize=(11, 6))

for steps in (32, 64, 128, 256, 512):
    name = "baseline" if steps == 128 else f"rollout{steps}"
    paths = [LOGS / name / f"{name}-seed{seed}.log" for seed in range(1, 6)]

    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        print(f"Skipping logs/{name}/ — missing {', '.join(missing)}")
        continue

    seeds = [read_seed(path) for path in paths]
    # Compare windows where every seed recorded at least one completed episode.
    x = sorted(set.intersection(*(set(seed) for seed in seeds)))
    if not x:
        print(f"Skipping logs/{name}/ — no shared windows across all five seeds")
        continue

    windows = [[seed[end] for seed in seeds] for end in x]
    y = [mean(values) for values in windows]
    spread = [stdev(values) for values in windows]

    line, = ax.plot(x, y, label=f"{4 * steps:,} transitions ({steps} steps/env)")
    ax.fill_between(
        x,
        [m - s for m, s in zip(y, spread)],
        [m + s for m, s in zip(y, spread)],
        color=line.get_color(),
        alpha=0.12,
    )

if not ax.lines:
    raise SystemExit(f"No settings could be plotted. Check the messages above and {LOGS}.")

ax.set(
    title="CartPole PPO learning curves by rollout batch size",
    xlabel="Environment steps",
    ylabel="Mean episode return",
)
ax.ticklabel_format(style="plain", axis="x")
ax.grid(alpha=0.2)
ax.legend(title="Rollout batch size")
fig.tight_layout()

output = ROOT / "cartpole-rollout-sweep.png"
fig.savefig(output, dpi=180)
print(f"Saved {output}")
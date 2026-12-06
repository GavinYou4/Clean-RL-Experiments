from collections import defaultdict
from pathlib import Path
import re
from statistics import mean, stdev

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
BIN_SIZE = 10_000
BUDGET = 499_712
EPISODE = re.compile(
    r"global_step=(\d+),\s*episodic_return=\s*\[?\s*([\d.eE+-]+)"
)


def read_seed(path, step_offset):
    bins = defaultdict(list)
    for line in path.read_text().splitlines():
        match = EPISODE.search(line)
        if match:
            # DQN logs a zero-based step index. PPO logs transitions collected.
            step = int(match.group(1)) + step_offset
            window = (step - 1) // BIN_SIZE
            bins[window].append(float(match.group(2)))

    if not bins:
        raise ValueError(f"No episode returns found in {path}")
    return {window: mean(returns) for window, returns in bins.items()}


fig, ax = plt.subplots(figsize=(10, 5))
for label, folder, prefix, offset in [
    ("PPO baseline", "baseline", "baseline", 0),
    ("DQN", "dqn", "dqn", 1),
]:
    seeds = [
        read_seed(ROOT / "logs" / folder / f"{prefix}-seed{seed}.log", offset)
        for seed in range(1, 6)
    ]

    # Give every seed equal weight, even if one finished more episodes.
    windows = sorted(set.intersection(*(set(seed) for seed in seeds)))
    if not windows:
        raise ValueError(f"No shared windows across the five {label} logs")

    x = [min((w + 1) * BIN_SIZE, BUDGET) for w in windows]
    returns = [[seed[w] for seed in seeds] for w in windows]
    y = [mean(values) for values in returns]
    spread = [stdev(values) for values in returns]

    line, = ax.plot(x, y, label=label, linewidth=2)
    ax.fill_between(
        x,
        [m - s for m, s in zip(y, spread)],
        [m + s for m, s in zip(y, spread)],
        color=line.get_color(),
        alpha=0.15,
    )

ax.set(
    title="CartPole-v1: DQN vs. PPO baseline (5 seeds each)",
    xlabel="Environment steps",
    ylabel="Mean episode return per 10,000-step window",
)
ax.ticklabel_format(style="plain", axis="x")
ax.grid(alpha=0.2)
ax.legend()
fig.tight_layout()

output = ROOT / "cartpole-dqn-vs-ppo.png"
fig.savefig(output, dpi=180)
print(f"Saved {output}")
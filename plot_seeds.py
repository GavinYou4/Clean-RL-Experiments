from pathlib import Path
import re

import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
bin_size = 10_000
episode = re.compile(r"global_step=(\d+),\s*episodic_return=\[?([\d.eE+-]+)\]?")

fig, ax = plt.subplots(figsize=(10, 5))

for seed in range(1, 6):
    log = folder / f"baseline-seed{seed}.log"
    bins = {}

    for line in log.read_text().splitlines():
        match = episode.search(line)
        if match:
            step = int(match.group(1))
            reward = float(match.group(2))
            bin_end = ((step - 1) // bin_size + 1) * bin_size
            bins.setdefault(bin_end, []).append(reward)

    if not bins:
        raise ValueError(f"No episode returns found in {log.name}")

    steps = sorted(bins)
    means = [sum(bins[s]) / len(bins[s]) for s in steps]
    ax.plot(steps, means, label=f"Seed {seed}")

ax.set(
    title="CartPole-v1 PPO · Five baseline seeds",
    xlabel="Environment steps",
    ylabel="Mean episode return per 10,000 steps",
    ylim=(0, 510),
)
ax.ticklabel_format(style="plain", axis="x")
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()

output = folder / "cartpole-five-seeds.png"
fig.savefig(output, dpi=180)
print(f"Saved {output}")
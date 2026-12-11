"""Probability of measuring a marked element vs. number of Grover iterations.

Runs the circuit from grovers.py for k = 0..MAX_ITERATIONS iterations and
compares the measured success rate with the theoretical
P(k) = sin^2((2k + 1) * theta),  sin(theta) = sqrt(M / N),
whose first peak sits at k = pi / (4 * theta) - 1/2.
"""

import math
import random

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

from grovers import optimal_iterations, run

NUM_QUBITS = 8
NUM_MARKED = 10
MAX_ITERATIONS = 25
SHOTS = 4096
SEED = 1234

BLUE = "#257de0"
ORANGE = "#f47230"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e6e6e6"


def main():
    num_states = 1 << NUM_QUBITS
    marked = sorted(random.Random(SEED).sample(range(num_states), NUM_MARKED))
    marked_bits = {format(s, f"0{NUM_QUBITS}b") for s in marked}

    theta = math.asin(math.sqrt(NUM_MARKED / num_states))
    k_peak = math.pi / (4 * theta) - 0.5            # exact continuous peak
    k_opt = optimal_iterations(NUM_QUBITS, NUM_MARKED)

    ks = np.arange(MAX_ITERATIONS + 1)
    measured = []
    for k in ks:
        counts, _ = run(NUM_QUBITS, marked, shots=SHOTS, iterations=int(k))
        hits = sum(c for b, c in counts.items() if b in marked_bits)
        measured.append(hits / SHOTS)
        print(f"k={k:2d}  measured={measured[-1]:.4f}  theory={math.sin((2*k+1)*theta)**2:.4f}")
    measured = np.array(measured)
    stderr = np.sqrt(measured * (1 - measured) / SHOTS)

    k_fine = np.linspace(0, MAX_ITERATIONS, 600)
    theory = np.sin((2 * k_fine + 1) * theta) ** 2

    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
    ax.plot(k_fine, theory, color=BLUE, lw=2, label=r"Theory  $\sin^2((2k+1)\theta)$", zorder=2)
    ax.errorbar(ks, measured, yerr=stderr, fmt="o", ms=6, color=ORANGE, mec="white", mew=1.5,
                ecolor=ORANGE, elinewidth=1, capsize=0, label=f"Simulated ({SHOTS} shots)", zorder=3)

    ax.axvline(k_peak, color=TEXT_SECONDARY, lw=1, ls="--", zorder=1,
               label=rf"Exact peak $\frac{{\pi}}{{4\theta}} - \frac{{1}}{{2}} = {k_peak:.2f}$  (best integer k = {k_opt})")

    ax.set_xlim(-0.5, MAX_ITERATIONS + 0.5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Grover iterations k")
    ax.set_ylabel("P(measure a marked element)")
    ax.set_title(f"Grover search: n = {NUM_QUBITS} qubits (N = {num_states}), M = {NUM_MARKED} marked",
                 loc="left", pad=48)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.tick_params(axis="x", which="minor", length=2.5, color=TEXT_SECONDARY)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)

    fig.tight_layout()
    out = "success_vs_iterations.png"
    fig.savefig(out)
    print(f"\nMarked states: {marked}")
    print(f"theta = {theta:.4f} rad, continuous peak k = {k_peak:.2f}, "
          f"optimal integer k = {k_opt}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

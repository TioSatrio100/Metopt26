import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from functions import functions
from run import METHODS, THRESHOLD, TITLES, computer_info, md_table, run_once, runs_table, summarize


def grid(fn):
    (a1, b1), (a2, b2) = fn["bounds"]
    X, Y = np.meshgrid(np.linspace(a1, b1, 300), np.linspace(a2, b2, 300))
    Z = np.array([[fn["f"]((x, y)) for x, y in zip(rx, ry)] for rx, ry in zip(X, Y)])
    return X, Y, Z


def contour(ax, fn, X, Y, Z):
    ax.contourf(X, Y, np.log10(Z - Z.min() + 1), levels=40, cmap="viridis")
    m = np.array(fn["x_min"])
    ax.scatter(m[:, 0], m[:, 1], marker="*", s=160, c="red", edgecolors="white", zorder=3)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"img/{name}.png", dpi=130)
    plt.close(fig)


def lg(values):
    return np.log10(np.maximum(values, 1e-32))


def summary_table(res):
    f = np.array([r["f"] for r in res])
    e = np.array([r["err"] for r in res])
    row = [f"{f.min():.3e}", f"{np.median(f):.3e}", f"{f.max():.3e}", f"{np.mean(e < THRESHOLD):.2f}",
           f"{np.mean([r['time'] for r in res]):.3f}", f"{np.mean([r['nfe'] for r in res]):.0f}"]
    return md_table(["Лучшее f", "Медиана f", "Худшее f", "Доля успехов", "Среднее время, с", "Среднее NFE"], [row])


def comparison_table(results):
    s = {m: summarize(r) for m, r in results.items()}
    for m, r in results.items():
        s[m]["Медиана lg e"] = f"{np.median(lg([x['err'] for x in r])):.2f}"
    keys = list(s["hybrid"])
    return md_table(["Метрика"] + [TITLES[m] for m in s], [[k] + [s[m][k] for m in s] for k in keys])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="himmelblau")
    ap.add_argument("--runs", type=int, default=30)
    a = ap.parse_args()
    name = a.func.split("~")[0]
    if name not in functions:
        raise SystemExit(f"Неизвестная функция: {a.func}")
    fn = functions[name]
    os.makedirs("img", exist_ok=True)
    seeds = range(1, a.runs + 1)
    res = {m: [run_once(fn, m, s) for s in seeds] for m in METHODS}

    for m in METHODS:
        print(f"### {TITLES[m]}: запуски\n\n{runs_table(res[m])}\n")
    print(f"### Гибрид: сводка\n\n{summary_table(res['hybrid'])}\n")
    print(f"### Сравнение методов\n\n{comparison_table(res)}\n\n{computer_info()}")

    X, Y, Z = grid(fn)

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, Z, cmap="viridis", linewidth=0)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    save(fig, "surface")

    first = res["hybrid"][0]
    fig, ax = plt.subplots(figsize=(6, 5.5))
    contour(ax, fn, X, Y, Z)
    P = np.array([x for _, x in first["path"]])
    ax.plot(P[:, 0], P[:, 1], "-o", c="orange", ms=3, lw=1, label="лучшее решение")
    if first["snapshots"]:
        S = first["snapshots"][0][1]
        ax.scatter(S[:, 0], S[:, 1], s=14, c="white", edgecolors="black", label="архив ACOR (1-я итерация)")
    found = np.array(first["minima"])
    if len(found):
        ax.scatter(found[:, 0], found[:, 1], s=130, facecolors="none", edgecolors="white", lw=2, zorder=4,
                   label=f"найдено минимумов: {len(found)}")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "contour")

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    axs[0].plot(lg(first["history"]), c="black")
    for nfe, label in first["switches"]:
        if nfe <= 1500:
            axs[0].axvline(nfe, ls="--", lw=0.8, c="red" if label == "NM" else "gray")
    axs[0].set_xlim(0, 1500)
    axs[0].set_title("Гибрид, seed=1 (красное: переход к NM, серое: к ACOR)")
    for m in METHODS:
        axs[1].plot(np.median([lg(r["history"]) for r in res[m]], axis=0), label=TITLES[m])
    axs[1].axhline(np.log10(THRESHOLD), ls="--", c="red", lw=0.8)
    axs[1].set_title("Медиана lg e по запускам")
    axs[1].legend()
    for ax in axs:
        ax.set_xlabel("NFE")
        ax.set_ylabel("lg e")
    save(fig, "convergence")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot([lg([r["err"] for r in res[m]]) for m in METHODS])
    ax.set_xticks([1, 2, 3], [TITLES[m] for m in METHODS])
    ax.axhline(np.log10(THRESHOLD), ls="--", c="red", label="порог 1e-4")
    ax.set_ylabel("lg e")
    ax.legend()
    save(fig, "boxplot")


if __name__ == "__main__":
    main()
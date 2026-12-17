import argparse
import platform
import time

import numpy as np

import optimizer
from functions import functions

METHODS = {"hybrid": optimizer.optimize, "acor": optimizer.optimize_acor, "nm": optimizer.optimize_nm}
TITLES = {"hybrid": "Гибрид", "acor": "ACOR", "nm": "Нелдер–Мид"}
THRESHOLD = 1e-4


def run_once(fn, method, seed, max_nfe=10000):
    t0 = time.perf_counter()
    r = METHODS[method](fn["f"], fn["bounds"], max_nfe=max_nfe, seed=seed, constraints=fn["constraints"])
    r["time"] = time.perf_counter() - t0
    r["seed"] = seed
    r["err"] = abs(r["f"] - fn["f_min"])
    hit = np.nonzero(np.abs(r["history"] - fn["f_min"]) < THRESHOLD)[0]
    r["hit"] = int(hit[0]) + 1 if len(hit) else max_nfe
    return r


def md_table(headers, rows):
    lines = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def runs_table(res):
    rows = [[r["seed"], f"{r['x'][0]:.6f}", f"{r['x'][1]:.6f}", f"{r['f']:.3e}", f"{r['err']:.3e}",
             f"{r['time']:.3f}", r["nfe"]] for r in res]
    return md_table(["seed", "x1*", "x2*", "f(x*)", "ошибка", "время, с", "NFE"], rows)


def summarize(res):
    f = np.array([r["f"] for r in res])
    e = np.array([r["err"] for r in res])
    return {
        "Лучшее f": f"{f.min():.3e}",
        "Худшее f": f"{f.max():.3e}",
        "Средняя ошибка": f"{e.mean():.3e}",
        "Медианная ошибка": f"{np.median(e):.3e}",
        "Доля успешных запусков": f"{np.mean(e < THRESHOLD):.2f}",
        "Среднее время, с": f"{np.mean([r['time'] for r in res]):.3f}",
        "Среднее NFE": f"{np.mean([r['nfe'] for r in res]):.0f}",
        "Медиана NFE до порога": f"{np.median([r['hit'] for r in res]):.0f}",
        "Среднее число найденных минимумов": f"{np.mean([len(r['minima']) for r in res]):.2f}",
    }


def compare_table(results):
    s = {m: summarize(r) for m, r in results.items()}
    return md_table(["Метрика"] + [TITLES[m] for m in s],
                    [[k] + [s[m][k] for m in s] for k in s["hybrid"]])


def computer_info():
    return (f"Компьютер: {platform.processor() or platform.machine()}, {platform.platform()}, "
            f"Python {platform.python_version()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--func", default="himmelblau", choices=list(functions))
    ap.add_argument("--method", default="hybrid", choices=list(METHODS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--max-nfe", type=int, default=10000)
    a = ap.parse_args()
    fn = functions[a.func]
    res = [run_once(fn, a.method, a.seed + i, a.max_nfe) for i in range(a.runs)]
    print(runs_table(res))
    print()
    for x in res[0]["minima"]:
        print(f"минимум: ({x[0]:.6f}, {x[1]:.6f})")
    print(computer_info())


if __name__ == "__main__":
    main()

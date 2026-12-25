"""
Measure what happens as the number of stops grows.

Run: python experiment.py quality     MST tour length compared with brute force
     python experiment.py time        running time and memory

Results go to results/*.csv. The random seed is fixed, so tour lengths repeat
exactly; times and memory depend on the computer.
"""

import csv
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import mall_tsp as mall

RESULTS = Path(__file__).parent / "results"


def random_mall(n, rng):
    """Distances between n random stops in a made-up mall, 300 m x 200 m with 3 floors.

    Used for timing, because KL East Mall has too few shops for large n. Walking is along the
    length and the width, plus 20 m for each floor changed, which is always a metric.
    """
    stops = [(rng.randint(0, 300), rng.randint(0, 200), 20 * rng.randint(0, 2)) for _ in range(n)]
    return [[sum(abs(p - q) for p, q in zip(a, b)) for b in stops] for a in stops]


def random_trip(n, rng):
    """Distances for a random list of n - 1 shops in KL East Mall, plus the entrance."""
    shops = [shop for shop in mall.SHOPS if shop != mall.ENTRANCE]
    return mall.distance_matrix(mall.build_mall(), [mall.ENTRANCE] + rng.sample(shops, n - 1))


def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def quality(trials=100):
    """MST tour length divided by the shortest tour (brute force), for trips in KL East Mall."""
    rng = random.Random(2026)
    rows = []
    for n in range(4, 11):
        ratios = []
        for _ in range(trials):
            d = random_trip(n, rng)
            shortest = mall.tour_length(d, mall.brute_force(d))
            ratios.append(mall.tour_length(d, mall.approx_tour(d)) / shortest)
        rows.append({"n": n, "mean": round(statistics.mean(ratios), 4), "worst": round(max(ratios), 4),
                     "same_as_shortest": ratios.count(1)})
        print(rows[-1], flush=True)
    save("quality.csv", rows)


def measure(function, d, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(d)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def peak_memory_kb(function, d):
    tracemalloc.start()
    function(d)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1024


def timing():
    """Median time of 3 runs, and peak working memory without the distance matrix."""
    rng = random.Random(2026)
    rows = []
    for method, function, sizes, memory_limit in [
        ("brute_force", mall.brute_force, [4, 5, 6, 7, 8, 9, 10, 11], 9),
        ("mst", mall.approx_tour, [4, 5, 6, 7, 8, 9, 10, 11, 20, 50, 100, 200, 500, 1000, 2000], 2000),
    ]:
        for n in sizes:
            d = random_mall(n, rng)
            row = {"method": method, "n": n, "seconds": f"{measure(function, d):.6g}",
                   "peak_kb": f"{peak_memory_kb(function, d):.1f}" if n <= memory_limit else "",
                   "tour_over_tree": ""}
            if method == "mst":
                # The tree is never longer than the shortest tour, so this is an upper limit on the ratio.
                tree = mall.tree_length(mall.prim_mst(d))
                row["tour_over_tree"] = f"{mall.tour_length(d, function(d)) / tree:.3f}"
            rows.append(row)
            print(row, flush=True)
    save("time.csv", rows)


if __name__ == "__main__":
    jobs = {"quality": quality, "time": timing}
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        raise SystemExit(__doc__)
    jobs[sys.argv[1]]()

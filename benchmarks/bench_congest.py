"""Benchmark tables for congest-lab (exact values, no sampling).

Run:  python3 benchmarks/bench_congest.py
"""

import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from congest_lab.core import (  # noqa: E402
    all_connected_graphs, barbell_graph, bfs_pipeline_time,
    colouring_expectations, comparator_pseudoflow, complete_bipartite,
    complete_graph, cycle_graph, eccentricity, edge_connectivity,
    fractional_tree_packing, grid_graph, guessing_cost, hypercube_graph,
    lemma32_paths, lemma_b1_holds, lower_bounds, opt_broadcast,
    opt_multi_source, path_graph, petersen_graph, pseudoflow_lp,
    schedule_paths, star_graph, subgradient_descent, tau, tau_profile,
    tree_packing,
)

FAMS = [
    ("path10", path_graph(10)),
    ("cycle10", cycle_graph(10)),
    ("K8", complete_graph(8)),
    ("star6", star_graph(6)),
    ("grid3x3", grid_graph(3, 3)),
    ("Q3", hypercube_graph(3)),
    ("barbell4+4", barbell_graph(4, 4)),
    ("K4,4", complete_bipartite(4, 4)),
    ("petersen", petersen_graph()),
]


def table(title):
    print(f"\n## {title}")


def main():
    t0 = time.time()

    table("1. tau vs OPT vs BFS pipeline (families, k=2..4)")
    print("graph        k=2 tau/OPT/BFS   k=3 tau/OPT/BFS   k=4 tau/OPT/BFS")
    for name, (e, n) in FAMS:
        cells = []
        for k in (2, 3, 4):
            cells.append(f"{tau(e, n, 0, k)}/{opt_broadcast(e, n, 0, k)}"
                         f"/{bfs_pipeline_time(e, n, 0, k)}")
        print(f"{name:12s} " + "   ".join(f"{c:16s}" for c in cells))

    table("2. Exhaustive n=5: OPT - tau gap distribution (728 graphs)")
    for k in (2, 3, 4):
        gaps = Counter()
        weak = Fraction(0)
        for e in all_connected_graphs(5):
            ta = tau(e, 5, 0, k)
            gaps[opt_broadcast(e, 5, 0, k) - ta] += 1
            lb = lower_bounds(e, 5, 0, k)
            classic = max(lb["diam_over_2"], lb["k_over_mu"])
            weak = max(weak, Fraction(ta, 1) / classic)
        print(f"k={k}: gaps={sorted(gaps.items())} "
              f"max tau/max(diam/2,k/mu)={weak} ({float(weak):.2f})")

    table("3. Equation (8) slack: tau vs max{R,ceil(k/deg s)} and R+k-1")
    for name, (e, n) in FAMS:
        k = 4
        R = eccentricity(e, n, 0)
        deg = sum(1 for u, v in e if u == 0 or v == 0)
        lo = max(R, -(-k // deg))
        print(f"{name:12s} lo={lo} tau={tau(e, n, 0, k)} hi={R + k - 1}")

    table("4. Classical lower bounds at k=6 (exact Fractions)")
    for name, (e, n) in FAMS:
        lb = lower_bounds(e, n, 0, 6)
        print(f"{name:12s} diam/2={lb['diam_over_2']} k/mu={lb['k_over_mu']} "
              f"R={lb['eccentricity_R']} k/deg(s)={lb['k_over_deg_s']} "
              f"tau={tau(e, n, 0, 6)}")

    table("5. Time-expanded cut profile min_v C_T(s,v)")
    for name, (e, n), k in [("K6", complete_graph(6), 5),
                            ("C8", cycle_graph(8), 4),
                            ("barbell3+3", barbell_graph(3, 3), 4),
                            ("Q3", hypercube_graph(3), 4)]:
        prof = [min(tau_profile(e, n, 0, T)) for T in range(9)]
        print(f"{name:12s} tau(k={k})={tau(e, n, 0, k)} profile={prof}")

    table("6. Lemma B.1 slack, exhaustive n=5, k=3, T=tau")
    slacks = Counter()
    for e in all_connected_graphs(5):
        holds, worst = lemma_b1_holds(e, 5, 0, 3, tau(e, 5, 0, 3))
        slacks[worst] += 1
        assert holds
    print(f"worst-slack distribution over 728 graphs: {sorted(slacks.items())}")

    table("7. Lemma 3.2 path multisets at tau_hat=tau, k=6")
    for name, (e, n) in [("K6", complete_graph(6)), ("C8", cycle_graph(8)),
                         ("grid3x3", grid_graph(3, 3)),
                         ("barbell3+3", barbell_graph(3, 3)),
                         ("K3,3", complete_bipartite(3, 3)),
                         ("Q3", hypercube_graph(3)), ("P7", path_graph(7))]:
        k = 6
        ta = tau(e, n, 0, k)
        paths = lemma32_paths(e, n, 0, k, ta)
        cong = Counter()
        for p in paths:
            for i in range(len(p) - 1):
                cong[(min(p[i], p[i + 1]), max(p[i], p[i + 1]))] += 1
        print(f"{name:12s} tau={ta} r={-(-k // ta)} paths={len(paths)} "
              f"maxlen={max(len(p) - 1 for p in paths)} (bound {4 * ta}) "
              f"congestion={max(cong.values())} (bound 4)")

    table("8. Pseudoflow LP over all colourings (k=6, H=4*tau)")
    for name, (e, n) in [("grid3x3", grid_graph(3, 3)),
                         ("Q3", hypercube_graph(3)),
                         ("C8", cycle_graph(8)),
                         ("K3,3", complete_bipartite(3, 3))]:
        k = 6
        ta = tau(e, n, 0, k)
        H, r = 4 * ta, -(-k // ta)
        paths = lemma32_paths(e, n, 0, k, ta)
        others = list(range(1, n))
        sumF = sumX = Fraction(0)
        maxdef = Fraction(0)
        worst = None
        for mask in range(1 << len(others)):
            red = {others[i] for i in range(len(others)) if (mask >> i) & 1}
            blue = set(range(n)) - red
            F, f, q, defect, vol, inj = pseudoflow_lp(e, n, red, blue, H, r)
            X, cf, cq = comparator_pseudoflow(paths, red, blue, r)
            sumF += F
            sumX += X
            maxdef = max(maxdef, defect)
            if X and (worst is None or F / X > worst):
                worst = F / X
        tot = 1 << len(others)
        print(f"{name:12s} colourings={tot} E[F*]={float(sumF / tot):.3f} "
              f"E[X]={sumX / tot} max defect={maxdef} "
              f"worst F*/X={worst} ({float(worst):.3f}, bound -3/8)")

    table("9. Colouring expectations from Lemma 3.2 paths (k=6)")
    for name, (e, n) in [("grid3x3", grid_graph(3, 3)),
                         ("Q3", hypercube_graph(3)),
                         ("C8", cycle_graph(8))]:
        k = 6
        ta = tau(e, n, 0, k)
        r = -(-k // ta)
        paths = lemma32_paths(e, n, 0, k, ta)
        exp, removed = colouring_expectations(paths, n, 0)
        print(f"{name:12s} r={r} min E[red-blue paths]={min(exp.values())} "
              f"(r/4={Fraction(r, 4)}) E[removed fraction]={removed} "
              f"({float(removed):.3f})")

    table("10. Exponential guessing overhead (k=6)")
    for name, (e, n) in FAMS:
        guesses, total, ta = guessing_cost(e, n, 0, 6)
        print(f"{name:12s} guesses={guesses} sum={total} tau={ta} "
              f"sum/tau={Fraction(total, ta)}")

    table("11. Tree packings: mu, floor(mu/2), integer, fractional, shallow")
    for name, (e, n) in [("K5", complete_graph(5)), ("K6", complete_graph(6)),
                         ("Q3", hypercube_graph(3)),
                         ("grid3x3", grid_graph(3, 3)),
                         ("C8", cycle_graph(8))]:
        mu = edge_connectivity(e, n)
        print(f"{name:12s} mu={mu} floor(mu/2)={mu // 2} "
              f"int={tree_packing(e, n)} frac={fractional_tree_packing(e, n)} "
              f"depth<=2 int={tree_packing(e, n, 2, 0)} "
              f"frac={fractional_tree_packing(e, n, 2, 0)}")

    table("12. Path scheduling makespan vs congestion bound (Lemma 3.1)")
    paths = {v: [(0, v)] for v in range(1, 6)}
    print(f"K6 direct paths S=1 k=6: makespan={schedule_paths(paths, 6)} "
          f"(OPT={opt_broadcast(*complete_graph(6), 0, 5)} at k=5)")
    paths = {}
    for v in range(1, 8):
        if v <= 4:
            paths[v] = [tuple(range(v + 1))]
        else:
            paths[v] = [tuple([0] + list(range(7, v - 1, -1)))]
    print(f"C8 BFS paths S=1 k=6: makespan={schedule_paths(paths, 6)} "
          f"(congestion 4, superround bound 4*(4+6)=40, "
          f"tau={tau(*cycle_graph(8), 0, 6)})")

    table("13. Multi-source split 1+1, exhaustive n=5, k=2")
    dist = Counter()
    worst = Fraction(0)
    for e in all_connected_graphs(5):
        single = opt_broadcast(e, 5, 0, 2)
        for t in range(1, 5):
            init = [0] * 5
            init[0] = 1
            init[t] = 2
            multi = opt_multi_source(e, 5, init, 2)
            dist[(single, multi)] += 1
            worst = max(worst, Fraction(multi, single))
    print(f"(single,multi) distribution: {sorted(dist.items())}")
    print(f"worst multi/single = {worst} (paper cites factor 2)")

    table("14. Subgradient descent gap vs H (path6, red={5}, blue={0}, r=2)")
    e, n = path_graph(6)
    for H in (2, 4, 8, 16, 32):
        Fstar = float(pseudoflow_lp(e, n, {5}, {0}, H, 2)[0])
        row = []
        for steps in (200, 2000):
            got = subgradient_descent(e, n, {5}, {0}, H, 2, steps)
            row.append(f"steps={steps} gap={got - Fstar:.4f}")
        print(f"H={H:3d} F*={Fstar:.4f} " + "  ".join(row))

    table("15. Pseudoflow path-length threshold l vs 4H (single red-blue path)")
    for length, H in [(3, 1), (4, 1), (8, 1), (8, 4), (20, 4)]:
        e, n = path_graph(length + 1)
        F = pseudoflow_lp(e, n, {length}, {0}, H, 1)[0]
        print(f"l={length:3d} H={H} l/(8H)-1/2={Fraction(length, 8 * H) - Fraction(1, 2)} "
              f"F*={F}")

    print(f"\nTotal benchmark time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

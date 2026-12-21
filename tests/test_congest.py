"""Tests for congest-lab.  Every expected value is either a closed form,
an exhaustive enumeration over all connected labelled graphs on 5 nodes,
or an exact rational computed by an independent route (brute force vs
dominance-pruned BFS, LP vs hand-computed pseudoflow)."""

import random
import unittest
from collections import Counter
from fractions import Fraction

from congest_lab.core import (
    all_connected_graphs, barbell_graph, bfs_pipeline_time,
    colouring_expectations, comparator_pseudoflow, complete_bipartite,
    complete_graph, cycle_graph, eccentricity, edge_connectivity,
    fractional_tree_packing, grid_graph, guessing_cost, hypercube_graph,
    lemma32_paths, lemma_b1_holds, lower_bounds, opt_broadcast,
    opt_bruteforce, opt_multi_source, path_graph, petersen_graph,
    pseudoflow_lp, pseudoflow_value, random_graph, schedule_paths,
    spanning_trees, star_graph, subgradient_descent, tau, tau_profile,
    tree_packing,
)


class TestOptAndTau(unittest.TestCase):
    def test_path_closed_form(self):
        # Source at one end: last packet needs (n-1) hops, pipelined.
        for n, k in [(5, 1), (5, 3), (8, 4), (10, 6)]:
            e, nn = path_graph(n)
            self.assertEqual(opt_broadcast(e, nn, 0, k), n + k - 2)
            self.assertEqual(tau(e, nn, 0, k), n + k - 2)

    def test_complete_graph_two_rounds(self):
        # The paper's example: k = n-1 packets on K_n in 2 rounds.
        for n in (4, 5, 6):
            e, nn = complete_graph(n)
            self.assertEqual(opt_broadcast(e, nn, 0, n - 1), 2)
            self.assertEqual(tau(e, nn, 0, n - 1), 2)

    def test_dominance_matches_bruteforce(self):
        rng = random.Random(7)
        graphs = [random_graph(5, 0.45, seed) for seed in range(12)]
        graphs += [cycle_graph(5), grid_graph(2, 3), star_graph(6)]
        for e, n in graphs:
            self.assertEqual(opt_broadcast(e, n, 0, 2),
                             opt_bruteforce(e, n, 0, 2))

    def test_opt_equals_tau_exhaustive_n5(self):
        # All 728 connected labelled graphs, k = 2 and k = 3.
        for k in (2, 3):
            count = 0
            for e in all_connected_graphs(5):
                count += 1
                self.assertEqual(opt_broadcast(e, 5, 0, k), tau(e, 5, 0, k))
            self.assertEqual(count, 728)

    def test_equation8_exhaustive_n5(self):
        # max{R, ceil(k/deg(s))} <= tau <= R + k - 1 (paper, eq. (8)).
        for k in (2, 3, 4):
            for e in all_connected_graphs(5):
                R = eccentricity(e, 5, 0)
                deg = sum(1 for u, v in e if u == 0 or v == 0)
                ta = tau(e, 5, 0, k)
                self.assertLessEqual(max(R, -(-k // deg)), ta)
                self.assertLessEqual(ta, R + k - 1)

    def test_classical_bounds_below_tau(self):
        fams = [complete_graph(6), cycle_graph(8), grid_graph(3, 3),
                barbell_graph(3, 3), complete_bipartite(3, 3),
                hypercube_graph(3), petersen_graph()]
        for e, n in fams:
            for k in (2, 4):
                lb = lower_bounds(e, n, 0, k)
                self.assertLessEqual(max(lb.values()), tau(e, n, 0, k))

    def test_bfs_pipeline_never_beats_opt(self):
        fams = [complete_graph(6), cycle_graph(8), grid_graph(3, 3),
                hypercube_graph(3)]
        for e, n in fams:
            self.assertGreaterEqual(bfs_pipeline_time(e, n, 0, 4),
                                    opt_broadcast(e, n, 0, 4))
        e, n = complete_graph(6)
        self.assertEqual(bfs_pipeline_time(e, n, 0, 5), 5)   # R+k-1
        self.assertEqual(opt_broadcast(e, n, 0, 5), 2)

    def test_cut_profile(self):
        e, n = complete_graph(6)
        prof = [min(tau_profile(e, n, 0, T)) for T in range(4)]
        self.assertEqual(prof, [0, 1, 6, 11])   # jump at T=2
        e, n = barbell_graph(3, 3)
        prof = [min(tau_profile(e, n, 0, T)) for T in range(8)]
        # The bridge carries one packet per round: increments of exactly 1.
        self.assertEqual(prof, [0, 0, 0, 1, 2, 3, 4, 5])

    def test_edge_connectivity_values(self):
        self.assertEqual(edge_connectivity(*complete_graph(5)), 4)
        self.assertEqual(edge_connectivity(*cycle_graph(8)), 2)
        self.assertEqual(edge_connectivity(*barbell_graph(3, 3)), 1)
        self.assertEqual(edge_connectivity(*hypercube_graph(3)), 3)


class TestPathLemmas(unittest.TestCase):
    def test_lemma_b1_exhaustive_n5(self):
        for e in all_connected_graphs(5):
            ta = tau(e, 5, 0, 3)
            holds, worst = lemma_b1_holds(e, 5, 0, 3, ta)
            self.assertTrue(holds)
            self.assertGreaterEqual(worst, 0)

    def test_lemma32_families(self):
        fams = [complete_graph(6), cycle_graph(8), grid_graph(3, 3),
                barbell_graph(3, 3), complete_bipartite(3, 3),
                hypercube_graph(3), path_graph(7)]
        for e, n in fams:
            k = 6
            ta = tau(e, n, 0, k)
            r = -(-k // ta)
            paths = lemma32_paths(e, n, 0, k, ta)
            self.assertIsNotNone(paths)
            endpoints = Counter()
            congestion = Counter()
            for p in paths:
                self.assertLessEqual(len(p) - 1, 4 * ta)
                endpoints[p[0]] += 1
                endpoints[p[-1]] += 1
                for i in range(len(p) - 1):
                    congestion[(min(p[i], p[i + 1]),
                                max(p[i], p[i + 1]))] += 1
            for v in range(1, n):
                self.assertGreaterEqual(endpoints[v], r)
            self.assertLessEqual(max(congestion.values()), 4)


class TestPseudoflow(unittest.TestCase):
    def test_hand_computed_path(self):
        # Red at distance 2 from blue, H=4, r=1: one unit of flow,
        # F = 2/(8*4) - 1/2 = -7/16, zero defect.
        e, n = path_graph(3)
        F, f, q, defect, vol, inj = pseudoflow_lp(e, n, {2}, {0}, 4, 1)
        self.assertEqual(F, Fraction(-7, 16))
        self.assertEqual(defect, 0)
        self.assertEqual(inj, 1)
        self.assertEqual(vol, 2)

    def test_path_length_threshold(self):
        # A path of length l changes F by l/(8H) - 1/2: worth injecting
        # iff l < 4H.  l=3, H=1 helps; l=8, H=1 does not.
        e, n = path_graph(4)
        F = pseudoflow_lp(e, n, {3}, {0}, 1, 1)[0]
        self.assertEqual(F, Fraction(3, 8) - Fraction(1, 2))
        e, n = path_graph(9)
        F = pseudoflow_lp(e, n, {8}, {0}, 1, 1)[0]
        self.assertEqual(F, 0)

    def test_comparator_bound_and_zero_defect(self):
        # Over sampled colourings of the 3x3 grid: F* <= F(comparator)
        # <= -3X/8, and the LP optimum always has zero defect here.
        e, n = grid_graph(3, 3)
        k = 6
        ta = tau(e, n, 0, k)
        H, r = 4 * ta, -(-k // ta)
        paths = lemma32_paths(e, n, 0, k, ta)
        others = list(range(1, n))
        for mask in range(0, 1 << len(others), 8):
            red = {others[i] for i in range(len(others)) if (mask >> i) & 1}
            blue = set(range(n)) - red
            F, f, q, defect, vol, inj = pseudoflow_lp(e, n, red, blue, H, r)
            X, cf, cq = comparator_pseudoflow(paths, red, blue, r)
            self.assertEqual(defect, 0)
            self.assertTrue(all(v <= 4 for v in f.values()))
            self.assertTrue(all(v <= r for v in q.values()))
            if X:
                self.assertLessEqual(F, pseudoflow_value(e, n, red, blue,
                                                         H, cf, cq))
                self.assertLessEqual(F, Fraction(-3 * X, 8))

    def test_colouring_expectations(self):
        e, n = hypercube_graph(3)
        k = 6
        ta = tau(e, n, 0, k)
        r = -(-k // ta)
        paths = lemma32_paths(e, n, 0, k, ta)
        exp, removed = colouring_expectations(paths, n, 0)
        # Each path contributes red-blue with probability >= 1/4.
        self.assertGreaterEqual(min(exp.values()), Fraction(r, 4))
        self.assertGreater(removed, Fraction(1, 4))
        self.assertLess(removed, Fraction(1, 2))

    def test_subgradient_gap_grows_with_H(self):
        e, n = path_graph(6)
        gaps = []
        for H in (2, 32):
            Fstar = float(pseudoflow_lp(e, n, {5}, {0}, H, 2)[0])
            got = subgradient_descent(e, n, {5}, {0}, H, 2, 2000)
            gaps.append(got - Fstar)
        self.assertGreater(gaps[0], 0)
        self.assertGreater(gaps[1], gaps[0])


class TestStructures(unittest.TestCase):
    def test_guessing_geometric(self):
        fams = [complete_graph(6), cycle_graph(8), grid_graph(3, 3),
                barbell_graph(3, 3), path_graph(9)]
        for e, n in fams:
            guesses, total, ta = guessing_cost(e, n, 0, 6)
            self.assertGreaterEqual(guesses[-1], ta)
            self.assertLess(total, 2 * guesses[-1] + guesses[0])
            if len(guesses) > 1:
                self.assertLess(guesses[-1], 2 * ta)

    def test_spanning_tree_counts(self):
        self.assertEqual(len(spanning_trees(*complete_graph(5))), 125)
        self.assertEqual(len(spanning_trees(*complete_graph(6))), 1296)

    def test_tree_packing_values(self):
        e, n = complete_graph(6)
        self.assertEqual(tree_packing(e, n), 3)          # floor(mu/2)
        e, n = hypercube_graph(3)
        self.assertEqual(tree_packing(e, n), 1)          # 12 edges, tree=7
        self.assertEqual(fractional_tree_packing(e, n), Fraction(12, 7))
        e, n = complete_graph(5)
        self.assertEqual(fractional_tree_packing(e, n), Fraction(5, 2))
        self.assertEqual(tree_packing(e, n), 2)

    def test_schedule_paths(self):
        # Direct paths only: each destination edge carries k packets.
        paths = {v: [(0, v)] for v in range(1, 6)}
        self.assertEqual(schedule_paths(paths, 6), 6)
        # Congestion: 4 destinations share the first edge of C8 BFS paths.
        paths = {}
        for v in range(1, 8):
            if v <= 4:
                paths[v] = [tuple(range(v + 1))]
            else:
                paths[v] = [tuple([0] + list(range(7, v - 1, -1)))]
        makespan = schedule_paths(paths, 6)
        self.assertEqual(makespan, 27)
        e, n = cycle_graph(8)
        self.assertEqual(opt_broadcast(e, n, 0, 4), 5)

    def test_multi_source_at_most_double(self):
        # Exhaustive n=5, k=2 split 1+1: multi <= 2 * single always,
        # and splitting sometimes hurts (multi > single).
        worst = Fraction(0)
        hurts = 0
        for e in all_connected_graphs(5):
            single = opt_broadcast(e, 5, 0, 2)
            for t in range(1, 5):
                init = [0] * 5
                init[0] = 1
                init[t] = 2
                multi = opt_multi_source(e, 5, init, 2)
                worst = max(worst, Fraction(multi, single))
                if multi > single:
                    hurts += 1
        self.assertLessEqual(worst, 2)
        self.assertEqual(worst, Fraction(3, 2))
        self.assertGreater(hurts, 0)


if __name__ == "__main__":
    unittest.main()

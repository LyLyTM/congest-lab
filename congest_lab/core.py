"""Exact small-scale laboratory for universally optimal CONGEST broadcast.

Implements, with exact arithmetic only (integers and ``Fraction``):

* OPT(G, I): the exact optimum number of CONGEST rounds for broadcasting
  ``k`` packets from a source, by breadth-first search over the joint
  packet-knowledge state (one bitmask per node).  A dominance rule (never
  idle an edge that could deliver a new packet) prunes the branching; a
  brute-force variant without the rule cross-checks it on tiny graphs.
* tau: the Emdin et al. parameter used by Emdin, Guerraoui & Paramonov,
  *Universally Optimal CONGEST Broadcast* (arXiv:2612.30928v1), defined
  through the time-expanded graph G[T]: tau is the smallest T such that
  every node v has min-cut C_T(s, v) >= k in G[T].  C_T is computed by
  exact integer max-flow.
* The classical lower bounds (diameter/2, k/mu, eccentricity, source
  degree), the BFS-tree pipeline time R + k - 1, and equation (8) of the
  paper, max{R, ceil(k/deg(s))} <= tau <= R + k - 1.
* Lemma B.1 (edge-disjoint short s-v paths) and Lemma 3.2 (many short
  low-congestion paths), checked by exact search over simple paths.
* The pseudoflow objective F(x) = def(x) + vol(x)/(8H) - inj(x)/2 of
  Section 3.3, minimised exactly by a rational simplex method, and the
  comparator bound F(x*) <= -3X/8.
* Tree packings (integer and fractional), red/blue colouring expectations
  over all colourings, exponential guessing costs, path scheduling with
  congestion, and multi-source broadcast.

Standard library only.  Nothing is sampled: every probability is an exact
``Fraction`` obtained by enumerating all colourings, and every optimum is
certified by exhaustive search, max-flow, or rational LP duality (the
simplex optimum is cross-checked against vertex enumeration on tiny
instances in the test suite).
"""

from collections import deque
from fractions import Fraction
from itertools import combinations, product
import random

__all__ = [
    "path_graph", "cycle_graph", "complete_graph", "star_graph", "grid_graph",
    "hypercube_graph", "barbell_graph", "complete_bipartite", "petersen_graph",
    "binary_tree", "all_connected_graphs", "random_graph",
    "adjacency", "distances", "diameter", "eccentricity", "edge_connectivity",
    "max_flow", "time_expanded_cut", "tau", "tau_profile",
    "opt_broadcast", "opt_bruteforce", "opt_state_count",
    "lower_bounds", "bfs_pipeline_time",
    "simple_paths", "max_edge_disjoint_short_paths", "lemma_b1_holds",
    "lemma32_paths", "pseudoflow_lp", "pseudoflow_value",
    "comparator_pseudoflow", "colouring_expectations",
    "guessing_cost", "spanning_trees", "tree_packing",
    "fractional_tree_packing", "schedule_paths", "opt_multi_source",
    "subgradient_descent",
]


# --------------------------------------------------------------------------
# Graph families.  A graph is (edges, n) with edges a tuple of (u, v), u < v.
# --------------------------------------------------------------------------

def _norm(edges):
    return tuple(sorted({(min(u, v), max(u, v)) for u, v in edges if u != v}))


def path_graph(n):
    return _norm([(i, i + 1) for i in range(n - 1)]), n


def cycle_graph(n):
    return _norm([(i, (i + 1) % n) for i in range(n)]), n


def complete_graph(n):
    return _norm([(i, j) for i in range(n) for j in range(i + 1, n)]), n


def star_graph(n):
    return _norm([(0, i) for i in range(1, n)]), n


def grid_graph(rows, cols):
    edges = []
    for i in range(rows):
        for j in range(cols):
            if i + 1 < rows:
                edges.append((i * cols + j, (i + 1) * cols + j))
            if j + 1 < cols:
                edges.append((i * cols + j, i * cols + j + 1))
    return _norm(edges), rows * cols


def hypercube_graph(d):
    return _norm([(x, x ^ (1 << i)) for x in range(1 << d)
                  for i in range(d) if not (x >> i) & 1]), 1 << d


def barbell_graph(a, b):
    """Two cliques of sizes a and b joined by a single bridge."""
    edges = [(i, j) for i in range(a) for j in range(i + 1, a)]
    edges += [(a + i, a + j) for i in range(b) for j in range(i + 1, b)]
    edges.append((a - 1, a))
    return _norm(edges), a + b


def complete_bipartite(a, b):
    return _norm([(i, a + j) for i in range(a) for j in range(b)]), a + b


def petersen_graph():
    edges = [(i, (i + 1) % 5) for i in range(5)]
    edges += [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    edges += [(i, 5 + i) for i in range(5)]
    return _norm(edges), 10


def binary_tree(height):
    n = 2 ** (height + 1) - 1
    return _norm([((i - 1) // 2, i) for i in range(1, n)]), n


def adjacency(edges, n):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    return adj


def _connected(edges, n):
    if n <= 1:
        return True
    adj = adjacency(edges, n)
    seen = {0}
    dq = deque([0])
    while dq:
        u = dq.popleft()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                dq.append(w)
    return len(seen) == n


def all_connected_graphs(n):
    """Yield every connected labelled graph on vertices 0..n-1."""
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for mask in range(1 << len(pairs)):
        edges = tuple(pairs[i] for i in range(len(pairs)) if (mask >> i) & 1)
        if _connected(edges, n):
            yield edges


def random_graph(n, p, seed):
    rng = random.Random(seed)
    while True:
        edges = _norm([(i, j) for i in range(n) for j in range(i + 1, n)
                       if rng.random() < p])
        if _connected(edges, n):
            return edges, n


def distances(edges, n, s):
    adj = adjacency(edges, n)
    dist = [-1] * n
    dist[s] = 0
    dq = deque([s])
    while dq:
        u = dq.popleft()
        for w in adj[u]:
            if dist[w] < 0:
                dist[w] = dist[u] + 1
                dq.append(w)
    return dist


def diameter(edges, n):
    return max(max(distances(edges, n, s)) for s in range(n))


def eccentricity(edges, n, s):
    """R = max distance from s (the BFS-tree depth)."""
    return max(distances(edges, n, s))


# --------------------------------------------------------------------------
# Exact integer max-flow (Dinic).
# --------------------------------------------------------------------------

def max_flow(nnodes, arcs, src, snk):
    """Maximum flow value; arcs are (u, v, capacity) with integer capacity."""
    adj = [[] for _ in range(nnodes)]

    def add(u, v, c):
        adj[u].append([v, c, len(adj[v])])
        adj[v].append([u, 0, len(adj[u]) - 1])

    for u, v, c in arcs:
        add(u, v, c)
    flow = 0
    while True:
        level = [-1] * nnodes
        level[src] = 0
        dq = deque([src])
        while dq:
            u = dq.popleft()
            for v, c, _ in adj[u]:
                if c > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    dq.append(v)
        if level[snk] < 0:
            return flow
        it = [0] * nnodes

        def dfs(u, f):
            if u == snk:
                return f
            while it[u] < len(adj[u]):
                e = adj[u][it[u]]
                if e[1] > 0 and level[e[0]] == level[u] + 1:
                    d = dfs(e[0], min(f, e[1]))
                    if d:
                        e[1] -= d
                        adj[e[0]][e[2]][1] += d
                        return d
                it[u] += 1
            return 0

        while True:
            f = dfs(src, 10 ** 9)
            if not f:
                break
            flow += f


def edge_connectivity(edges, n):
    """mu: size of a smallest edge cut (min over all s-t max-flows)."""
    if n <= 1:
        return 0
    arcs = []
    for u, v in edges:
        arcs.append((u, v, 1))
        arcs.append((v, u, 1))
    return min(max_flow(n, arcs, s, t)
               for s in range(n) for t in range(n) if s != t)


# --------------------------------------------------------------------------
# tau through the time-expanded graph (Appendix B of the paper).
# --------------------------------------------------------------------------

def time_expanded_cut(edges, n, s, v, T):
    """C_T(s, v): min cut separating (s, 0) from (v, T) in G[T].

    Arcs (u, t) -> (w, t+1) and (w, t) -> (u, t+1) of capacity 1 for each
    edge {u, w}; storage arcs (u, t) -> (u, t+1) of infinite capacity.
    By max-flow/min-cut this is also the largest number of packets that
    can be delivered to v alone within T rounds.
    """
    arcs = []
    for t in range(T):
        for u, w in edges:
            arcs.append((t * n + u, (t + 1) * n + w, 1))
            arcs.append((t * n + w, (t + 1) * n + u, 1))
        for u in range(n):
            arcs.append((t * n + u, (t + 1) * n + u, 10 ** 6))
    return max_flow((T + 1) * n, arcs, s, T * n + v)


def tau_profile(edges, n, s, T):
    """[C_T(s, v) for v != s] at a fixed horizon T."""
    return [time_expanded_cut(edges, n, s, v, T) for v in range(n) if v != s]


def tau(edges, n, s, k):
    """Smallest T with C_T(s, v) >= k for every v != s."""
    T = 0
    while True:
        if all(c >= k for c in tau_profile(edges, n, s, T)):
            return T
        T += 1


# --------------------------------------------------------------------------
# Exact OPT by BFS over joint knowledge states.
# --------------------------------------------------------------------------

def _directed(edges):
    return [(u, v) for u, v in edges] + [(v, u) for u, v in edges]


def _bfs_opt(edges, n, init, k, dominance=True):
    full = (1 << k) - 1
    if all(m == full for m in init):
        return 0, 1
    dirs = _directed(edges)
    seen = {init}
    frontier = [init]
    rounds = 0
    while frontier:
        rounds += 1
        nxt = []
        for st in frontier:
            opts = []
            for u, v in dirs:
                avail = [p for p in range(k)
                         if (st[u] >> p) & 1 and not (st[v] >> p) & 1]
                if dominance:
                    # Sending a new packet dominates idling: knowledge only
                    # grows, so every continuation stays available.
                    opts.append(avail if avail else [None])
                else:
                    held = [p for p in range(k) if (st[u] >> p) & 1]
                    opts.append(held + [None])
            for choice in product(*opts):
                lst = list(st)
                for (u, v), p in zip(dirs, choice):
                    if p is not None:
                        lst[v] |= 1 << p
                t = tuple(lst)
                if all(m == full for m in t):
                    return rounds, len(seen)
                if t not in seen:
                    seen.add(t)
                    nxt.append(t)
        frontier = nxt
    raise ValueError("broadcast impossible (disconnected graph?)")


def opt_broadcast(edges, n, s, k):
    """Exact OPT: minimum rounds to broadcast k packets from s."""
    full = (1 << k) - 1
    init = tuple(full if v == s else 0 for v in range(n))
    return _bfs_opt(edges, n, init, k, dominance=True)[0]


def opt_bruteforce(edges, n, s, k):
    """OPT without the dominance rule (idle / useless sends allowed)."""
    full = (1 << k) - 1
    init = tuple(full if v == s else 0 for v in range(n))
    return _bfs_opt(edges, n, init, k, dominance=False)[0]


def opt_state_count(edges, n, s, k):
    full = (1 << k) - 1
    init = tuple(full if v == s else 0 for v in range(n))
    return _bfs_opt(edges, n, init, k, dominance=True)[1]


def opt_multi_source(edges, n, init_masks, k):
    """Exact OPT when packets start distributed (init_masks per node)."""
    return _bfs_opt(edges, n, tuple(init_masks), k, dominance=True)[0]


def bfs_pipeline_time(edges, n, s, k):
    """Pipelining down a BFS tree: R + k - 1 rounds."""
    return eccentricity(edges, n, s) + k - 1


def lower_bounds(edges, n, s, k):
    """Classical lower bounds on OPT (and on tau), as exact Fractions."""
    deg_s = sum(1 for u, v in edges if u == s or v == s)
    mu = edge_connectivity(edges, n)
    return {
        "diam_over_2": Fraction(diameter(edges, n), 2),
        "k_over_mu": Fraction(k, mu) if mu else Fraction(0),
        "eccentricity_R": Fraction(eccentricity(edges, n, s)),
        "k_over_deg_s": Fraction(k, deg_s) if deg_s else Fraction(0),
    }


# --------------------------------------------------------------------------
# Simple paths and the path-existence lemmas.
# --------------------------------------------------------------------------

def simple_paths(edges, n, a, b, max_len=None):
    """All simple paths from a to b (as vertex tuples), length <= max_len."""
    adj = adjacency(edges, n)
    out = []

    def dfs(u, path, seen):
        if u == b:
            out.append(tuple(path))
            return
        if max_len is not None and len(path) - 1 >= max_len:
            return
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                path.append(w)
                dfs(w, path, seen)
                path.pop()
                seen.discard(w)

    dfs(a, [a], {a})
    return out


def _path_edges(path):
    return frozenset((min(path[i], path[i + 1]), max(path[i], path[i + 1]))
                     for i in range(len(path) - 1))


def max_edge_disjoint_short_paths(edges, n, s, v, max_len):
    """Largest set of pairwise edge-disjoint s-v paths of length <= max_len."""
    paths = simple_paths(edges, n, s, v, max_len)
    esets = [_path_edges(p) for p in paths]
    best = [0]

    def dfs(i, used, count):
        if count + (len(paths) - i) <= best[0]:
            return
        if i == len(paths):
            best[0] = max(best[0], count)
            return
        if not (esets[i] & used):
            dfs(i + 1, used | esets[i], count + 1)
        dfs(i + 1, used, count)

    dfs(0, frozenset(), 0)
    return best[0]


def lemma_b1_holds(edges, n, s, k, T):
    """Lemma B.1: C_T(s, v) >= k implies >= ceil(k/T) edge-disjoint s-v
    paths of length at most min(T, n-1).  Returns (holds, worst slack)."""
    need = -(-k // T)
    worst = None
    for v in range(n):
        if v == s:
            continue
        if time_expanded_cut(edges, n, s, v, T) >= k:
            got = max_edge_disjoint_short_paths(edges, n, s, v, min(T, n - 1))
            slack = got - need
            worst = slack if worst is None else min(worst, slack)
            if got < need:
                return False, worst
    return True, worst


def lemma32_paths(edges, n, s, k, tau_hat):
    """Search for the Lemma 3.2 path multiset at guess tau_hat.

    Every node v != s must be an endpoint of at least r = ceil(k/tau_hat)
    paths, every path has length at most 4*tau_hat, distinct endpoints in
    V, and congestion (paths sharing an edge) at most 4.  Exact DFS with
    memoised failures; returns the list of paths or None.
    """
    r = -(-k // tau_hat)
    max_len = 4 * tau_hat
    edge_index = {e: i for i, e in enumerate(edges)}
    types = []
    for a in range(n):
        for b in range(a + 1, n):
            for p in simple_paths(edges, n, a, b, max_len):
                types.append(p)
    # Paths incident to each node, shortest first (finds solutions fast).
    incident = [[] for _ in range(n)]
    for idx, p in enumerate(types):
        incident[p[0]].append(idx)
        incident[p[-1]].append(idx)
    for lst in incident:
        lst.sort(key=lambda i: len(types[i]))
    demand0 = tuple(0 if v == s else r for v in range(n))
    cong0 = tuple(0 for _ in edges)
    failed = set()

    def dfs(demand, cong, chosen):
        if all(d == 0 for d in demand):
            return chosen
        key = (demand, cong)
        if key in failed:
            return None
        v = next(i for i, d in enumerate(demand) if d > 0)
        for idx in incident[v]:
            p = types[idx]
            eis = [edge_index[e] for e in _path_edges(p)]
            if any(cong[i] >= 4 for i in eis):
                continue
            nd = list(demand)
            nd[p[0]] = max(0, nd[p[0]] - 1)
            nd[p[-1]] = max(0, nd[p[-1]] - 1)
            nc = list(cong)
            for i in eis:
                nc[i] += 1
            res = dfs(tuple(nd), tuple(nc), chosen + [p])
            if res is not None:
                return res
        failed.add(key)
        return None

    return dfs(demand0, cong0, [])


# --------------------------------------------------------------------------
# Exact rational LP by the simplex method (Bland's rule, two phases).
#   minimise c.x  subject to  A x = b,  0 <= x <= ub  (ub entries may be
#   None for +infinity).  All data are Fractions.
# --------------------------------------------------------------------------

def _simplex_min(c, A, b, ub):
    m = len(A)          # equality constraints
    nv = len(c)         # original variables
    # Add slack variables for upper bounds x_j <= ub_j.
    bounded = [j for j in range(nv) if ub[j] is not None]
    nslack = len(bounded)
    N = nv + nslack
    rows = []
    rhs = []
    for i in range(m):
        rows.append([Fraction(A[i][j]) for j in range(nv)]
                    + [Fraction(0)] * nslack)
        rhs.append(Fraction(b[i]))
    for t, j in enumerate(bounded):
        row = [Fraction(0)] * N
        row[j] = Fraction(1)
        row[nv + t] = Fraction(1)
        rows.append(row)
        rhs.append(Fraction(ub[j]))
    cost = [Fraction(c[j]) for j in range(nv)] + [Fraction(0)] * nslack
    M = len(rows)
    # Make rhs nonnegative.
    for i in range(M):
        if rhs[i] < 0:
            rhs[i] = -rhs[i]
            rows[i] = [-x for x in rows[i]]
    # Tableau with artificial variables for phase 1.
    # Columns: N structural + M artificial + rhs.  Basis starts artificial.
    W = N + M
    tab = []
    for i in range(M):
        row = rows[i][:] + [Fraction(1) if t == i else Fraction(0)
                            for t in range(M)] + [rhs[i]]
        tab.append(row)
    basis = [N + i for i in range(M)]

    def pivot(tab, basis, cost_row, W):
        """Run simplex iterations; cost_row is the objective to minimise,
        expressed over all W columns.  Returns optimal objective value.
        Reduced costs are maintained incrementally (Bland's rule)."""
        # rc[j] = c_j - c_B B^{-1} A_j ; objective = val + sum rc_j x_j
        rc = [cost_row[j] if j < len(cost_row) else Fraction(0)
              for j in range(W)]
        val = Fraction(0)
        for i in range(M):
            cb = cost_row[basis[i]] if basis[i] < len(cost_row) else Fraction(0)
            if cb:
                val += cb * tab[i][W]
                row = tab[i]
                rc = [r - cb * a for r, a in zip(rc, row[:W])]
        while True:
            enter = None
            for j in range(W):
                if rc[j] < 0:
                    enter = j
                    break          # Bland: smallest index
            if enter is None:
                return val
            leave = None
            best_ratio = None
            for i in range(M):
                a = tab[i][enter]
                if a > 0:
                    ratio = tab[i][W] / a
                    if (best_ratio is None or ratio < best_ratio
                            or (ratio == best_ratio and basis[i] < basis[leave])):
                        best_ratio = ratio
                        leave = i
            if leave is None:
                raise ValueError("LP unbounded")
            piv = tab[leave][enter]
            tab[leave] = [x / piv for x in tab[leave]]
            prow = tab[leave]
            for i in range(M):
                if i != leave and tab[i][enter]:
                    factor = tab[i][enter]
                    tab[i] = [x - factor * y for x, y in zip(tab[i], prow)]
            factor = rc[enter]
            if factor:
                val += factor * prow[W]
                rc = [r - factor * a for r, a in zip(rc, prow[:W])]
            basis[leave] = enter

    # Phase 1: minimise sum of artificials.
    cost1 = [Fraction(0)] * N + [Fraction(1)] * M
    val1 = pivot(tab, basis, cost1, W)
    if val1 != 0:
        raise ValueError("LP infeasible")
    # Drive any remaining artificial basics out (degenerate rows).
    for i in range(M):
        if basis[i] >= N:
            for j in range(N):
                if tab[i][j]:
                    piv = tab[i][j]
                    tab[i] = [x / piv for x in tab[i]]
                    for t in range(M):
                        if t != i and tab[t][j]:
                            factor = tab[t][j]
                            tab[t] = [x - factor * y
                                      for x, y in zip(tab[t], tab[i])]
                    basis[i] = j
                    break
    # Phase 2: forbid artificials from re-entering via huge cost is unsafe
    # with exact arithmetic; instead zero their columns' eligibility by
    # giving them cost 0 but removing them: set columns to zero and rely on
    # Bland never choosing a zero reduced-cost column... safer: shrink.
    tab = [row[:N] + [row[W]] for row in tab]
    val = pivot(tab, basis, cost, N)
    x = [Fraction(0)] * nv
    for i in range(M):
        if basis[i] < nv:
            x[basis[i]] = tab[i][N]
    return val, x


# --------------------------------------------------------------------------
# Pseudoflow (Section 3.3): F(x) = def + vol/(8H) - inj/2.
# --------------------------------------------------------------------------

def _pseudoflow_setup(edges, n, red, blue):
    """Arcs (no arc leaves a blue node) and variable layout."""
    arcs = []
    for u, v in edges:
        if u not in blue:
            arcs.append((u, v))
        if v not in blue:
            arcs.append((v, u))
    return arcs


def pseudoflow_value(edges, n, red, blue, H, f, q):
    """Exact F for arc values f (dict arc->Fraction) and injections q."""
    arcs = _pseudoflow_setup(edges, n, red, blue)
    vol = sum(f.get(a, Fraction(0)) for a in arcs)
    inj = sum(q.get(v, Fraction(0)) for v in red)
    defect = Fraction(0)
    for v in range(n):
        if v in blue:
            continue
        out = sum(f.get(a, Fraction(0)) for a in arcs if a[0] == v)
        inn = sum(f.get(a, Fraction(0)) for a in arcs if a[1] == v)
        defect += abs(out - inn - q.get(v, Fraction(0)))
    return defect + vol / (8 * H) - inj / 2


def pseudoflow_lp(edges, n, red, blue, H, r):
    """Exact minimum of F over pseudoflows: f_e in [0,4], q_v in [0,r].

    Returns (F_star, f, q, defect, vol, inj) with exact Fractions.
    """
    arcs = _pseudoflow_setup(edges, n, red, blue)
    nonblue = [v for v in range(n) if v not in blue]
    # Variables: f (per arc), q (per red), dplus, dminus (per nonblue).
    nf = len(arcs)
    red_list = sorted(red)
    nq = len(red_list)
    nd = len(nonblue)
    nv = nf + nq + 2 * nd
    c = ([Fraction(1, 8 * H)] * nf + [Fraction(-1, 2)] * nq
         + [Fraction(1)] * (2 * nd))
    ub = [Fraction(4)] * nf + [Fraction(r)] * nq + [None] * (2 * nd)
    A = []
    b = []
    for t, v in enumerate(nonblue):
        row = [Fraction(0)] * nv
        for j, (u, w) in enumerate(arcs):
            if u == v:
                row[j] += 1
            if w == v:
                row[j] -= 1
        if v in red:
            row[nf + red_list.index(v)] -= 1
        row[nf + nq + t] -= 1        # -dplus
        row[nf + nq + nd + t] += 1   # +dminus
        A.append(row)
        b.append(Fraction(0))
    val, x = _simplex_min(c, A, b, ub)
    f = {arcs[j]: x[j] for j in range(nf) if x[j]}
    q = {red_list[j]: x[nf + j] for j in range(nq) if x[nf + j]}
    vol = sum(f.values(), Fraction(0))
    inj = sum(q.values(), Fraction(0))
    defect = val - vol / (8 * H) + inj / 2
    return val, f, q, defect, vol, inj


def comparator_pseudoflow(paths, red, blue, r):
    """The comparator of Section 3.4 from a Lemma 3.2 path multiset.

    Keep red-to-blue paths (oriented red -> blue, cut at the first blue
    node), at most r starting at each red node.  Returns (X, f, q) where
    X is the number of paths kept.
    """
    f = {}
    q = {}
    kept = 0
    for p in paths:
        a, b = p[0], p[-1]
        if a in red and b in blue:
            seq = p
        elif b in red and a in blue:
            seq = p[::-1]
        else:
            continue
        # Cut at the first blue node.
        cut = next(i for i, v in enumerate(seq) if v in blue)
        seq = seq[:cut + 1]
        if q.get(seq[0], 0) >= r:
            continue
        q[seq[0]] = q.get(seq[0], Fraction(0)) + 1
        for i in range(len(seq) - 1):
            arc = (seq[i], seq[i + 1])
            f[arc] = f.get(arc, Fraction(0)) + 1
        kept += 1
    return kept, f, q


# --------------------------------------------------------------------------
# Colourings, guessing, tree packings, scheduling.
# --------------------------------------------------------------------------

def colouring_expectations(paths, n, s):
    """Exact expectations over uniform red/blue colourings (s blue, every
    other node red/blue with probability 1/2 each, independently).

    For the given Lemma 3.2 path multiset, returns per node v != s the
    expected number of paths from v (red) to a blue node, as Fractions,
    by enumerating all 2^(n-1) colourings.  Also returns the expected
    fraction of non-source nodes that are red with at least one such path.
    """
    others = [v for v in range(n) if v != s]
    exp_paths = {v: Fraction(0) for v in others}
    exp_removed = Fraction(0)
    total = 0
    for mask in range(1 << len(others)):
        red = {others[i] for i in range(len(others)) if (mask >> i) & 1}
        blue = set(range(n)) - red
        total += 1
        removed = 0
        for v in others:
            if v not in red:
                continue
            cnt = 0
            for p in paths:
                a, b = p[0], p[-1]
                if (a == v and b in blue) or (b == v and a in blue):
                    cnt += 1
            exp_paths[v] += cnt
            if cnt >= 1:
                removed += 1
        exp_removed += Fraction(removed, len(others))
    for v in others:
        exp_paths[v] /= total
    return exp_paths, exp_removed / total


def guessing_cost(edges, n, s, k):
    """Exponential guessing of tau (Section 3.1 / Appendix A).

    Guesses start at max{R, ceil(k/deg(s))} and double until reaching at
    least tau.  Returns (guesses, sum_of_guesses, tau); the sum is the
    exact analogue of the geometric-series bound < 2*tau* where tau* is
    the first successful guess.
    """
    deg_s = sum(1 for u, v in edges if u == s or v == s)
    guess = max(eccentricity(edges, n, s), -(-k // deg_s))
    t = tau(edges, n, s, k)
    guesses = []
    while True:
        guesses.append(guess)
        if guess >= t:
            break
        guess *= 2
    return guesses, sum(guesses), t


def spanning_trees(edges, n):
    """All spanning trees (as edge tuples), by subset enumeration."""
    out = []
    for combo in combinations(edges, n - 1):
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ok = True
        for u, v in combo:
            ru, rv = find(u), find(v)
            if ru == rv:
                ok = False
                break
            parent[ru] = rv
        if ok:
            out.append(combo)
    return out


def tree_depth(tree, n, s):
    return max(distances(tree, n, s))


def tree_packing(edges, n, max_depth=None, s=0):
    """Largest set of pairwise edge-disjoint spanning trees (optionally
    with depth at most max_depth from s).  Exact search: try packing
    sizes from the edge-count bound downwards, branching on trees
    disjoint from those already chosen."""
    trees = spanning_trees(edges, n)
    if max_depth is not None:
        trees = [t for t in trees if tree_depth(t, n, s) <= max_depth]
    if not trees:
        return 0
    esets = [frozenset(t) for t in trees]
    upper = min(len(edges) // (n - 1), len(trees))

    def can_pack(t, start, used, chosen):
        if chosen == t:
            return True
        # Enough edges left?
        if len(edges) - len(used) < (t - chosen) * (n - 1):
            return False
        for i in range(start, len(trees)):
            if not (esets[i] & used):
                if can_pack(t, i + 1, used | esets[i], chosen + 1):
                    return True
        return False

    for t in range(upper, 0, -1):
        if can_pack(t, 0, frozenset(), 0):
            return t
    return 0


def fractional_tree_packing(edges, n, max_depth=None, s=0):
    """Fractional tree packing value: max sum_T x_T subject to per-edge
    sum_{T ni e} x_T <= 1, x >= 0.  Exact rational LP."""
    trees = spanning_trees(edges, n)
    if max_depth is not None:
        trees = [t for t in trees if tree_depth(t, n, s) <= max_depth]
    if not trees:
        return Fraction(0)
    # Minimise -sum x_T; slacks handle the edge constraints via equality
    # rows sum_{T ni e} x_T + slack_e = 1.
    nt = len(trees)
    ne = len(edges)
    edge_index = {e: i for i, e in enumerate(edges)}
    c = [Fraction(-1)] * nt + [Fraction(0)] * ne
    ub = [None] * (nt + ne)
    A = []
    b = []
    for i, e in enumerate(edges):
        row = [Fraction(0)] * (nt + ne)
        for j, t in enumerate(trees):
            if e in t:
                row[j] = Fraction(1)
        row[nt + i] = Fraction(1)
        A.append(row)
        b.append(Fraction(1))
    val, _ = _simplex_min(c, A, b, ub)
    return -val


def schedule_paths(paths, k):
    """Greedy superround-free scheduling along fixed paths (Lemma 3.1).

    ``paths`` maps each destination v to its list of paths from a holder
    of all packets (vertex tuples starting at the holder, ending at v).
    Packet p for v travels on path p mod S_v.  Each round, each directed
    edge carries at most one packet; conflicts resolve by packet index.
    Returns the exact makespan in rounds.
    """
    # Jobs: (destination, packet, path, position index along path).
    jobs = []
    for v, plist in paths.items():
        for p in range(k):
            path = plist[p % len(plist)]
            jobs.append([v, p, path, 0])
    rounds = 0
    active = [j for j in jobs if len(j[2]) > 1]
    while active:
        rounds += 1
        used = set()
        nxt = []
        for job in sorted(active, key=lambda j: (j[1], j[0])):
            v, p, path, pos = job
            arc = (path[pos], path[pos + 1])
            if arc not in used:
                used.add(arc)
                job[3] += 1
            if job[3] < len(path) - 1:
                nxt.append(job)
        active = nxt
    return rounds


def subgradient_descent(edges, n, red, blue, H, r, steps, step0=1.0):
    """Projected subgradient descent on F (float analogue, Section 3.4).

    Returns the best F value seen.  Used only to measure how the number
    of steps to reach a target accuracy scales with H; all exact claims
    in this lab come from ``pseudoflow_lp``.
    """
    import math
    arcs = _pseudoflow_setup(edges, n, red, blue)
    red_list = sorted(red)
    f = {a: 0.0 for a in arcs}
    q = {v: 0.0 for v in red_list}

    def value(f, q):
        vol = sum(f.values())
        inj = sum(q.values())
        defect = 0.0
        for v in range(n):
            if v in blue:
                continue
            out = sum(f[a] for a in arcs if a[0] == v)
            inn = sum(f[a] for a in arcs if a[1] == v)
            defect += abs(out - inn - q.get(v, 0.0))
        return defect + vol / (8 * H) - inj / 2

    best = value(f, q)
    for t in range(1, steps + 1):
        eta = step0 / math.sqrt(t)
        sign = {}
        for v in range(n):
            if v in blue:
                continue
            out = sum(f[a] for a in arcs if a[0] == v)
            inn = sum(f[a] for a in arcs if a[1] == v)
            d = out - inn - q.get(v, 0.0)
            sign[v] = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
        for a in arcs:
            g = 1.0 / (8 * H) + sign.get(a[0], 0.0) - sign.get(a[1], 0.0)
            f[a] = min(4.0, max(0.0, f[a] - eta * g))
        for v in red_list:
            g = -0.5 - sign.get(v, 0.0)
            q[v] = min(float(r), max(0.0, q[v] - eta * g))
        best = min(best, value(f, q))
    return best

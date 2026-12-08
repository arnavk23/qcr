# This code is part of qcr.
#
# (C) Copyright Arnav Kapoor 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.


"""Exact optima of the 4-qubit (NJP) benchmark circuits by meet in the middle.

The 4-qubit Clifford group (1.2e13 elements) is too large to enumerate, but a random 300-gate word evaluates to an element
of length ~12-15, which two balls of radius 6-7 reach. For the target g = ev(c) we grow

    B(R1)  around the identity (once, shared by all targets, with distances), and
    B_g(R2) around g, h -> gamma h for gamma in Gamma (gates act by left multiplication, as in qcr.tableau),

and look for x in B_g(d2) with x in B(R1). Since Gamma = Gamma^{-1}, x = h g with |h| = d2 and |x| = d1 give
|g| <= d1 + d2, and every geodesic of g passes through every sphere around g, so

    |g| = min over matches (d1 + d2)    if |g| <= R1 + R2 + 1,

where the last layer d2 = R2 + 1 is streamed (checked chunk by chunk, never stored). If nothing matches, |g| >= R1 + R2 + 2
is certified. Each result is backed by an explicit optimal word, rebuilt from the two balls and checked to give the same
tableau as the input (and, for the run, the same unitary up to phase).

Lookups use a 64-bit hash of the packed tableau. Every hash hit is confirmed on the full code, and the hashes of each stored
ball are checked to be distinct, so hashing never changes an answer.

    python ext_four_exact.py validate            # 3 qubits, against the exact Cayley tables (ext_gap3_*.json)
    python ext_four_exact.py run ion nisq        # the 100 + 100 NJP circuits -> results/ext_four_exact.jsonl
"""

import json
import multiprocessing as mp
import sys
import time

import numpy as np
from common import RESULTS

from qcr.gates import gate_matrix, make_pool, random_circuit
from qcr.tableau import WideTableau
from qcr.verify import equivalent

OKIND = {"ion": "ion_pm", "nisq": "nisq"}  # distances over Gamma_ion with RXX(+-pi/2), as in Section 5 of the paper
RADII = {"ion": (6, 6), "nisq": (7, 7)}  # (R1, R2): certifies |g| <= R1 + R2 + 1 exactly
NB = 1_600_000  # neighbours generated per chunk (bounds peak memory)
_M1, _M2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F)


def hash64(codes):
    h = np.zeros(len(codes), np.uint64)
    with np.errstate(over="ignore"):
        for w in range(codes.shape[1]):
            h = (h ^ codes[:, w]) * _M1
            h ^= h >> np.uint64(29)
            h *= _M2
    return h


class Ball:
    """Ball of radius R around ``root`` with distances; sorted by hash for lookups."""

    def __init__(self, tb, Ts, root, R, verbose=False):
        self.tb = tb
        frontier = root.copy()
        seen = np.sort(tb.key(frontier))
        codes, dist = [frontier], [np.zeros(1, np.int8)]
        t0 = time.time()
        for d in range(1, R + 1):
            parts = []
            step = max(1, NB // len(Ts))
            for s in range(0, len(frontier), step):
                f = frontier[s : s + step]
                nb = np.concatenate([tb.apply(T, f) for T in Ts])
                _, idx = np.unique(tb.key(nb), return_index=True)
                nb = nb[idx]
                k = tb.key(nb)
                p = np.searchsorted(seen, k)
                p[p >= len(seen)] = 0
                parts.append(nb[seen[p] != k])
            nb = np.concatenate(parts)
            _, idx = np.unique(tb.key(nb), return_index=True)
            frontier = nb[idx]
            seen = np.sort(np.concatenate([seen, tb.key(frontier)]))
            codes.append(frontier)
            dist.append(np.full(len(frontier), d, np.int8))
            if verbose:
                print(f"    ball depth {d}: |S|={len(frontier):,} {time.time() - t0:.0f}s", flush=True)
        del seen
        self.sizes = [len(c) for c in codes]
        codes, dist = np.concatenate(codes), np.concatenate(dist)
        h = hash64(codes)
        order = np.argsort(h)
        self.h, self.codes, self.dist = h[order], codes[order], dist[order]
        assert len(np.unique(self.h)) == len(self.h), "64-bit hash collision inside a ball"
        self.frontier = frontier  # the outermost sphere, for streaming one more layer

    def lookup(self, codes):
        """Distance of each code in the ball, or -1."""
        h = hash64(codes)
        p = np.searchsorted(self.h, h)
        p[p >= len(self.h)] = 0
        hit = (self.h[p] == h) & np.all(self.codes[p] == codes, axis=1)
        return np.where(hit, self.dist[p], -1).astype(np.int16)

    def walk_back(self, code, Ts, inv):
        """Gates [g1..gk] with code = gk ... g1 root, k = dist(code)."""
        word = []
        c = code[None, :]
        d = int(self.lookup(c)[0])
        assert d >= 0
        while d > 0:
            for i, T in enumerate(Ts):
                y = self.tb.apply(T, c)
                if self.lookup(y)[0] == d - 1:  # y = T_i c  ->  c = T_inv(i) y
                    word.append(inv[i])
                    c, d = y, d - 1
                    break
            else:
                raise AssertionError("broken ball")
        return word[::-1]


def setup(kind, n):
    pool = make_pool(OKIND[kind], n)
    tb = WideTableau(n)
    Ts = [tb.row_table(gate_matrix(g, n)) for g in pool]
    idx = {(g.name, g.qubits, round(g.theta, 9)): i for i, g in enumerate(pool)}
    inv = [idx[(g.name, g.qubits, round(g.theta if g.name == "cz" else -g.theta, 9))] for g in pool]
    return pool, tb, Ts, inv


def code_of(tb, Ts, pool, circ):
    idx = {(g.name, g.qubits, round(g.theta, 9)): i for i, g in enumerate(pool)}
    c = tb.identity()
    for g in circ:
        c = tb.apply(Ts[idx[(g.name, g.qubits, round(g.theta, 9))]], c)
    return c


_S = {}


def solve(kind, n, circ, R1, R2):
    """Exact distance of ev(circ) (or a certified lower bound) and an optimal word."""
    pool, tb, Ts, inv, B1 = _S[(kind, n, R1)]
    g = code_of(tb, Ts, pool, circ)
    t = time.perf_counter()
    Bg = Ball(tb, Ts, g, R2)
    # layers 0..R2 around g: every stored element of B_g against B(R1)
    d1 = B1.lookup(Bg.codes)
    hit = d1 >= 0
    best, arg = 10**9, None
    if hit.any():
        tot = d1[hit].astype(np.int32) + Bg.dist[hit]
        j = int(np.argmin(tot))
        best, arg = int(tot[j]), ("stored", np.flatnonzero(hit)[j])
    # streamed layer R2 + 1 (only useful if it can beat what we have)
    if best > R2 + 1:
        F = Bg.frontier
        step = max(1, NB // len(Ts))
        for s in range(0, len(F), step):
            f = F[s : s + step]
            for i, T in enumerate(Ts):
                y = tb.apply(T, f)
                dd = B1.lookup(y)
                m = dd >= 0
                if m.any():
                    j = int(np.argmin(np.where(m, dd, 999)))
                    tot = int(dd[j]) + R2 + 1
                    if tot < best:
                        best, arg = tot, ("stream", s + j, i)
    sec = time.perf_counter() - t
    row = dict(kind=kind, n=n, R1=R1, R2=R2, seconds=sec, ball_g=int(len(Bg.h)))
    if arg is None:
        row.update(exact=False, lower_bound=R1 + R2 + 2)
        return row, None
    # rebuild the optimal word: x = h g with x in B(R1); circuit = (word of x) then h^{-1}
    if arg[0] == "stored":
        x = Bg.codes[arg[1]]
        h = Bg.walk_back(x, Ts, inv)  # x = h_k ... h_1 g
    else:
        _, fi, gi = arg
        parent = Bg.frontier[fi]
        h = Bg.walk_back(parent, Ts, inv) + [gi]
        x = tb.apply(Ts[gi], parent[None, :])[0]
    a = B1.walk_back(x, Ts, inv)  # x = a_m ... a_1 * identity
    word = [pool[i] for i in a] + [pool[inv[i]] for i in reversed(h)]
    assert len(word) == best
    assert np.array_equal(code_of(tb, Ts, pool, word), g), "rebuilt word has the wrong tableau"
    row.update(exact=True, opt=best)
    return row, word


def prepare(kind, n, R1):
    if (kind, n, R1) not in _S:
        pool, tb, Ts, inv = setup(kind, n)
        t = time.perf_counter()
        B1 = Ball(tb, Ts, tb.identity(), R1, verbose=True)
        print(f"  B({R1}) for {kind}, n={n}: {len(B1.h):,} elements, {time.perf_counter() - t:.0f}s", flush=True)
        _S[(kind, n, R1)] = (pool, tb, Ts, inv, B1)


def job(args):
    kind, n, seed, R1, R2, check_unitary = args
    circ = random_circuit(make_pool(kind, n), 300, np.random.default_rng(10_000 + seed))  # = NJP_* / T3 / T4 seeds
    row, word = solve(kind, n, circ, R1, R2)
    row["seed"] = seed
    if word is not None:
        row["word"] = [[g.name, list(g.qubits), g.theta] for g in word]
        if check_unitary:
            row["unitary_ok"] = bool(equivalent(word, circ, n))
    return row


def validate():
    """3 qubits: MITM distances must equal the full Cayley-table distances of ext_gap3_*.json, and every certified
    lower bound must be at most the table distance."""
    bad = 0
    for kind in ("ion", "nisq"):
        ref = {r["seed"]: r["opt"] for r in json.load(open(RESULTS / f"ext_gap3_{kind}.json"))}
        prepare(kind, 3, 6)
        for seed, opt in sorted(ref.items()):
            r = job((kind, 3, seed, 6, 6, True))
            ok = (r.get("opt") == opt and r.get("unitary_ok", False)) if r["exact"] else r["lower_bound"] <= opt
            bad += not ok
            print(f"  {kind} seed {seed}: table {opt}, mitm {r.get('opt', '>=' + str(r.get('lower_bound')))}, "
                  f"unitary {r.get('unitary_ok')} {r['seconds']:.1f}s {'OK' if ok else 'MISMATCH'}", flush=True)  # fmt: skip
    print("validate:", "all agree" if not bad else f"{bad} mismatches")
    return bad == 0


def run(kinds, n_circ=20, procs=2):
    out = RESULTS / "ext_four_exact.jsonl"
    done = set()
    if out.exists():
        done = {(r["kind"], r["seed"]) for r in map(json.loads, open(out))}
    for kind in kinds:
        R1, R2 = RADII[kind]
        prepare(kind, 4, R1)  # before the fork, so workers share B(R1)
        jobs = [(kind, 4, s, R1, R2, True) for s in range(n_circ) if (kind, s) not in done]
        print(f"{kind}: {len(jobs)} circuits to run", flush=True)
        with mp.get_context("fork").Pool(procs, maxtasksperchild=10) as p, open(out, "a") as f:
            for r in p.imap_unordered(job, jobs):
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(json.dumps({k: r[k] for k in r if k != "word"}), flush=True)
        del _S[(kind, 4, R1)]


DEEP = {"nisq": (7, 8)}  # one more streamed layer: certifies |g| <= 16; ~750 s and ~6.2 GB per circuit, so one worker


def deepen(kind):
    """Re-run, at DEEP radii, every circuit of ext_four_exact.jsonl that only got a lower bound. Results go to
    ext_four_exact_deep.jsonl (resumable) and supersede the shallow row in make_four_exact_assets.py."""
    R1, R2 = DEEP[kind]
    out = RESULTS / "ext_four_exact_deep.jsonl"
    done = {(r["kind"], r["seed"]) for r in map(json.loads, open(out))} if out.exists() else set()
    todo = [r["seed"] for r in map(json.loads, open(RESULTS / "ext_four_exact.jsonl"))
            if r["kind"] == kind and not r["exact"] and (kind, r["seed"]) not in done]  # fmt: skip
    print(f"{kind} deep R1={R1} R2={R2}: {len(todo)} circuits to run", flush=True)
    prepare(kind, 4, R1)
    with open(out, "a") as f:
        for s in sorted(todo):
            r = job((kind, 4, s, R1, R2, True))
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps({k: r[k] for k in r if k != "word"}), flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "validate":
        sys.exit(0 if validate() else 1)
    elif what == "run":
        procs = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--procs=")), 2))
        run([k for k in ("ion", "nisq") if k in sys.argv[2:]], procs=procs)
    elif what == "deepen":
        deepen(sys.argv[2])

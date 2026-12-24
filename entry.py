"""entry.py - beat the slime mould.
Design: 2-edge-connected tour over all peaks (cut_off = 0), chords to cut detour,
then greedy population spurs (best extra people per km) until coverage target.
Deterministic, no files/no internet, ~seconds per city.
Run: python entry.py city.json network.json
"""
import json
import math
import os
import sys

import numpy as np
from scipy.spatial import Delaunay, cKDTree

COVER_TARGET = float(os.environ.get("COVER_TARGET", "0.76"))     # share of people within 1 km of track
DETOUR_TARGET = float(os.environ.get("DETOUR_TARGET", "1.36"))    # mean network/straight over peak pairs
NEAR_KM = 1.0
PRUNE_TARGET = float(os.environ.get("PRUNE_TARGET", "0.75"))
SAMPLE = 1.0            # km between samples along a segment for coverage counting


def seg_dist(P, A, B):
    """distance from points P (n,2) to segment AB"""
    v = B - A
    L2 = float(v @ v)
    if L2 < 1e-12:
        return np.hypot(*(P - A).T)
    t = np.clip(((P - A) @ v) / L2, 0.0, 1.0)
    proj = A + t[:, None] * v
    return np.hypot(*(P - proj).T)


def seg_cover_mask(P, A, B, near=NEAR_KM, sample=SAMPLE):
    """mask of points within `near` km of segment AB (sampled)"""
    L = math.dist(A, B)
    n = max(2, int(L / sample) + 1)
    ts = np.linspace(0.0, 1.0, n)
    pts = A + ts[:, None] * (B - A)
    d = cKDTree(pts).query(P)[0]
    return d <= near


def tsp_cycle(P):
    """nearest neighbour + 2-opt cycle over points P (m,2). Deterministic."""
    m = len(P)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    # start at the point furthest from the centroid (stable tie-break by index)
    c = P.mean(axis=0)
    start = int(np.argmax(((P - c) ** 2).sum(axis=1)))
    unused = set(range(m))
    unused.discard(start)
    tour = [start]
    while unused:
        last = tour[-1]
        nxt = min(unused, key=lambda j: (D[last, j], j))
        tour.append(nxt)
        unused.discard(nxt)
    def length(t):
        return sum(D[t[i], t[(i + 1) % m]] for i in range(m))
    improved = True
    while improved:
        improved = False
        for i in range(m - 1):
            for j in range(i + 2, m):
                if i == 0 and j == m - 1:
                    continue
                a, b = tour[i], tour[(i + 1) % m]
                c2, d2 = tour[j], tour[(j + 1) % m]
                if D[a, b] + D[c2, d2] > D[a, c2] + D[b, d2] + 1e-9:
                    tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                    improved = True
    return tour, D


def floyd(D):
    n = D.shape[0]
    D = D.copy()
    for k in range(n):
        D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D


def nearest_on_net(q, node_xy, links):
    """nearest point on any existing segment: (dist, link idx, t, point)"""
    idx = np.array([l[0] for l in links])
    idx2 = np.array([l[1] for l in links])
    A = node_xy[idx]
    B = node_xy[idx2]
    v = B - A
    L2 = np.maximum((v * v).sum(axis=1), 1e-12)
    t = np.clip(((q - A) * v).sum(axis=1) / L2, 0.0, 1.0)
    proj = A + t[:, None] * v
    d = np.hypot(*(proj - q).T)
    i = int(np.argmin(d))
    return float(d[i]), i, float(t[i]), proj[i]


def main():
    city = json.load(open(sys.argv[1]))
    peaks = np.array(city["peaks"], float)
    people = np.array(city["people"], float)
    m = len(peaks)
    P = people[:, :2]
    W = people[:, 2].astype(float)
    total = float(W.sum())

    tour, D = tsp_cycle(peaks)
    edges = [(tour[i], tour[(i + 1) % m]) for i in range(m)]
    INF = 1e9
    A = np.full((m, m), INF)
    np.fill_diagonal(A, 0.0)
    for i, j in edges:
        A[i, j] = A[j, i] = D[i, j]
    SP = floyd(A)

    # ---- chords greedily chosen: biggest drop in mean detour per km ----------
    def mean_detour(SPmat):
        S = SPmat[:m, :m]
        iu = np.triu_indices(m, 1)
        return float((S[iu] / np.maximum(D[iu], 1e-9)).mean())

    cur = mean_detour(SP)
    tri = Delaunay(peaks)
    cand = set()
    for t in tri.simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            if a != b:
                cand.add((min(a, b), max(a, b)))
    while cur > DETOUR_TARGET:
        best, best_gain = None, 0.0
        for (i, j) in cand:
            if A[i, j] < INF or (i, j) in edges:
                continue
            w = D[i, j]
            cand_sp = np.minimum(SP, np.minimum(SP[:, [i]] + w + SP[[j], :], SP[:, [j]] + w + SP[[i], :]))
            gain = cur - mean_detour(cand_sp)
            score = gain / max(w, 0.1)
            if score > best_gain:
                best_gain, best = score, (i, j, cand_sp)
        if best is None or best_gain <= 1e-9:
            break
        i, j, SP = best
        A[i, j] = A[j, i] = D[i, j]
        edges.append((i, j))
        cur = mean_detour(SP)

    nodes = [tuple(p) for p in peaks]
    links = list(edges)

    # ---- greedy population spurs -------------------------------------------
    covered = np.zeros(len(P), bool)
    for (a, b) in links:
        covered |= seg_cover_mask(P, np.array(nodes[a]), np.array(nodes[b]))
    cov_now = float(W[covered].sum()) / total
    if cov_now < COVER_TARGET:
        order = np.argsort(-W, kind="stable")
        ptr = 0
        node_xy = np.array(nodes)
        while cov_now < COVER_TARGET and ptr < len(order):
            uncov = ~covered
            best, best_val = None, 0.0
            CI = int(os.environ.get("CIDX", "600"))
            for k in order[ptr:ptr + CI]:
                k = int(k)
                if covered[k]:
                    continue
                q = P[k]
                dist, li, tt, pj = nearest_on_net(q, node_xy, links)
                if dist < 0.6:
                    continue
                mask = seg_cover_mask(P, pj, q)
                gain = float(W[mask & uncov].sum())
                val = gain / max(dist, 0.1)
                if val > best_val:
                    best_val, best = val, (li, tt, pj, q, mask)
            ptr += CI
            if best is None:
                continue
            li, tt, pj, q, mask = best
            a0, b0 = links[li]
            if tt < 0.02:
                src_i = a0
            elif tt > 0.98:
                src_i = b0
            else:
                # split the edge at the projection point (T junction)
                nodes.append((float(pj[0]), float(pj[1])))
                node_xy = np.append(node_xy, [pj], axis=0)
                src_i = len(nodes) - 1
                links[li] = (a0, src_i)
                links.append((src_i, b0))
            nodes.append((float(q[0]), float(q[1])))
            node_xy = np.append(node_xy, [q], axis=0)
            links.append((src_i, len(nodes) - 1))
            covered |= mask
            cov_now = float(W[covered].sum()) / total
            ptr = 0  # a new node may make earlier cells cheaper

    # ---- prune leaf spurs while coverage stays above PRUNE_TARGET ---------
    if len(links) > m:
        masks = [seg_cover_mask(P, np.array(nodes[a]), np.array(nodes[b])) for a, b in links]
        counts = np.zeros(len(P), np.int32)
        for mk in masks:
            counts += mk
        deg = {}
        for a, b in links:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        alive = [True] * len(links)
        changed = True
        while changed:
            changed = False
            for ei in range(len(links) - 1, m - 1, -1):
                if not alive[ei]:
                    continue
                a, b = links[ei]
                leaf = b if deg.get(b, 0) == 1 else (a if deg.get(a, 0) == 1 else None)
                if leaf is None or leaf < m:
                    continue
                mk = masks[ei]
                newcounts = counts - mk
                newcov = float(W[newcounts > 0].sum()) / total
                if newcov >= PRUNE_TARGET:
                    counts = newcounts
                    alive[ei] = False
                    other = a if leaf == b else b
                    deg[other] -= 1
                    deg[leaf] = 0
                    changed = True
        links = [e for i, e in enumerate(links) if alive[i]]

    out = {"nodes": [[float(x), float(y)] for x, y in nodes],
           "links": [[int(a), int(b)] for a, b in links],
           "peaks": list(range(m))}
    json.dump(out, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()

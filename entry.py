"""entry.py - beat the slime mould.
Two candidate backbones (TSP cycle, MST+bridge-cover), chords to cut mean detour,
greedy population spurs (best extra people per km) until coverage target, leaf prune.
Shortest backbone wins. Deterministic, no files/no internet, seconds per city.
Run: python entry.py city.json network.json
"""
import json
import math
import os
import sys

import numpy as np
from scipy.spatial import Delaunay, cKDTree

COVER_TARGET = float(os.environ.get("COVER_TARGET", "0.76"))
DETOUR_TARGET = float(os.environ.get("DETOUR_TARGET", "1.36"))
NEAR_KM = 1.0
PRUNE_TARGET = float(os.environ.get("PRUNE_TARGET", "0.75"))
SAMPLE = 1.0
INF = 1e9


def seg_cover_mask(P, A, B, near=NEAR_KM, sample=SAMPLE):
    L = math.dist(A, B)
    n = max(2, int(L / sample) + 1)
    ts = np.linspace(0.0, 1.0, n)
    pts = A + ts[:, None] * (B - A)
    d = cKDTree(pts).query(P)[0]
    return d <= near


def tsp_cycle(P):
    m = len(P)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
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
    return [(tour[i], tour[(i + 1) % m]) for i in range(m)], D


def alt_backbone(peaks, D, m):
    in_tree = np.zeros(m, bool)
    in_tree[0] = True
    bestd = D[0].copy()
    par = np.zeros(m, int)
    tree = []
    for _ in range(m - 1):
        j = int(np.argmin(np.where(~in_tree, bestd, np.inf)))
        in_tree[j] = True
        tree.append((int(par[j]), j))
        upd = (~in_tree) & (D[j] < bestd)
        bestd = np.where(upd, D[j], bestd)
        par = np.where(upd, j, par)
    adj = {i: [] for i in range(m)}
    for a, b in tree:
        adj[a].append(b)
        adj[b].append(a)

    def tree_path(i, j):
        prev = {i: None}
        q = [i]
        while q:
            u = q.pop(0)
            if u == j:
                break
            for v in adj[u]:
                if v not in prev:
                    prev[v] = u
                    q.append(v)
        path = []
        u = j
        while prev[u] is not None:
            path.append((min(prev[u], u), max(prev[u], u)))
            u = prev[u]
        return path

    uncovered = set((min(a, b), max(a, b)) for a, b in tree)
    tri = Delaunay(peaks)
    cands = set()
    for t in tri.simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            if a != b:
                cands.add((min(int(a), int(b)), max(int(a), int(b))))
    edges = list(tree)
    have = set((min(a, b), max(a, b)) for a, b in edges)
    while uncovered:
        be, bs, bh = None, -1.0, None
        for (i, j) in cands:
            if (i, j) in have:
                continue
            p = tree_path(i, j)
            hits = [e for e in p if e in uncovered]
            if not hits:
                continue
            sc = len(hits) / D[i, j]
            if sc > bs:
                bs, be, bh = sc, (i, j), hits
        if be is None:
            break
        edges.append(be)
        have.add(be)
        for e in bh:
            uncovered.discard(e)
    return edges


def floyd(A):
    n = A.shape[0]
    for k in range(n):
        A = np.minimum(A, A[:, [k]] + A[[k], :])
    return A


def matrix(D, m, edges):
    A = np.full((m, m), INF)
    np.fill_diagonal(A, 0.0)
    for i, j in edges:
        if D[i, j] < A[i, j]:
            A[i, j] = A[j, i] = D[i, j]
    return A


def mean_detour(SP, D, m):
    iu = np.triu_indices(m, 1)
    return float((SP[:m, :m][iu] / np.maximum(D[iu], 1e-9)).mean())


def chords_stage(peaks, m, D, edges):
    A = matrix(D, m, edges)
    SP = floyd(A)
    cur = mean_detour(SP, D, m)
    tri = Delaunay(peaks)
    cand = set()
    for t in tri.simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            if a != b:
                cand.add((min(int(a), int(b)), max(int(a), int(b))))
    have = set((min(a, b), max(a, b)) for a, b in edges)
    while cur > DETOUR_TARGET:
        best, best_gain = None, 0.0
        for (i, j) in cand:
            if (i, j) in have or A[i, j] < INF:
                continue
            w = D[i, j]
            csp = np.minimum(SP, np.minimum(SP[:, [i]] + w + SP[[j], :], SP[:, [j]] + w + SP[[i], :]))
            score = (cur - mean_detour(csp, D, m)) / max(w, 0.1)
            if score > best_gain:
                best_gain, best = score, (i, j, csp)
        if best is None or best_gain <= 1e-9:
            break
        i, j, SP = best
        A[i, j] = A[j, i] = D[i, j]
        have.add((i, j))
        edges.append((i, j))
        cur = mean_detour(SP, D, m)
    return edges


def nearest_on_net(q, node_xy, links):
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


def spur_stage(peaks, P, W, total, m, edges):
    nodes = [tuple(p) for p in peaks]
    links = list(edges)
    covered = np.zeros(len(P), bool)
    for (a, b) in links:
        covered |= seg_cover_mask(P, np.array(nodes[a]), np.array(nodes[b]))
    cov_now = float(W[covered].sum()) / total
    if cov_now < COVER_TARGET:
        order = np.argsort(-W, kind="stable")
        ptr = 0
        node_xy = np.array(nodes)
        CI = int(os.environ.get("CIDX", "600"))
        while cov_now < COVER_TARGET and ptr < len(order):
            uncov = ~covered
            best, best_val = None, 0.0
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
            ptr = 0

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
    return nodes, links


def main():
    city = json.load(open(sys.argv[1]))
    peaks = np.array(city["peaks"], float)
    people = np.array(city["people"], float)
    m = len(peaks)
    P = people[:, :2]
    W = people[:, 2].astype(float)
    total = float(W.sum())

    e_tsp, D = tsp_cycle(peaks)
    e_alt = alt_backbone(peaks, D, m)
    best = None
    for eb in (e_tsp, e_alt):
        ed = chords_stage(peaks, m, D, [(int(a), int(b)) for a, b in eb])
        L = sum(float(D[a, b]) for a, b in ed)
        if best is None or L < best[0] - 1e-9:
            best = (L, ed)
    nodes, links = spur_stage(peaks, P, W, total, m, best[1])

    out = {"nodes": [[float(x), float(y)] for x, y in nodes],
           "links": [[int(a), int(b)] for a, b in links],
           "peaks": list(range(m))}
    json.dump(out, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()

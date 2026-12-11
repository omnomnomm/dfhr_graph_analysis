"""Endsem phase: global conservation, local roles, ridge null models.

Recreates Sections II.A-II.C of the ICBCB submission for the three
variants simulated locally (WT, S99N, I155L), reusing the thirty
contact / DCCM / hybrid graphs built in the midsemester phase.

Reads   analysis/networks/*.pkl, *_ca_xyz.npy   (DATA_ROOT)
Writes  analysis/metrics/endsem_results.json    (OUT_ROOT)
"""
import json
import os
import pickle
from pathlib import Path

import numpy as np
import networkx as nx

DATA_ROOT = Path(os.environ.get(
    "PCN_DATA_ROOT", "/Users/Ritwik/Desktop/Projects/graph_analysis"))
OUT_ROOT = Path(__file__).resolve().parent.parent
NET = DATA_ROOT / "analysis" / "networks"
OUT = OUT_ROOT / "analysis" / "metrics"
OUT.mkdir(parents=True, exist_ok=True)

VARIANTS = ["WT", "S99N", "I155L"]
RIDGE = [48, 52, 95, 137, 139, 140, 160, 164, 165, 168, 169]
SITES = [99, 155]
WINDOWS = list(range(1, 11))
RNG = np.random.default_rng(20261211)

N_UNRESTRICTED = 10_000
N_MATCHED = 10_000
N_CANDIDATES = 300_000
N_REMOVAL = 500


# ---------------------------------------------------------------- loading
def contact_from_occupancy(W, resnums):
    """Contact network on nonzero occupancy.

    The published method keeps every nonadjacent Ca pair that spends any
    part of the window inside the 4-8 A band, weighting the edge by its
    occupancy, rather than thresholding occupancy at theta. The band and
    the sequence mask are already applied in the stored matrix.
    """
    W = np.asarray(W)
    G = nx.Graph()
    G.add_nodes_from(int(r) for r in resnums)
    iu = np.triu_indices(W.shape[0], 1)
    keep = W[iu] > 0
    for i, j, w in zip(iu[0][keep], iu[1][keep], W[iu][keep]):
        G.add_edge(int(resnums[i]), int(resnums[j]), weight=float(w))
    return G


def load_graphs():
    """Return {(variant, type, window): Graph}.

    "contact" is the published nonzero-occupancy network, "contact050"
    the theta = 0.50 network carried over from the midsemester phase and
    kept as a robustness column.
    """
    g = {}
    for v in VARIANTS:
        occ = pickle.load(open(NET / f"{v}_occupancy_graphs.pkl", "rb"))
        hyb = pickle.load(open(NET / f"{v}_hybrid_graphs.pkl", "rb"))
        dcc = pickle.load(open(NET / f"{v}_dccm_graphs.pkl", "rb"))
        rn = occ["resnums"]
        for w in WINDOWS:
            g[(v, "contact", w)] = contact_from_occupancy(occ["occupancy"][w], rn)
            g[(v, "contact050", w)] = occ["graphs"][w]
            g[(v, "hybrid", w)] = hyb["graphs"][w]
            g[(v, "dccm", w)] = dcc["graphs"][w]["loose"]
    return g


def mean_coords(variant="WT"):
    """Window-averaged Ca coordinates, streamed to keep memory flat."""
    x = np.load(NET / f"{variant}_ca_xyz.npy", mmap_mode="r")
    acc = np.zeros((x.shape[1], 3))
    n = 0
    for i in range(0, x.shape[0], 2000):
        blk = np.asarray(x[i:i + 2000], dtype=np.float64)
        acc += blk.sum(axis=0)
        n += blk.shape[0]
    # trajectories are stored in nanometres; report angstroms
    return 10.0 * acc / n


# ----------------------------------------------------------- partitioning
def louvain_consensus(G, seeds=range(1, 11)):
    """Louvain partition, best of ten seeds by modularity.

    Louvain is stochastic, so a single seed would make window-to-window
    variation partly algorithmic. Taking the highest-modularity partition
    over a fixed seed set is deterministic and, unlike thresholded
    co-assignment, cannot collapse the protein into one module.
    """
    best, best_q = None, -1.0
    for s in seeds:
        coms = nx.community.louvain_communities(G, seed=s)
        q = nx.community.modularity(G, coms)
        if q > best_q:
            best, best_q = coms, q
    return {n: c for c, com in enumerate(best) for n in com}


# --------------------------------------------------------- global metrics
def global_props(G, part):
    """Mean degree, global efficiency, path length, modularity.

    Path length is taken over the largest connected component: the
    contact networks carry a few isolated surface residues, so a
    protein-wide characteristic path length is undefined.
    """
    giant = G.subgraph(max(nx.connected_components(G), key=len))
    communities = {}
    for node, c in part.items():
        communities.setdefault(c, set()).add(node)
    return dict(
        mean_degree=float(np.mean([d for _, d in G.degree()])),
        efficiency=float(nx.global_efficiency(G)),
        path_length=float(nx.average_shortest_path_length(giant)),
        modularity=float(nx.community.modularity(G, list(communities.values()))),
        n_edges=int(G.number_of_edges()),
        giant=int(len(giant)),
        isolated=int(sum(1 for _, d in G.degree() if d == 0)),
    )


def jaccard(G, H):
    a = {frozenset(e) for e in G.edges()}
    b = {frozenset(e) for e in H.edges()}
    return len(a & b) / len(a | b)


def node_turnover(Gm, Gw):
    """Per-residue WT-relative contact turnover.

    Jaccard distance between a residue's neighbour set in the mutant and
    in the wild type: 0 is an identical neighbourhood, 1 no shared
    partner. Residues isolated in both count as 0.
    """
    out = {}
    for n in Gw.nodes():
        nw, nm = set(Gw[n]), set(Gm[n])
        union = nw | nm
        out[n] = len(nw ^ nm) / len(union) if union else 0.0
    return out


# ----------------------------------------------------------- node metrics
def participation(G, part):
    """Guimera-Amaral participation coefficient."""
    out = {}
    for n in G.nodes():
        k = G.degree(n)
        if k == 0:
            out[n] = 0.0
            continue
        counts = {}
        for nb in G[n]:
            counts[part[nb]] = counts.get(part[nb], 0) + 1
        out[n] = 1.0 - sum((c / k) ** 2 for c in counts.values())
    return out


def within_module_z(G, part):
    """Within-module degree z-score."""
    out = {}
    groups = {}
    for n, c in part.items():
        groups.setdefault(c, []).append(n)
    for c, members in groups.items():
        kin = np.array([sum(1 for nb in G[n] if part[nb] == c) for n in members],
                       dtype=float)
        mu, sd = kin.mean(), kin.std()
        for n, k in zip(members, kin):
            out[n] = 0.0 if sd == 0 else float((k - mu) / sd)
    return out


def node_metrics(G, part):
    """Unweighted node metrics.

    Path measures use hop count. Surviving contact edges almost all have
    occupancy near one, so -log(occupancy) is near zero and weighted
    shortest paths would be decided by floating-point noise. Harmonic
    centrality replaces closeness because the graphs are not connected.
    """
    return dict(
        degree=dict(G.degree()),
        betweenness=nx.betweenness_centrality(G, normalized=True),
        harmonic=nx.harmonic_centrality(G),
        coreness=nx.core_number(G),
        participation=participation(G, part),
        zscore=within_module_z(G, part),
    )


# ------------------------------------------------------------ null models
def sorted_pairdist(coords, members):
    sub = coords[[m - 1 for m in members]]
    d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
    return np.sort(d[np.triu_indices(len(members), 1)])


def spatially_matched(coords, pool, ridge_sig, n_keep):
    """Randomized-neighbourhood candidates ranked by Wasserstein distance.

    Candidate sets are drawn from randomized spatial neighbourhoods, with
    no network information used. For equal-size samples the 1-Wasserstein
    distance between the two sorted distance vectors is their mean
    absolute difference. The closest n_keep unique sets form the null.
    """
    xyz = coords[[p - 1 for p in pool]]
    dmat = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    order = np.argsort(dmat, axis=1)
    seen, cands, costs = set(), [], []
    for _ in range(N_CANDIDATES):
        seed = RNG.integers(len(pool))
        radius = int(RNG.integers(11, min(60, len(pool))))
        pick = RNG.choice(order[seed][:radius], size=11, replace=False)
        key = tuple(sorted(pick.tolist()))
        if key in seen:
            continue
        seen.add(key)
        members = [pool[i] for i in key]
        cands.append(members)
        costs.append(float(np.abs(sorted_pairdist(coords, members) - ridge_sig).mean()))
    keep = np.argsort(costs)[:n_keep]
    return [cands[i] for i in keep], float(np.mean([costs[i] for i in keep]))


def empirical_p(observed, null):
    """Two-sided empirical p: how often the null departs from its own
    centre by at least as much as the observed value does."""
    null = np.asarray(null, dtype=float)
    centre = null.mean()
    return float((np.abs(null - centre) >= abs(observed - centre)).mean())


def removal_auc(G, members):
    """Global efficiency under descending-degree removal, integrated."""
    deg = dict(G.degree())
    order = sorted(members, key=lambda n: -deg[n])
    H = G.copy()
    frac, eff = [0.0], [nx.global_efficiency(H)]
    for i, n in enumerate(order, 1):
        H.remove_node(n)
        frac.append(i / len(order))
        eff.append(nx.global_efficiency(H))
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(eff, frac))


# -------------------------------------------------------------------- main
def main():
    G = load_graphs()
    res = {}

    print("== global properties", flush=True)
    rows, partitions = [], {}
    for v in VARIANTS:
        for w in WINDOWS:
            g = G[(v, "contact", w)]
            partitions[(v, w)] = louvain_consensus(g)
            p = global_props(g, partitions[(v, w)])
            p.update(variant=v, window=w)
            rows.append(p)
        last = rows[-1]
        print(f"  {v:6s} e={last['n_edges']} k={last['mean_degree']:.2f} "
              f"E={last['efficiency']:.3f} L={last['path_length']:.2f} "
              f"Q={last['modularity']:.3f}", flush=True)
    res["global_windows"] = rows
    rows050 = []
    for v in VARIANTS:
        for w in WINDOWS:
            g = G[(v, "contact050", w)]
            p = global_props(g, louvain_consensus(g))
            p.update(variant=v, window=w)
            rows050.append(p)
    res["global_windows_theta050"] = rows050
    res["global_mean_theta050"] = {
        v: {k: float(np.mean([r[k] for r in rows050 if r["variant"] == v]))
            for k in ("mean_degree", "efficiency", "path_length", "modularity",
                      "n_edges", "giant", "isolated")}
        for v in VARIANTS}
    res["global_mean"] = {
        v: {k: float(np.mean([r[k] for r in rows if r["variant"] == v]))
            for k in ("mean_degree", "efficiency", "path_length", "modularity",
                      "n_edges", "giant", "isolated")}
        for v in VARIANTS}
    for v, d in res["global_mean"].items():
        print(f"  mean {v:6s} k={d['mean_degree']:.2f} E={d['efficiency']:.3f} "
              f"L={d['path_length']:.2f} Q={d['modularity']:.3f}", flush=True)

    print("== WT-relative Jaccard", flush=True)
    jac = {}
    for t in ("contact", "dccm", "hybrid"):
        for v in VARIANTS[1:]:
            vals = [jaccard(G[(v, t, w)], G[("WT", t, w)]) for w in WINDOWS]
            jac[f"{t}|{v}"] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals)),
                                   per_window=[float(x) for x in vals])
            print(f"  {t:8s} {v:6s} {np.mean(vals):.3f}", flush=True)
    res["jaccard"] = jac

    print("== contact turnover", flush=True)
    turn = {}
    for v in VARIANTS[1:]:
        per = [node_turnover(G[(v, "contact", w)], G[("WT", "contact", w)])
               for w in WINDOWS]
        turn[v] = {n: float(np.mean([p[n] for p in per])) for n in per[0]}
    res["turnover"] = {v: {str(k): x for k, x in d.items()} for v, d in turn.items()}
    for v, d in turn.items():
        arr = np.array([d[n] for n in sorted(d)])
        prof = {name: float(np.mean(arr[a - 1:b]))
                for name, (a, b) in {"16-27": (16, 27), "66-90": (66, 90)}.items()}
        prof["protein"] = float(arr.mean())
        res.setdefault("turnover_hotspots", {})[v] = prof
        print(f"  {v:6s}", {k: round(x, 3) for k, x in prof.items()}, flush=True)
    prof_r = float(np.corrcoef(
        [[turn[v][n] for n in sorted(turn[v])] for v in VARIANTS[1:]])[0, 1])
    res["turnover_profile_r"] = prof_r
    print(f"  S99N vs I155L profile r = {prof_r:.3f}", flush=True)

    print("== node metrics", flush=True)
    nm = {}
    for v in VARIANTS:
        acc = {}
        for w in WINDOWS:
            for key, d in node_metrics(G[(v, "contact", w)], partitions[(v, w)]).items():
                acc.setdefault(key, {})
                for n, val in d.items():
                    acc[key].setdefault(n, []).append(float(val))
        nm[v] = {k: {n: float(np.mean(vals)) for n, vals in d.items()}
                 for k, d in acc.items()}
        print(f"  {v} done", flush=True)
    res["mutation_sites"] = {
        v: {str(s): {k: nm[v][k][s] for k in nm[v]} for s in SITES} for v in VARIANTS}
    for s in SITES:
        for k in ("degree", "coreness", "participation", "zscore", "betweenness"):
            print(f"  res{s} {k:14s} " +
                  "  ".join(f"{v}={nm[v][k][s]:.4f}" for v in VARIANTS), flush=True)

    print("== ridge null models", flush=True)
    coords = mean_coords("WT")
    pool = [n for n in range(1, 220) if n not in RIDGE]
    ridge_sig = sorted_pairdist(coords, RIDGE)
    unrestricted = [sorted(RNG.choice(pool, size=11, replace=False).tolist())
                    for _ in range(N_UNRESTRICTED)]
    matched, cost = spatially_matched(coords, pool, ridge_sig, N_MATCHED)
    res["ridge_mean_pairdist"] = float(ridge_sig.mean())
    res["matched_mean_pairdist"] = float(np.mean(
        [sorted_pairdist(coords, m).mean() for m in matched]))
    res["unrestricted_mean_pairdist"] = float(np.mean(
        [sorted_pairdist(coords, m).mean() for m in unrestricted[:2000]]))
    res["matched_wasserstein"] = cost
    print(f"  pairdist ridge={ridge_sig.mean():.2f} "
          f"matched={res['matched_mean_pairdist']:.2f} "
          f"unrestricted={res['unrestricted_mean_pairdist']:.2f} A", flush=True)

    wt = nm["WT"]
    turnover_mean = {n: float(np.mean([turn[v][n] for v in VARIANTS[1:]]))
                     for n in turn["S99N"]}
    metrics = {k: wt[k] for k in ("betweenness", "participation", "zscore", "coreness")}
    metrics["turnover"] = turnover_mean
    tests = {}
    for name, table in metrics.items():
        obs = float(np.mean([table[n] for n in RIDGE]))
        nu = [float(np.mean([table[n] for n in s])) for s in unrestricted]
        nmd = [float(np.mean([table[n] for n in s])) for s in matched]
        tests[name] = dict(ridge=obs,
                           unrestricted_mean=float(np.mean(nu)),
                           p_unrestricted=empirical_p(obs, nu),
                           matched_mean=float(np.mean(nmd)),
                           p_matched=empirical_p(obs, nmd))
        t = tests[name]
        print(f"  {name:14s} ridge={obs:.4f} | unres={t['unrestricted_mean']:.4f} "
              f"p={t['p_unrestricted']:.4f} | matched={t['matched_mean']:.4f} "
              f"p={t['p_matched']:.4f}", flush=True)
    res["ridge_tests"] = tests
    res["null_sizes"] = dict(unrestricted=N_UNRESTRICTED, matched=N_MATCHED,
                             candidates=N_CANDIDATES)

    print("== community-detection sensitivity", flush=True)
    ref = G[("WT", "contact", 5)]
    algos = {
        "louvain": lambda g: nx.community.louvain_communities(g, seed=7),
        "greedy_modularity": nx.community.greedy_modularity_communities,
        "label_propagation": lambda g: list(nx.community.asyn_lpa_communities(g, seed=7)),
    }
    sens = {}
    for aname, fn in algos.items():
        coms = list(fn(ref))
        part = {n: i for i, c in enumerate(coms) for n in c}
        for n in ref.nodes():
            part.setdefault(n, -1)
        pc = participation(ref, part)
        obs = float(np.mean([pc[n] for n in RIDGE]))
        nu = [float(np.mean([pc[n] for n in s])) for s in unrestricted]
        nmd = [float(np.mean([pc[n] for n in s])) for s in matched]
        sens[aname] = dict(n_communities=len(coms), ridge=obs,
                           unrestricted_mean=float(np.mean(nu)),
                           p_unrestricted=empirical_p(obs, nu),
                           matched_mean=float(np.mean(nmd)),
                           p_matched=empirical_p(obs, nmd))
        print(f"  {aname:20s} k={len(coms):2d} ridge={obs:.4f} "
              f"p_unres={sens[aname]['p_unrestricted']:.4f} "
              f"p_match={sens[aname]['p_matched']:.4f}", flush=True)
    res["community_sensitivity"] = sens

    print("== node removal", flush=True)
    ridge_auc = removal_auc(ref, RIDGE)
    auc_m = [removal_auc(ref, s) for s in matched[:N_REMOVAL]]
    auc_u = [removal_auc(ref, s) for s in unrestricted[:N_REMOVAL]]
    res["removal"] = dict(
        ridge_auc=ridge_auc, n_sets=N_REMOVAL,
        matched_mean=float(np.mean(auc_m)), p_matched=empirical_p(ridge_auc, auc_m),
        unrestricted_mean=float(np.mean(auc_u)),
        p_unrestricted=empirical_p(ridge_auc, auc_u),
        matched_auc=[float(a) for a in auc_m],
        unrestricted_auc=[float(a) for a in auc_u])
    rr = res["removal"]
    print(f"  ridge={ridge_auc:.5f} matched={rr['matched_mean']:.5f} "
          f"p={rr['p_matched']:.3f} unres={rr['unrestricted_mean']:.5f} "
          f"p={rr['p_unrestricted']:.3f}", flush=True)

    sub = {}
    for v in VARIANTS:
        e, c = [], []
        for w in WINDOWS:
            s = G[(v, "contact", w)].subgraph(RIDGE)
            e.append(int(s.number_of_edges()))
            c.append(int(len(max(nx.connected_components(s), key=len))))
        sub[v] = dict(edges=e, largest=c)
    res["ridge_subgraph"] = sub

    res["null_draws"] = {
        name: dict(
            unrestricted=[float(np.mean([metrics[name][n] for n in s]))
                          for s in unrestricted],
            matched=[float(np.mean([metrics[name][n] for n in s])) for s in matched])
        for name in ("participation", "turnover")}

    with open(OUT / "endsem_results.json", "w") as fh:
        json.dump(res, fh, indent=1)
    with open(OUT / "node_metrics.json", "w") as fh:
        json.dump({v: {k: {str(n): x for n, x in d.items()} for k, d in m.items()}
                   for v, m in nm.items()}, fh)
    print("\nwrote", OUT / "endsem_results.json", flush=True)


if __name__ == "__main__":
    main()

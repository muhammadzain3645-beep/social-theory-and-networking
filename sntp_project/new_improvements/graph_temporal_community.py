"""Isolated benchmark for Improvement 2 (Temporal GNN) and Improvement 3 (Community+Temporal+Diffusion Node Ranking)."""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset import DEFAULT_DATA, load_data
from ranking import edge_costs, evaluate, rank_period
from report import write_rows


def build_undirected_norm_graph(tx, n):
    pairs, costs = edge_costs(tx, n)
    G = nx.Graph()
    G.add_nodes_from(range(1, n + 1))
    for (tgt, src), c in zip(pairs, costs):
        if tgt != src:
            w = 1.0 / float(c)
            if G.has_edge(int(tgt), int(src)):
                G[int(tgt)][int(src)]["weight"] += w
            else:
                G.add_edge(int(tgt), int(src), weight=w)
    for u, v, d in G.edges(data=True):
        d["cost"] = 1.0 / (d["weight"] + 1e-9)
    return G


def build_directed_graph(tx, n):
    G = nx.DiGraph()
    G.add_nodes_from(range(1, n + 1))
    for src, tgt, _, _, _ in tx:
        if src != tgt:
            u, v = int(tgt), int(src)
            old = G.get_edge_data(u, v, {}).get("weight", 0)
            G.add_edge(u, v, weight=old + 1)
    for u, v, d in G.edges(data=True):
        d["cost"] = 1.0 / d["weight"]
    return G


def community_participation(G, n, seed=42):
    # Louvain communities on undirected graph + Guimera-Amaral participation coefficient
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    node_comm = {}
    for cid, cset in enumerate(comms):
        for u in cset:
            node_comm[u] = cid
    part = np.zeros(n, dtype=float)
    for u in G.nodes():
        k_u = G.degree(u, weight="weight")
        if k_u <= 0:
            continue
        comm_w = {}
        for v, data in G[u].items():
            cid = node_comm[v]
            comm_w[cid] = comm_w.get(cid, 0.0) + data["weight"]
        part[u - 1] = 1.0 - sum((w / k_u) ** 2 for w in comm_w.values())
    return part


def sparse_norm_adj(G, n):
    edges = list(G.edges(data="weight"))
    rows = [u - 1 for u, v, _ in edges] + [v - 1 for u, v, _ in edges] + list(range(n))
    cols = [v - 1 for u, v, _ in edges] + [u - 1 for u, v, _ in edges] + list(range(n))
    vals = [float(w) for _, _, w in edges] + [float(w) for _, _, w in edges] + [1.0] * n
    idx = torch.tensor([rows, cols], dtype=torch.long)
    v_t = torch.tensor(vals, dtype=torch.float32)
    adj = torch.sparse_coo_tensor(idx, v_t, (n, n)).coalesce()
    deg = torch.sparse.sum(adj, dim=1).to_dense().clamp(min=1e-9).pow(-0.5)
    r, c = adj.indices()
    norm_v = adj.values() * deg[r] * deg[c]
    return torch.sparse_coo_tensor(adj.indices(), norm_v, (n, n)).coalesce()


class TemporalGCNGRU(nn.Module):
    """Discrete-time Temporal GNN: Sparse 2-layer GCN per snapshot + GRU across time steps."""
    def __init__(self, in_dim, hid=16):
        super().__init__()
        self.gcn1 = nn.Linear(in_dim, hid)
        self.gcn2 = nn.Linear(hid, hid)
        self.gru = nn.GRUCell(hid, hid)
        self.head = nn.Linear(hid, 1)

    def encode_step(self, x, adj):
        h = torch.relu(self.gcn1(torch.sparse.mm(adj, x)))
        h = torch.relu(self.gcn2(torch.sparse.mm(adj, h)))
        return h

    def forward(self, xs, adjs):
        h = None
        for x, adj in zip(xs, adjs):
            z = self.encode_step(x, adj)
            h = z if h is None else self.gru(z, h)
        return self.head(h).squeeze(-1)


def temporal_gnn_ranking(data, seed=42):
    torch.manual_seed(seed)
    n = data.num_users
    rumor_tx = data.transactions[data.labels[data.transactions[:, 2] - 1] == 1]

    # Disjoint/cumulative snapshots T=1, 2, 3
    adjs, feats = [], []
    for p in (1, 2, 3):
        tx_p = rumor_tx[rumor_tx[:, 3] <= p]
        G_p = build_undirected_norm_graph(tx_p, n)
        adjs.append(sparse_norm_adj(G_p, n))
        # Node features: [log1p(deg), log1p(in_deg_dir), log1p(out_deg_dir), pagerank]
        in_d = np.bincount(tx_p[:, 0] - 1, minlength=n)  # SourceID acting
        out_d = np.bincount(tx_p[:, 1] - 1, minlength=n)  # TargetID receiving
        u_deg = np.array([G_p.degree(u) for u in range(1, n + 1)], dtype=np.float32)
        pr = nx.pagerank(G_p, alpha=0.85, weight="weight")
        pr_arr = np.array([pr[u] for u in range(1, n + 1)], dtype=np.float32)
        f = np.column_stack([np.log1p(u_deg), np.log1p(in_d), np.log1p(out_d), pr_arr * 1000.0]).astype(np.float32)
        f = (f - f.mean(0)) / (f.std(0) + 1e-6)
        feats.append(torch.tensor(f))

    # Self-supervised temporal target: predict log1p(T=3 active retweeting + structural degree) from T=1..2
    # Strictly NO access to GroundTruth.SIR_Ranking!
    tx3 = rumor_tx[rumor_tx[:, 3] <= 3]
    G3 = build_undirected_norm_graph(tx3, n)
    target_y = torch.tensor(np.log1p([G3.degree(u, weight="weight") for u in range(1, n + 1)]), dtype=torch.float32)

    model = TemporalGCNGRU(in_dim=4, hid=16)
    opt = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=1e-4)
    for _ in range(40):
        opt.zero_grad()
        pred = model(feats[:2], adjs[:2])
        loss = nn.functional.mse_loss(pred, target_y)
        loss.backward()
        opt.step()

    model.eval()
    with torch.inference_mode():
        # Score at T=1..2 and T=1..3
        score_p2 = model(feats[:2], adjs[:2]).numpy()
        score_p3 = model(feats[:3], adjs[:3]).numpy()
    return score_p2, score_p3


def main():
    from proposed_experiment import entropy, simulate
    seed = 42
    torch.set_num_threads(2)
    data = load_data(DEFAULT_DATA)
    n = data.num_users
    ref_pos = np.empty(n)
    ref_pos[data.sir - 1] = np.arange(n)

    print("Training Temporal GCN-GRU across Period 1..3...", flush=True)
    tgnn_p2, tgnn_p3 = temporal_gnn_ranking(data, seed=seed)

    rumor_tx = data.transactions[data.labels[data.transactions[:, 2] - 1] == 1]
    out_dir = Path(__file__).resolve().parent.parent / "outputs" / "new_improvements"
    out_dir.mkdir(parents=True, exist_ok=True)

    ranking_rows, sir_rows = [], []

    # Precompute per-period directed & undirected metrics for temporal persistence
    in_deg_hist = []
    for p in (1, 2, 3):
        tx_p = rumor_tx[rumor_tx[:, 3] <= p]
        in_deg_hist.append(np.bincount(tx_p[:, 0] - 1, minlength=n).astype(float))

    for p in (1, 2, 3):
        tx_p = rumor_tx[rumor_tx[:, 3] <= p]
        G_dir = build_directed_graph(tx_p, n)
        G_und = build_undirected_norm_graph(tx_p, n)

        # 5 dimensions requested in Improvement 3:
        # (1) Betweenness centrality (undirected target-normalized)
        bc_und = nx.betweenness_centrality(G_und, k=64, weight="cost", seed=seed, normalized=True)
        bc_arr = np.array([bc_und[u] for u in range(1, n + 1)])

        # (2) Degree centrality (undirected normalized + active retweeter degree)
        deg_arr = np.array([G_und.degree(u) for u in range(1, n + 1)], dtype=float)

        # (3) Community participation (Louvain)
        comm_arr = community_participation(G_und, n, seed=seed)

        # (4) Temporal interaction pattern (persistence across windows up to p)
        temp_arr = np.mean([(in_deg_hist[j] > 0).astype(float) for j in range(p)], axis=0) * np.log1p(in_deg_hist[p - 1])

        # (5) Diffusion-based influence (k-core + PageRank on directed TargetID->SourceID)
        pr_dir = nx.pagerank(G_dir, alpha=0.85, weight="weight")
        kc_und = nx.core_number(G_und)
        diff_arr = np.array([pr_dir[u] for u in range(1, n + 1)]) * np.array([np.log1p(kc_und[u]) for u in range(1, n + 1)])

        # Combine cleanly (min-max normalized equal & entropy)
        mat5 = np.column_stack([bc_arr, deg_arr, comm_arr, temp_arr, diff_arr])
        norm5, _, w5 = entropy(mat5)

        # Also test Improvement 3 with directed out_degree included for SIR spread vs structural
        mst_rank, _, _ = rank_period(data.transactions, data.labels, n, p, np.random.default_rng(seed))

        methods = {
            "MATLAB_MST (Original)": mst_rank,
            "Imp3: 5-Feature Composite (Equal)": np.argsort(-norm5.mean(1), kind="stable") + 1,
            "Imp3: 5-Feature Composite (Entropy)": np.argsort(-(norm5 @ w5), kind="stable") + 1,
            "Imp3: Community Participation Only": np.argsort(-comm_arr, kind="stable") + 1,
            "Imp3: Temporal Persistence Only": np.argsort(-temp_arr, kind="stable") + 1,
        }
        if p >= 2:
            t_score = tgnn_p2 if p == 2 else tgnn_p3
            methods["Imp2: Temporal GCN-GRU"] = np.argsort(-t_score, kind="stable") + 1

        for mname, rlist in methods.items():
            pos = np.empty(n)
            pos[rlist - 1] = np.arange(n)
            sp = float(spearmanr(pos, ref_pos).statistic)
            for ev in evaluate(rlist, data.sir):
                if ev["k"] in (50, 150, 300):
                    ranking_rows.append(dict(period=p, method=mname, spearman=sp, **ev))

        # Paired SIR spread on directed graph
        sim_rows = simulate(G_dir, methods, seed=seed, trials=5)
        for k_val in (10, 50):
            for mname in methods:
                vals = [r["infected"] for r in sim_rows if r["method"] == mname and r["k"] == k_val]
                sir_rows.append(dict(period=p, method=mname, k=k_val, sir_mean=float(np.mean(vals)), sir_std=float(np.std(vals))))
        print(f"Completed Period {p}", flush=True)

    write_rows(out_dir / "temporal_and_community_ranking.csv", ranking_rows)
    write_rows(out_dir / "temporal_and_community_sir.csv", sir_rows)
    print("Saved Temporal GNN + Imp3 results to", out_dir)


if __name__ == "__main__":
    main()

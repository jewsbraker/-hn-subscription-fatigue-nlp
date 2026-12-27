import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MANIFEST_FILE = BASE_DIR / "pipeline_manifest.json"
INPUT_FILE = BASE_DIR / "hn_subscription_fatigue_labeled.csv"

GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_step(step_num: int, total_steps: int, message: str, status: str = "RUN", elapsed: float | None = None):
    ts = f"{DIM}{now_str()}{RESET}"
    prefix = f"{ts}  {step_num} of {total_steps} {message:<62}"
    if status == "RUN":
        print(f"{prefix} [{CYAN}RUN{RESET}]")
    elif status == "OK":
        time_tag = f" in {elapsed:.2f}s" if elapsed is not None else ""
        print(f"{prefix} [{GREEN}OK{RESET}{time_tag}]")


def detect_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    cols = {c.lower(): c for c in df.columns}
    author_col = next((cols[c] for c in ["author_id", "author", "by", "user"] if c in cols), None)
    parent_col = next((cols[c] for c in ["reply_to_author", "parent_author", "target_author", "parent"] if c in cols), None)
    label_col = next((cols[c] for c in ["final_train_label", "label", "sentiment", "stance"] if c in cols), None)
    if not author_col or not label_col:
        print(f"{RED}Kolom author/label tidak ditemukan. Kolom tersedia: {list(df.columns)}{RESET}")
        sys.exit(1)
    return author_col, parent_col, label_col


def compute_dominant_non_neutral_stance(series: pd.Series) -> str:
    """Jika user punya opini emosional (Dissatisfied/Satisfied/Resigned), tonjolkan opini dominannya; jika murni faktual baru Neutral."""
    counts = series.value_counts()
    non_neutral = counts.drop(labels=["Neutral"], errors="ignore")
    if not non_neutral.empty and non_neutral.iloc[0] >= 2:
        return str(non_neutral.index[0])
    return str(counts.index[0])


def main():
    start_t = time.perf_counter()
    if not INPUT_FILE.exists():
        print(f"{RED}File {INPUT_FILE.name} tidak ditemukan di {BASE_DIR}{RESET}")
        sys.exit(1)

    print(f"\n{now_str()}  Running Upgraded Social Network Analysis (SNA) in: {BASE_DIR}\n")

    # STEP 1: Build Full Directed Reply Graph
    t0 = time.perf_counter()
    log_step(1, 4, "START construct full directed reply graph [networkx]", "RUN")
    df = pd.read_csv(INPUT_FILE)
    author_col, parent_col, label_col = detect_columns(df)

    # Gunakan prediksi classifier terbaik (models/transformer_best/) pada seluruh komentar untuk Integrasi
    best_tr_dir = BASE_DIR / "models" / "transformer_best"
    if best_tr_dir.exists() and "text" in df.columns:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(str(best_tr_dir))
        mod = AutoModelForSequenceClassification.from_pretrained(str(best_tr_dir)).to(device)
        mod.eval()
        texts = df["text"].fillna("").astype(str).tolist()
        preds = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                enc = tok(texts[i : i + 64], truncation=True, padding=True, max_length=160, return_tensors="pt").to(device)
                logits = mod(**enc).logits
                preds.extend([mod.config.id2label[idx] for idx in torch.argmax(logits, dim=-1).cpu().tolist()])
        df["predicted_stance"] = preds
        label_col = "predicted_stance"

    user_stance = df.groupby(author_col)[label_col].apply(compute_dominant_non_neutral_stance).to_dict()

    G = nx.DiGraph()
    for user, stance in user_stance.items():
        if pd.notna(user) and str(user).strip():
            G.add_node(str(user).strip(), stance=stance)

    if parent_col and parent_col in df.columns:
        valid_edges = df[[author_col, parent_col]].dropna()
        id_col = next((c for c in df.columns if c.lower() in ["post_id", "id", "comment_id"]), None)
        if id_col and valid_edges[parent_col].astype(str).str.isdigit().mean() > 0.5:
            id_to_author = dict(zip(df[id_col].astype(str), df[author_col].astype(str)))
            for _, row in valid_edges.iterrows():
                src = str(row[author_col]).strip()
                tgt = id_to_author.get(str(row[parent_col]).strip())
                if tgt and src != tgt and tgt in G:
                    if G.has_edge(src, tgt):
                        G[src][tgt]["weight"] += 1
                    else:
                        G.add_edge(src, tgt, weight=1)
        else:
            for _, row in valid_edges.iterrows():
                src = str(row[author_col]).strip()
                tgt = str(row[parent_col]).strip()
                if src and tgt and src != tgt:
                    if tgt not in G:
                        G.add_node(tgt, stance="Neutral")
                    if G.has_edge(src, tgt):
                        G[src][tgt]["weight"] += 1
                    else:
                        G.add_edge(src, tgt, weight=1)

    G.remove_nodes_from(list(nx.isolates(G)))
    log_step(1, 4, f"OK graph built: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges", "OK", time.perf_counter() - t0)

    # STEP 2: Centrality (>= 4 measures), Components, Community Detection & Bridge Accounts
    t1 = time.perf_counter()
    log_step(2, 4, "START centrality (5x), components, communities & bridges", "RUN")
    in_deg = nx.in_degree_centrality(G)
    out_deg = nx.out_degree_centrality(G)
    pagerank = nx.pagerank(G, weight="weight")
    betweenness = nx.betweenness_centrality(G, k=min(350, G.number_of_nodes()), seed=42)
    try:
        eigenvector = nx.eigenvector_centrality(G.to_undirected(), max_iter=500, weight="weight")
    except Exception:
        eigenvector = {n: 0.0 for n in G.nodes()}

    assortativity = nx.attribute_assortativity_coefficient(G, "stance")
    density = nx.density(G)
    num_wcc = nx.number_weakly_connected_components(G)
    num_scc = nx.number_strongly_connected_components(G)

    # Community detection: compare 2 Louvain resolutions (1.0 vs 1.5)
    U = G.to_undirected()
    comms_r1 = nx.community.louvain_communities(U, weight="weight", resolution=1.0, seed=42)
    mod_r1 = float(nx.community.modularity(U, comms_r1, weight="weight"))
    comms_r15 = nx.community.louvain_communities(U, weight="weight", resolution=1.5, seed=42)
    mod_r15 = float(nx.community.modularity(U, comms_r15, weight="weight"))

    node_to_comm = {}
    for cid, cnodes in enumerate(sorted(comms_r1, key=len, reverse=True)):
        for n in cnodes:
            node_to_comm[n] = cid
            G.nodes[n]["community"] = cid

    # Bridge accounts: high betweenness & neighbors spanning >= 2 communities
    bridge_records = []
    for n in G.nodes():
        nbrs = set(G.predecessors(n)) | set(G.successors(n))
        nbr_comms = {node_to_comm.get(nb, -1) for nb in nbrs} - {-1}
        if len(nbr_comms) >= 2 and betweenness[n] > 0:
            bridge_records.append({
                "hashed_user_id": n,
                "community_id": node_to_comm.get(n, -1),
                "communities_bridged": len(nbr_comms),
                "betweenness_centrality": round(betweenness[n], 6),
                "pagerank": round(pagerank[n], 6),
                "dominant_stance": G.nodes[n].get("stance", "Neutral"),
            })
    bridge_df = pd.DataFrame(bridge_records).sort_values(
        by=["communities_bridged", "betweenness_centrality"], ascending=[False, False]
    ).reset_index(drop=True)
    bridge_df.head(25).to_csv(BASE_DIR / "sna_bridge_accounts.csv", index=False, encoding="utf-8")

    # Matriks interaksi antar-sentimen (Siapa membalas siapa)
    stance_flows = []
    for u, v, data in G.edges(data=True):
        stance_flows.append({
            "from_stance": G.nodes[u].get("stance", "Neutral"),
            "to_stance": G.nodes[v].get("stance", "Neutral"),
            "replies": data.get("weight", 1),
        })
    flow_df = pd.DataFrame(stance_flows)
    flow_matrix = flow_df.pivot_table(index="from_stance", columns="to_stance", values="replies", aggfunc="sum", fill_value=0)
    flow_matrix.to_csv(BASE_DIR / "sna_stance_interaction_matrix.csv")

    # Integrasi Konten + Jaringan (Wajib >= 2 Temuan; dinyatakan sebagai asosiasi)
    df_int = df.copy()
    df_int["community_id"] = df_int[author_col].astype(str).map(node_to_comm).fillna(-1).astype(int)
    top5_comms = [c for c in pd.Series(list(node_to_comm.values())).value_counts().head(5).index]
    comm_stance_df = (
        df_int[df_int["community_id"].isin(top5_comms)]
        .groupby(["community_id", label_col])
        .size()
        .unstack(fill_value=0)
    )
    comm_stance_pct = comm_stance_df.div(comm_stance_df.sum(axis=1), axis=0) * 100.0
    comm_stance_pct.round(2).to_csv(BASE_DIR / "sna_community_stance_distribution.csv")

    top50_ids = set(sorted(pagerank, key=pagerank.get, reverse=True)[:50])
    central_mask = df_int[author_col].astype(str).isin(top50_ids)
    central_dissat = float((df_int[central_mask][label_col] == "Dissatisfied").mean() * 100.0) if central_mask.any() else 0.0
    periph_dissat = float((df_int[~central_mask][label_col] == "Dissatisfied").mean() * 100.0) if (~central_mask).any() else 0.0

    bridge_ids = set(bridge_df.head(50)["hashed_user_id"]) if not bridge_df.empty else set()
    bridge_mask = df_int[author_col].astype(str).isin(bridge_ids)
    bridge_dissat = float((df_int[bridge_mask][label_col] == "Dissatisfied").mean() * 100.0) if bridge_mask.any() else 0.0

    integration_findings = {
        "note": "Predictions are classifier model outputs; all findings represent statistical associations, not causal effects.",
        "community_comparison": {
            "louvain_res_1_0": {"communities": len(comms_r1), "modularity": round(mod_r1, 4)},
            "louvain_res_1_5": {"communities": len(comms_r15), "modularity": round(mod_r15, 4)},
        },
        "finding_1_community_stance_variation": comm_stance_pct.round(2).to_dict(orient="index"),
        "finding_2_central_and_bridge_vs_peripheral_dissatisfied_pct": {
            "top50_central_dissatisfied_pct": round(central_dissat, 2),
            "top50_bridge_dissatisfied_pct": round(bridge_dissat, 2),
            "peripheral_dissatisfied_pct": round(periph_dissat, 2),
        },
    }
    with open(BASE_DIR / "sna_integration_findings.json", "w", encoding="utf-8") as f:
        json.dump(integration_findings, f, indent=2)

    log_step(2, 4, f"OK modularity r1={mod_r1:.4f} ({len(comms_r1)} comms), r1.5={mod_r15:.4f} ({len(comms_r15)} comms)", "OK", time.perf_counter() - t1)

    # STEP 3: Export Top Actors CSV (dengan alias pendek User_01 dst agar mudah dibaca di tabel)
    t2 = time.perf_counter()
    log_step(3, 4, "START export Top-50 opinion leaders [sna_top_actors.csv]", "RUN")
    records = []
    for node in G.nodes():
        records.append({
            "hashed_user_id": node,
            "community_id": node_to_comm.get(node, -1),
            "dominant_stance": G.nodes[node].get("stance", "Neutral"),
            "replies_received_in_deg": G.in_degree(node),
            "replies_sent_out_deg": G.out_degree(node),
            "in_degree_centrality": round(in_deg[node], 6),
            "out_degree_centrality": round(out_deg[node], 6),
            "betweenness_centrality": round(betweenness[node], 6),
            "eigenvector_centrality": round(eigenvector[node], 6),
            "pagerank": round(pagerank[node], 6),
        })
    sna_df = pd.DataFrame(records).sort_values(by="pagerank", ascending=False).reset_index(drop=True)
    sna_df.insert(0, "actor_alias", [f"Actor_{i+1:02d}" for i in range(len(sna_df))])
    top_actors_path = BASE_DIR / "sna_top_actors.csv"
    sna_df.head(50).to_csv(top_actors_path, index=False, encoding="utf-8")
    log_step(3, 4, f"OK saved top actors to {top_actors_path.name}", "OK", time.perf_counter() - t2)

    # STEP 4: Render Giant Connected Component Dense Visualization (280 Core Connected Nodes)
    t3 = time.perf_counter()
    log_step(4, 4, "START render dense Giant Component graph [sna_network_graph.png]", "RUN")

    # Ambil Giant Weakly Connected Component agar tidak ada titik melayang sendirian
    largest_cc = max(nx.weakly_connected_components(G), key=len)
    giant_G = G.subgraph(largest_cc).copy()

    # Pilih 280 node paling aktif di dalam Giant Component
    giant_degrees = dict(giant_G.degree())
    core_nodes = sorted(giant_degrees, key=giant_degrees.get, reverse=True)[:280]
    subG = giant_G.subgraph(core_nodes).copy()
    subG.remove_nodes_from(list(nx.isolates(subG)))

    color_map = {
        "Dissatisfied": "#ff2a5f",      # Merah Neon Terang
        "Satisfied": "#00d285",         # Hijau Emerald
        "Resigned/Lock-in": "#ff9f1c",  # Oranye Emas
        "Neutral": "#4a5568",           # Abu-abu Gelap Elegan
    }

    node_colors = [color_map.get(subG.nodes[n].get("stance", "Neutral"), "#4a5568") for n in subG.nodes()]
    # Ukuran node proporsional terhadap jumlah balasan diterima
    node_sizes = [60 + (subG.in_degree(n) ** 1.35) * 18 for n in subG.nodes()]

    # Dark-mode academic figure agar warna sentimen menyala tajam
    fig, ax = plt.subplots(figsize=(16, 12), dpi=300)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    pos = nx.spring_layout(subG, k=0.28, iterations=80, seed=42)

    # Gambar garis lengkung (curved edges) agar terlihat organik dan padat
    nx.draw_networkx_edges(
        subG,
        pos,
        ax=ax,
        alpha=0.28,
        edge_color="#94a3b8",
        arrows=True,
        arrowsize=7,
        width=0.65,
        connectionstyle="arc3,rad=0.12",
    )

    nx.draw_networkx_nodes(
        subG,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.92,
        edgecolors="#f8fafc",
        linewidths=0.6,
    )

    # Label bersih memakai Alias + 4 digit hash untuk Top 15 Opinion Leaders
    alias_lookup = dict(zip(sna_df["hashed_user_id"], sna_df["actor_alias"]))
    top_15_nodes = [n for n in sna_df.head(15)["hashed_user_id"] if n in subG]
    for n in top_15_nodes:
        x, y = pos[n]
        short_label = f"{alias_lookup.get(n, 'Actor')} ({n[:4]})"
        txt = ax.text(
            x,
            y,
            short_label,
            fontsize=8.5,
            fontweight="bold",
            color="#ffffff",
            ha="center",
            va="center",
        )
        txt.set_path_effects([path_effects.Stroke(linewidth=2.2, foreground="#0f172a"), path_effects.Normal()])

    # Legend
    for lbl, hex_col in color_map.items():
        ax.scatter([], [], c=hex_col, s=130, edgecolors="white", linewidths=0.8, label=lbl)
    leg = ax.legend(
        scatterpoints=1,
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#475569",
        labelcolor="white",
        fontsize=10,
        title="Dominant User Stance",
        title_fontsize=11,
        loc="upper right",
    )
    leg.get_title().set_color("#f8fafc")
    leg.get_title().set_fontweight("bold")

    ax.set_title(
        f"Hacker News Subscription Fatigue Core Discourse Network (Giant Component: {subG.number_of_nodes()} Active Actors, {subG.number_of_edges()} Replies)",
        fontsize=14,
        fontweight="bold",
        color="#f8fafc",
        pad=16,
    )
    ax.axis("off")
    plt.tight_layout()

    graph_path = BASE_DIR / "sna_network_graph.png"
    plt.savefig(graph_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close()

    # Update manifest
    manifest = {}
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    manifest.update({
        "sna_nodes": G.number_of_nodes(),
        "sna_edges": G.number_of_edges(),
        "sna_giant_component_nodes": len(largest_cc),
        "sna_wcc_count": num_wcc,
        "sna_scc_count": num_scc,
        "sna_density": round(float(density), 6),
        "sna_stance_assortativity": round(float(assortativity), 4),
        "sna_community_comparison": integration_findings["community_comparison"],
        "sna_integration_findings": integration_findings["finding_2_central_and_bridge_vs_peripheral_dissatisfied_pct"],
        "sna_completed_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log_step(4, 4, f"OK saved high-contrast network graph to {graph_path.name}", "OK", time.perf_counter() - t3)

    print(f"""
{GREEN}{BOLD}
  ██████╗  ██████╗ ███╗   ██╗███████╗    ██╗
  ██╔══██╗██╔═══██╗████╗  ██║██╔════╝    ██║
  ██║  ██║██║   ██║██╔██╗ ██║█████╗      ██║
  ██║  ██║██║   ██║██║╚██╗██║██╔══╝      ╚═╝
  ██████╔╝╚██████╔╝██║ ╚████║███████╗    ██╗
  ╚═════╝  ╚═════╝ ╚═╝  ╚═══╝╚══════╝    ╚═╝
{RESET}
{BOLD}Upgraded SNA Pipeline completed in {time.perf_counter() - start_t:.2f}s{RESET}

  • {BOLD}Total Network Size{RESET}        : {CYAN}{G.number_of_nodes():,} users{RESET} | {CYAN}{G.number_of_edges():,} reply edges{RESET}
  • {BOLD}Giant Component Size{RESET}      : {CYAN}{len(largest_cc):,} connected users{RESET}
  • {BOLD}Stance Assortativity (r){RESET}  : {YELLOW}{BOLD}{assortativity:.4f}{RESET}
  • {BOLD}Stance Interaction Matrix{RESET} : {GREEN}sna_stance_interaction_matrix.csv{RESET}
  • {BOLD}Top Actors Table{RESET}          : {GREEN}{top_actors_path.name}{RESET} (with clean Actor_01..50 aliases)
  • {BOLD}Dense Network Graph{RESET}       : {GREEN}{graph_path.name}{RESET}
""")


if __name__ == "__main__":
    main()
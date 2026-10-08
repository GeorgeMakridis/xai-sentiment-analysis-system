from __future__ import annotations

"""
Plots for the UC3 results, rendered to PNG bytes.

Ported from uc3_telecom/explore_instance.py (plot_input, plot_solution and the
plot halves of global_nearest_stat / global_greedy_stat).
Key adaptations:
  - Each function returns PNG bytes instead of saving to a path or showing.
  - Figures are built with matplotlib's object API (no pyplot state), so
    concurrent requests cannot draw on each other's figure.
  - The dataset-level plots take the rows computed in instance.py.
"""
import io

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

# One distinct colour per server (up to 20)
SERVER_COLORS = matplotlib.colormaps["tab20"].colors


def _to_png(fig: Figure) -> bytes:
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    return buf.getvalue()


def _server_color(j: int):
    return SERVER_COLORS[j % len(SERVER_COLORS)]


# --- Instance level ---

def plot_input(data: dict) -> bytes:
    """Geographic layout + demand distributions."""
    servers = data["servers"]
    users = data["users"]

    fig = Figure(figsize=(16, 6))
    fig.suptitle(
        f"INPUT — {data['dataset']} / {data['instance']}  "
        f"({len(users)} UEs, {len(servers)} servers)",
        fontsize=13, fontweight="bold"
    )

    # --- 1a: geographic map ---
    ax_map = fig.add_subplot(1, 3, 1)
    ax_map.set_title("Geographic Layout")

    # coverage circles
    for s in servers:
        # approximate 1 km in degrees lat/lon (rough, good enough for map)
        deg = s["coverage"] / 111.0
        ax_map.add_patch(Circle(
            (s["longitude"], s["latitude"]), deg,
            color=_server_color(s["id"]), alpha=0.12, zorder=1
        ))

    # UEs
    ax_map.scatter(
        [u["longitude"] for u in users], [u["latitude"] for u in users],
        s=20, color="steelblue", zorder=3, label="UE", alpha=0.7
    )

    # Servers
    for s in servers:
        ax_map.scatter(s["longitude"], s["latitude"],
                       s=120, color=_server_color(s["id"]), marker="s", zorder=4,
                       edgecolors="black", linewidths=0.7)
        ax_map.annotate(str(s["id"]), (s["longitude"], s["latitude"]),
                        textcoords="offset points", xytext=(5, 4), fontsize=7, fontweight="bold")

    ax_map.set_xlabel("Longitude")
    ax_map.set_ylabel("Latitude")
    ue_patch = Patch(color="steelblue", label="UE")
    srv_patch = Patch(color="gray", label="Server (coloured circle = coverage)")
    ax_map.legend(handles=[ue_patch, srv_patch], fontsize=7, loc="lower right")
    ax_map.set_aspect("equal")

    # --- 1b / 1c: demand histograms ---
    panels = [
        ("cpu_demand", "cpu_cap", "CPU", "steelblue", "CPU demand (units)"),
        ("mem_demand", "mem_cap", "MEM", "mediumpurple", "MEM demand (MB)"),
    ]
    for k, (demand_key, cap_key, name, color, xlabel) in enumerate(panels):
        ax = fig.add_subplot(1, 3, 2 + k)
        ax.set_title(f"UE {name} Demand Distribution")
        demands = [u[demand_key] for u in users]
        mean = float(np.mean(demands))
        ax.hist(demands, bins=15, color=color, edgecolor="white", linewidth=0.5)
        ax.axvline(mean, color="red", linestyle="--", linewidth=1.2,
                   label=f"mean = {mean:.1f}")
        cap = servers[0][cap_key]
        ax.axvline(cap, color="orange", linestyle="-", linewidth=1.2,
                   label=f"server {name} cap = {cap}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of UEs")
        ax.legend(fontsize=8)

    return _to_png(fig)


def plot_solution(data: dict) -> bytes:
    """Assignment map + server utilisation + CPU bin-packing view."""
    servers = data["servers"]
    users = data["users"]
    user_by_id = data["user_by_id"]
    server_by_id = data["server_by_id"]
    assignments = data["assignments"]
    active_servers = data["active_servers"]
    server_load = data["server_load"]
    n_s = len(servers)

    fig = Figure(figsize=(18, 6))
    fig.suptitle(
        f"SOLUTION — {data['dataset']} / {data['instance']}  "
        f"(Gurobi, {data['elapsed_s']:.3f}s,  obj={data['objective']:.4f})",
        fontsize=13, fontweight="bold"
    )

    # --- 2a: assignment map ---
    ax_map = fig.add_subplot(1, 3, 1)
    ax_map.set_title("UE–Server Assignments")

    # draw assignment lines
    for uid, j in assignments.items():
        u = user_by_id[uid]
        s = server_by_id[j]
        ax_map.plot(
            [u["longitude"], s["longitude"]],
            [u["latitude"], s["latitude"]],
            color=_server_color(j), alpha=0.25, linewidth=0.7, zorder=1
        )

    # UEs — coloured by assigned server, black cross if unserved
    for u in users:
        uid = u["id"]
        if uid in assignments:
            ax_map.scatter(u["longitude"], u["latitude"],
                           s=20, color=_server_color(assignments[uid]), zorder=3, alpha=0.8)
        else:
            ax_map.scatter(u["longitude"], u["latitude"],
                           s=30, color="black", marker="x", zorder=4, linewidths=1.2)

    # servers
    for s in servers:
        j = s["id"]
        marker = "s" if j in active_servers else "D"
        edgecolor = "black" if j in active_servers else "grey"
        ax_map.scatter(s["longitude"], s["latitude"],
                       s=150, color=_server_color(j), marker=marker,
                       zorder=5, edgecolors=edgecolor, linewidths=1.2)
        ax_map.annotate(str(j), (s["longitude"], s["latitude"]),
                        textcoords="offset points", xytext=(5, 4),
                        fontsize=7, fontweight="bold")

    legend_handles = [
        Patch(color="grey", label="UE (coloured = assigned server)"),
        Line2D([0], [0], marker="x", color="black", linestyle="None",
               markersize=7, label="Unserved UE"),
        Line2D([0], [0], marker="s", color="grey", linestyle="None",
               markersize=8, label="Active server"),
        Line2D([0], [0], marker="D", color="grey", linestyle="None",
               markersize=8, markeredgecolor="grey", label="Idle server"),
    ]
    ax_map.legend(handles=legend_handles, fontsize=6, loc="lower right")
    ax_map.set_xlabel("Longitude")
    ax_map.set_ylabel("Latitude")
    ax_map.set_aspect("equal")

    # --- 2b: server utilisation bars ---
    ax_util = fig.add_subplot(1, 3, 2)
    ax_util.set_title("Server Resource Utilisation")

    server_ids = list(range(n_s))
    cpu_pcts = [100 * server_load[j]["cpu_used"] / server_load[j]["cpu_cap"] for j in server_ids]
    mem_pcts = [100 * server_load[j]["mem_used"] / server_load[j]["mem_cap"] for j in server_ids]

    x = np.arange(n_s)
    width = 0.35
    bars_cpu = ax_util.bar(x - width/2, cpu_pcts, width, label="CPU %", color="steelblue", alpha=0.85)
    bars_mem = ax_util.bar(x + width/2, mem_pcts, width, label="MEM %", color="mediumpurple", alpha=0.85)

    ax_util.axhline(100, color="red", linestyle="--", linewidth=1.2, label="Capacity limit")
    ax_util.set_xticks(x)
    ax_util.set_xticklabels(
        [f"S{j}\n({'ON' if j in active_servers else 'off'})" for j in server_ids],
        fontsize=8
    )
    ax_util.set_ylabel("Utilisation (%)")
    ax_util.set_ylim(0, 115)
    ax_util.legend(fontsize=8)

    # label bars above 80%
    for bar in list(bars_cpu) + list(bars_mem):
        h = bar.get_height()
        if h > 80:
            ax_util.text(bar.get_x() + bar.get_width() / 2, h + 1,
                         f"{h:.0f}%", ha="center", va="bottom", fontsize=6.5)

    # --- 2c: CPU bin-packing view ---
    ax_pack = fig.add_subplot(1, 3, 3)
    ax_pack.set_title("CPU Bin Packing — who is on which server")

    # one horizontal bar per server; each segment = one UE, width = CPU demand
    for j in range(n_s):
        load = server_load[j]
        cpu_cap = load["cpu_cap"]
        offset = 0
        # sort UEs by demand descending for a cleaner visual
        ues_sorted = sorted(load["ues"], key=lambda i: user_by_id[i]["cpu_demand"], reverse=True)
        for uid in ues_sorted:
            demand = user_by_id[uid]["cpu_demand"]
            # UE colour: hash on uid for variety within the server colour family
            frac = (uid % 7) / 7.0
            base = np.array(_server_color(j)[:3])
            color = np.clip(base * (0.55 + 0.45 * frac), 0, 1)
            ax_pack.barh(j, demand, left=offset, height=0.6,
                         color=color, edgecolor="white", linewidth=0.4)
            offset += demand

        # capacity marker
        ax_pack.plot([cpu_cap, cpu_cap], [j - 0.4, j + 0.4],
                     color="red", linewidth=1.5, zorder=5)

        # slack label
        slack = cpu_cap - load["cpu_used"]
        ax_pack.text(cpu_cap + 0.5, j, f"  slack={slack}",
                     va="center", fontsize=7, color="red" if slack == 0 else "dimgray")

    ax_pack.set_yticks(range(n_s))
    ax_pack.set_yticklabels(
        [f"S{j} ({'ON' if j in active_servers else 'off'}, {len(server_load[j]['ues'])} UEs)"
         for j in range(n_s)],
        fontsize=8
    )
    ax_pack.set_xlabel("CPU demand (units)")
    ax_pack.invert_yaxis()
    # legend: red tick = capacity limit
    ax_pack.plot([], [], color="red", linewidth=1.5, label="CPU capacity limit")
    ax_pack.legend(fontsize=8, loc="lower right")

    return _to_png(fig)


# --- Dataset level ---

def _instance_ticks(ax, x, rows):
    ax.set_xticks(x)
    ax.set_xticklabels([r["instance"] for r in rows], rotation=20, ha="right", fontsize=8)


def plot_global_nearest_stat(rows: list[dict], dataset: str) -> bytes:
    """Statistic 1 across instances: proximity breakdown + service rate vs fragility."""
    fig = Figure(figsize=(14, 5))
    axes = fig.subplots(1, 2)
    fig.suptitle(f"Global Statistic 1 — Nearest-possible assignments  [{dataset}]",
                 fontsize=12, fontweight="bold")

    x = np.arange(len(rows))
    width = 0.25
    col = lambda c: np.array([r[c] for r in rows])

    # left: stacked bar — nearest / forced / opt_choice (must sum to 100% of served)
    ax = axes[0]
    ax.bar(x, col("pct_nearest"), width*3, label="Assigned to nearest", color="seagreen", alpha=0.85)
    ax.bar(x, col("pct_forced"), width*3, label="Forced away (capacity)", color="tomato", alpha=0.85,
           bottom=col("pct_nearest"))
    ax.bar(x, col("pct_opt_choice"), width*3, label="Deviated (optimizer choice)", color="steelblue", alpha=0.85,
           bottom=col("pct_nearest") + col("pct_forced"))
    _instance_ticks(ax, x, rows)
    ax.set_ylabel("% of served UEs")
    ax.set_ylim(0, 110)
    ax.axhline(100, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Assignment proximity breakdown")
    ax.legend(fontsize=8)

    # right: pct_served + pct_critical as grouped bars
    ax2 = axes[1]
    ax2.bar(x - width/2, col("pct_served"), width, label="% UEs served", color="steelblue", alpha=0.85)
    ax2.bar(x + width/2, col("pct_critical"), width, label="% served with CRITICAL fragility", color="tomato", alpha=0.85)
    _instance_ticks(ax2, x, rows)
    ax2.set_ylabel("%")
    ax2.set_ylim(0, 110)
    ax2.set_title("Service rate vs fragility")
    ax2.legend(fontsize=8)

    return _to_png(fig)


def plot_global_greedy_stat(rows: list[dict], dataset: str) -> bytes:
    """Statistic 2 across instances: service rate and assignment overlap vs greedy."""
    fig = Figure(figsize=(14, 5))
    axes = fig.subplots(1, 2)
    fig.suptitle(f"Global Statistic 2 — Greedy baseline deviation  [{dataset}]",
                 fontsize=12, fontweight="bold")

    x = np.arange(len(rows))
    width = 0.35
    col = lambda c: np.array([r[c] for r in rows])

    # left: service rate comparison
    ax = axes[0]
    ax.bar(x - width/2, col("pct_gurobi_served"), width,
           label="Gurobi", color="steelblue", alpha=0.85)
    ax.bar(x + width/2, col("pct_greedy_served"), width,
           label="Greedy", color="orange", alpha=0.85)
    _instance_ticks(ax, x, rows)
    ax.set_ylabel("% UEs served")
    ax.set_ylim(0, 110)
    ax.set_title("Service rate: Gurobi vs Greedy")
    ax.legend(fontsize=9)

    # right: matching % (how similar the two solutions are)
    ax2 = axes[1]
    matching = col("pct_matching")
    colors = ["seagreen" if v >= 80 else "orange" if v >= 50 else "tomato"
              for v in matching]
    ax2.bar(x, matching, color=colors, alpha=0.85)
    ax2.axhline(80, color="seagreen", linestyle="--", linewidth=1, label="80% (greedy ≈ optimal)")
    ax2.axhline(50, color="orange", linestyle="--", linewidth=1, label="50% (moderate overlap)")
    _instance_ticks(ax2, x, rows)
    ax2.set_ylabel("% assignments matching Gurobi")
    ax2.set_ylim(0, 110)
    ax2.set_title("Assignment overlap: Greedy vs Gurobi")
    ax2.legend(fontsize=8)

    return _to_png(fig)

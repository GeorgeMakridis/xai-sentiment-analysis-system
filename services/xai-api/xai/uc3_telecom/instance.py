from __future__ import annotations

"""
Instance-level and dataset-level analyses for UC3 telecom (Edge User Assignment).

Ported from uc3_telecom/explore_instance.py.
Key adaptations:
  - Functions return dicts / lists of dicts; text and plots live in text.py
    and plots.py (the originals printed and plotted inline).
  - overview() carries the numbers of the original explain_input() and
    explain_solution() narratives.
  - The dataset-level functions take already-loaded instances, so the caller
    decides where they come from (MinIO in the service).
"""
import numpy as np

from xai.uc3_telecom.ue import (
    FRAGILITY_LEVELS,
    explain_ue_assignment, explain_ue_rejection, explain_ue_fragility,
)

NEAREST_COLUMNS = ["pct_served", "pct_nearest", "pct_forced", "pct_opt_choice", "pct_critical"]
GREEDY_COLUMNS = ["pct_gurobi_served", "pct_greedy_served", "extra_served",
                  "pct_matching", "n_gurobi_active", "n_greedy_active"]


def _stats(values: list) -> dict:
    return dict(min=min(values), max=max(values), avg=float(np.mean(values)))


# --- Overview (numbers behind the input / solution narratives) ---

def overview(data: dict) -> dict:
    """Describe the problem input and the stored solution in numbers."""
    servers = data["servers"]
    users = data["users"]
    assignments = data["assignments"]
    active_servers = data["active_servers"]
    server_load = data["server_load"]

    n_u = len(users)
    n_served = len(assignments)

    server_rows = []
    for s in servers:
        j = s["id"]
        load = server_load[j]
        active = j in active_servers
        cpu_pct = 100 * load["cpu_used"] / load["cpu_cap"] if load["cpu_cap"] else 0
        mem_pct = 100 * load["mem_used"] / load["mem_cap"] if load["mem_cap"] else 0
        server_rows.append(dict(
            server=j,
            active=active,
            n_ues=len(load["ues"]),
            cpu_pct=cpu_pct,
            mem_pct=mem_pct,
            bottleneck=("CPU" if cpu_pct >= mem_pct else "MEM") if active else None,
            cpu_slack=load["cpu_cap"] - load["cpu_used"],
            mem_slack=load["mem_cap"] - load["mem_used"],
        ))

    # utilisation over active servers only
    active_rows = [r for r in server_rows if r["active"]]
    cpu_util = mem_util = bottleneck = None
    if active_rows:
        cpu_util = dict(avg=float(np.mean([r["cpu_pct"] for r in active_rows])),
                        max=max(r["cpu_pct"] for r in active_rows))
        mem_util = dict(avg=float(np.mean([r["mem_pct"] for r in active_rows])),
                        max=max(r["mem_pct"] for r in active_rows))
        bottleneck = "CPU" if cpu_util["avg"] > mem_util["avg"] else "MEM"

    assigned_dists = [data["user_by_id"][i]["distances"][j] for i, j in assignments.items()]

    return dict(
        input=dict(
            n_ues=n_u,
            n_servers=len(servers),
            cpu_demand=_stats([u["cpu_demand"] for u in users]),
            mem_demand=_stats([u["mem_demand"] for u in users]),
            cpu_capacity=_stats([s["cpu_cap"] for s in servers]),
            mem_capacity=_stats([s["mem_cap"] for s in servers]),
            coverage_km=_stats([s["coverage"] for s in servers]),
            reachable_ues_per_server=_stats([len(s["possible_users"]) for s in servers]),
        ),
        solution=dict(
            elapsed_s=data["elapsed_s"],
            objective=data["objective"],
            n_served=n_served,
            n_unserved=n_u - n_served,
            pct_served=100 * n_served / n_u,
            n_active_servers=len(active_servers),
            cpu_utilisation_pct=cpu_util,
            mem_utilisation_pct=mem_util,
            bottleneck=bottleneck,
            assigned_dist_km=_stats(assigned_dists) if assigned_dists else None,
            unserved_ues=[u["id"] for u in users if u["id"] not in assignments],
        ),
        servers=server_rows,
    )


# --- Instance summary (aggregated per-UE explanations) ---

def summarise_instance(data: dict) -> dict:
    """Run the three per-UE explanations across all UEs and aggregate the findings."""
    users = data["users"]
    assignments = data["assignments"]

    served_ids = list(assignments.keys())
    unserved_ids = [u["id"] for u in users if u["id"] not in assignments]

    assignment_results = {uid: explain_ue_assignment(data, uid) for uid in served_ids}
    fragility_results = {uid: explain_ue_fragility(data, uid) for uid in served_ids}
    rejection_results = {uid: explain_ue_rejection(data, uid) for uid in unserved_ids}

    # --- assignment breakdown ---
    not_nearest = [r for r in assignment_results.values() if not r["is_nearest"]]
    forced = [r for r in not_nearest if r["nearest_reason"] == "capacity_exhausted"]
    opt_choice = [r for r in not_nearest if r["nearest_reason"] == "optimizer_choice"]
    top_forced = sorted(forced, key=lambda r: r["assigned_dist"] - r["nearest_dist"], reverse=True)[:3]

    # --- fragility breakdown ---
    frag_levels = [r["fragility_level"] for r in fragility_results.values()]

    # --- rejection breakdown ---
    by_reason = {reason: [r for r in rejection_results.values() if r["reason"] == reason]
                 for reason in ["coverage_gap", "capacity_exhausted", "optimizer_choice"]}

    # --- per-UE index (file order) ---
    ues = []
    for u in users:
        uid = u["id"]
        if uid in assignments:
            a = assignment_results[uid]
            ues.append(dict(
                ue_id=uid, served=True, server=assignments[uid],
                is_nearest=a["is_nearest"], nearest_reason=a["nearest_reason"],
                fragility_level=fragility_results[uid]["fragility_level"],
            ))
        else:
            ues.append(dict(ue_id=uid, served=False, reason=rejection_results[uid]["reason"]))

    return dict(
        dataset=data["dataset"],
        instance=data["instance"],
        n_ues=len(users),
        n_served=len(served_ids),
        n_unserved=len(unserved_ids),
        n_nearest=len(assignment_results) - len(not_nearest),
        n_forced=len(forced),
        n_optimizer_choice=len(opt_choice),
        top_forced=[dict(
            ue_id=r["ue_id"],
            nearest_server=r["nearest_server"],
            assigned_server=r["assigned_server"],
            deviation=r["assigned_dist"] - r["nearest_dist"],
        ) for r in top_forced],
        fragility_counts={lvl: frag_levels.count(lvl) for lvl in FRAGILITY_LEVELS},
        critical_ues=[uid for uid, r in fragility_results.items()
                      if r["fragility_level"] == "CRITICAL"],
        n_coverage_gap=len(by_reason["coverage_gap"]),
        capacity_exhausted=by_reason["capacity_exhausted"],
        optimizer_dropped=by_reason["optimizer_choice"],
        ues=ues,
    )


# --- Statistic 1: nearest-possible assignments ---

def nearest_stat(data: dict) -> dict | None:
    """Statistic 1 for one instance. Returns None when no UE is served."""
    assignments = data["assignments"]
    served_ids = list(assignments.keys())
    n_u = len(data["users"])
    n_served = len(served_ids)

    if n_served == 0:
        return None

    a_results = [explain_ue_assignment(data, uid) for uid in served_ids]
    f_results = [explain_ue_fragility(data, uid) for uid in served_ids]

    nearest = sum(1 for r in a_results if r["is_nearest"])
    forced = sum(1 for r in a_results if r["nearest_reason"] == "capacity_exhausted")
    opt_choice = sum(1 for r in a_results if r["nearest_reason"] == "optimizer_choice")
    critical = sum(1 for r in f_results if r["fragility_level"] == "CRITICAL")

    return dict(
        instance=data["instance"],
        n_ues=n_u,
        n_served=n_served,
        pct_served=100 * n_served / n_u,
        pct_nearest=100 * nearest / n_served,
        pct_forced=100 * forced / n_served,
        pct_opt_choice=100 * opt_choice / n_served,
        pct_critical=100 * critical / n_served,
    )


# --- Statistic 2: greedy baseline deviation ---

def run_greedy(data: dict) -> dict:
    """
    Run the greedy heuristic on an instance and return its assignment dict.

    Algorithm: sort UEs by distance to their nearest reachable server
    (closest first), then assign each UE to the nearest server that still
    has enough residual capacity. Skip the UE if no feasible server exists.
    """
    reachable = data["reachable"]
    residual = {s["id"]: [s["cpu_cap"], s["mem_cap"]] for s in data["servers"]}

    def nearest_dist(u):
        return min((u["distances"][j] for j in reachable[u["id"]]), default=float("inf"))

    assignments = {}
    for u in sorted(data["users"], key=nearest_dist):
        dists = u["distances"]
        for j in sorted(reachable[u["id"]], key=lambda j: dists[j]):
            if residual[j][0] >= u["cpu_demand"] and residual[j][1] >= u["mem_demand"]:
                assignments[u["id"]] = j
                residual[j][0] -= u["cpu_demand"]
                residual[j][1] -= u["mem_demand"]
                break

    return assignments


def greedy_stat(data: dict) -> dict:
    """Statistic 2 for one instance: compare the stored solution to the greedy baseline."""
    gurobi_assign = data["assignments"]
    greedy_assign = run_greedy(data)

    n_u = len(data["users"])
    n_gurobi_served = len(gurobi_assign)
    n_greedy_served = len(greedy_assign)

    # UEs served by both; of those, how many went to the same server?
    both = set(gurobi_assign) & set(greedy_assign)
    matching = sum(1 for i in both if gurobi_assign[i] == greedy_assign[i])

    return dict(
        instance=data["instance"],
        n_ues=n_u,
        n_gurobi_served=n_gurobi_served,
        n_greedy_served=n_greedy_served,
        pct_gurobi_served=100 * n_gurobi_served / n_u,
        pct_greedy_served=100 * n_greedy_served / n_u,
        extra_served=n_gurobi_served - n_greedy_served,
        n_matching_assignments=matching,
        pct_matching=100 * matching / n_gurobi_served if n_gurobi_served else 0,
        n_gurobi_active=len(set(gurobi_assign.values())),
        n_greedy_active=len(set(greedy_assign.values())),
        greedy_assign=greedy_assign,
    )


# --- Dataset level: both statistics across instances ---

def column_means(rows: list[dict], columns: list[str]) -> dict:
    return {c: float(np.mean([r[c] for r in rows])) for c in columns}


def global_nearest_stat(instances: list[dict]) -> list[dict]:
    """Statistic 1 across instances: one row per instance with at least one served UE."""
    rows = [nearest_stat(data) for data in instances]
    return [r for r in rows if r]


def global_greedy_stat(instances: list[dict]) -> list[dict]:
    """Statistic 2 across instances: one row per instance."""
    rows = []
    for data in instances:
        row = greedy_stat(data)
        row.pop("greedy_assign")
        rows.append(row)
    return rows

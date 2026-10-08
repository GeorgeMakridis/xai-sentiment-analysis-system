from __future__ import annotations

"""
Per-UE explanations for UC3 telecom (Edge User Assignment).

Ported from uc3_telecom/explore_instance.py.
Key adaptations:
  - Each function only computes and returns a dict; the human-readable text
    lives in text.py (the originals printed it).
  - Result dicts carry the extra fields the text needs (demand, reachable).
"""

FRAGILITY_LEVELS = ["CRITICAL", "HIGH", "MODERATE", "LOW"]


def is_served(data: dict, ue_id: int) -> bool:
    return ue_id in data["assignments"]


def explain_ue_assignment(data: dict, ue_id: int) -> dict:
    """
    Why was UE `ue_id` assigned to the server it ended up on?
    Only valid for served UEs; raises ValueError for unserved ones.
    """
    assignments = data["assignments"]
    server_load = data["server_load"]

    if ue_id not in assignments:
        raise ValueError(f"UE {ue_id} is not served. Use explain_ue_rejection() instead.")

    u = data["user_by_id"][ue_id]
    cpu_dem, mem_dem = u["cpu_demand"], u["mem_demand"]
    distances = u["distances"]
    assigned_j = assignments[ue_id]
    reachable = data["reachable"][ue_id]

    # nearest reachable server (by distance)
    nearest_j = min(reachable, key=lambda j: distances[j])
    nearest_dist = distances[nearest_j]
    assigned_dist = distances[assigned_j]
    is_nearest = (assigned_j == nearest_j)

    # residual capacity on assigned server
    load = server_load[assigned_j]
    cpu_slack = load["cpu_cap"] - load["cpu_used"]
    mem_slack = load["mem_cap"] - load["mem_used"]

    # if not nearest: why was nearest skipped?
    nearest_reason = None
    if not is_nearest:
        nearest_load = server_load[nearest_j]
        nearest_cpu_slack = nearest_load["cpu_cap"] - nearest_load["cpu_used"]
        nearest_mem_slack = nearest_load["mem_cap"] - nearest_load["mem_used"]
        if nearest_cpu_slack < cpu_dem or nearest_mem_slack < mem_dem:
            nearest_reason = "capacity_exhausted"
        else:
            nearest_reason = "optimizer_choice"

    return dict(
        ue_id=ue_id,
        cpu_demand=cpu_dem,
        mem_demand=mem_dem,
        reachable=reachable,
        n_reachable=len(reachable),
        assigned_server=assigned_j,
        assigned_dist=assigned_dist,
        nearest_server=nearest_j,
        nearest_dist=nearest_dist,
        is_nearest=is_nearest,
        nearest_reason=nearest_reason,
        cpu_slack=cpu_slack,
        mem_slack=mem_slack,
        cpu_slack_pct=100 * cpu_slack / load["cpu_cap"],
        mem_slack_pct=100 * mem_slack / load["mem_cap"],
    )


def explain_ue_rejection(data: dict, ue_id: int) -> dict:
    """
    Why was UE `ue_id` left unserved?
    Only valid for unserved UEs; raises ValueError for served ones.
    """
    assignments = data["assignments"]
    server_load = data["server_load"]

    if ue_id in assignments:
        raise ValueError(f"UE {ue_id} is served (on server {assignments[ue_id]}). "
                         "Use explain_ue_assignment() instead.")

    u = data["user_by_id"][ue_id]
    cpu_dem, mem_dem = u["cpu_demand"], u["mem_demand"]
    reachable = data["reachable"][ue_id]

    blocking_servers = []
    if not reachable:
        reason = "coverage_gap"
    else:
        # for each reachable server, show which resource is the blocker
        for j in reachable:
            load = server_load[j]
            cpu_slack = load["cpu_cap"] - load["cpu_used"]
            mem_slack = load["mem_cap"] - load["mem_used"]
            cpu_ok = cpu_slack >= cpu_dem
            mem_ok = mem_slack >= mem_dem
            if not (cpu_ok and mem_ok):
                blocker = []
                if not cpu_ok:
                    blocker.append(f"CPU short by {cpu_dem - cpu_slack}")
                if not mem_ok:
                    blocker.append(f"MEM short by {mem_dem - mem_slack}")
                blocking_servers.append(dict(server=j, blocker=", ".join(blocker)))
        # every reachable server blocked -> capacity; otherwise the optimizer dropped it
        feasible = len(reachable) - len(blocking_servers)
        reason = "capacity_exhausted" if not feasible else "optimizer_choice"

    return dict(
        ue_id=ue_id,
        cpu_demand=cpu_dem,
        mem_demand=mem_dem,
        reason=reason,
        n_reachable=len(reachable),
        reachable=reachable,
        blocking_servers=blocking_servers,
    )


def explain_ue_fragility(data: dict, ue_id: int) -> dict:
    """
    How fragile is UE `ue_id`'s assignment?

    (i)  UE's demand as % of its server's total capacity.
    (ii) Server's remaining slack in absolute units and as % of the UE's own demand.

    Only valid for served UEs; raises ValueError for unserved ones.
    """
    assignments = data["assignments"]

    if ue_id not in assignments:
        raise ValueError(f"UE {ue_id} is not served. Fragility is only defined for served UEs.")

    u = data["user_by_id"][ue_id]
    cpu_dem, mem_dem = u["cpu_demand"], u["mem_demand"]
    assigned_j = assignments[ue_id]
    load = data["server_load"][assigned_j]

    # (ii) slack after full assignment
    cpu_slack = load["cpu_cap"] - load["cpu_used"]
    mem_slack = load["mem_cap"] - load["mem_used"]

    # fragility score: slack as % of this UE's own demand
    # low ratio = fragile (server is nearly full relative to this UE's size)
    cpu_fragility = 100 * cpu_slack / cpu_dem if cpu_dem > 0 else float("inf")
    mem_fragility = 100 * mem_slack / mem_dem if mem_dem > 0 else float("inf")

    # overall fragility label driven by the bottleneck resource
    bottleneck_fragility = min(cpu_fragility, mem_fragility)
    if bottleneck_fragility == 0:
        level = "CRITICAL"
        label = "CRITICAL — server is at full capacity, any demand increase breaks this assignment"
    elif bottleneck_fragility < 25:
        level = "HIGH"
        label = "HIGH — server slack is less than 25% of this UE's demand"
    elif bottleneck_fragility < 100:
        level = "MODERATE"
        label = "MODERATE — server has some room but less than one extra UE of this size"
    else:
        level = "LOW"
        label = "LOW — server has comfortable slack"

    return dict(
        ue_id=ue_id,
        cpu_demand=cpu_dem,
        mem_demand=mem_dem,
        assigned_server=assigned_j,
        # (i) UE's footprint on the server
        cpu_footprint_pct=100 * cpu_dem / load["cpu_cap"],
        mem_footprint_pct=100 * mem_dem / load["mem_cap"],
        cpu_slack=cpu_slack,
        mem_slack=mem_slack,
        cpu_fragility=cpu_fragility,
        mem_fragility=mem_fragility,
        fragility_level=level,
        fragility_label=label,
    )

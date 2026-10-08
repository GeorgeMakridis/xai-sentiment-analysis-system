from __future__ import annotations

"""
Human-readable text for the UC3 results.

Each format_* function takes the dict returned by the matching function in
ue.py / instance.py and reproduces, character for character, what
uc3_telecom/explore_instance.py printed for it.
"""
from xai.uc3_telecom.instance import NEAREST_COLUMNS, GREEDY_COLUMNS, column_means
from xai.uc3_telecom.ue import FRAGILITY_LEVELS


class _Lines:
    """Collects lines the way print() would emit them."""

    def __init__(self):
        self._parts = []

    def __call__(self, line: str = ""):
        self._parts.append(line + "\n")

    def text(self) -> str:
        return "".join(self._parts)


# --- Per-UE ---

def format_ue_assignment(r: dict) -> str:
    p = _Lines()
    p(f"\n[UE {r['ue_id']}] Assignment explanation")
    p(f"  Demand              : CPU={r['cpu_demand']}, MEM={r['mem_demand']} MB")
    p(f"  Reachable servers   : {r['n_reachable']}  {r['reachable']}")
    p(f"  Nearest server      : S{r['nearest_server']}  (dist={r['nearest_dist']:.4f} km)")
    p(f"  Assigned to         : S{r['assigned_server']}  (dist={r['assigned_dist']:.4f} km)")

    if r["is_nearest"]:
        p(f"  Nearest assigned?   : YES — optimal proximity, no deviation.")
    else:
        dist_penalty = r["assigned_dist"] - r["nearest_dist"]
        if r["nearest_reason"] == "capacity_exhausted":
            p(f"  Nearest assigned?   : NO — nearest server S{r['nearest_server']} was at capacity.")
            p(f"  Deviation           : +{dist_penalty:.4f} km forced by capacity pressure.")
        else:
            p(f"  Nearest assigned?   : NO — nearest server S{r['nearest_server']} had residual capacity,")
            p(f"                        but the optimizer chose S{r['assigned_server']} (global optimum trade-off).")
            p(f"  Deviation           : +{dist_penalty:.4f} km (optimizer-driven).")

    p(f"  Server slack after  : CPU={r['cpu_slack']} ({r['cpu_slack_pct']:.1f}% of capacity),  "
      f"MEM={r['mem_slack']} ({r['mem_slack_pct']:.1f}% of capacity)")
    return p.text()


def format_ue_rejection(r: dict) -> str:
    p = _Lines()
    p(f"\n[UE {r['ue_id']}] Rejection explanation")
    p(f"  Demand            : CPU={r['cpu_demand']}, MEM={r['mem_demand']} MB")
    p(f"  Reachable servers : {r['n_reachable']}  {r['reachable']}")

    if r["reason"] == "coverage_gap":
        p(f"  Reason            : COVERAGE GAP — no server is within range of this UE.")
        p(f"  Fix               : Deploy a server closer to this UE's location.")
    elif r["reason"] == "capacity_exhausted":
        p(f"  Reason            : CAPACITY EXHAUSTED — all reachable servers are full.")
        for b in r["blocking_servers"]:
            p(f"    Server S{b['server']}: {b['blocker']}")
        p(f"  Fix               : Increase capacity on reachable servers, or reduce demand.")
    else:
        p(f"  Reason            : OPTIMIZER CHOICE — reachable servers had residual capacity,")
        p(f"                      but serving this UE would have worsened the global objective.")
    return p.text()


def format_ue_fragility(r: dict) -> str:
    p = _Lines()
    p(f"\n[UE {r['ue_id']}] Fragility analysis  (assigned to S{r['assigned_server']})")
    p(f"  Demand                  : CPU={r['cpu_demand']}, MEM={r['mem_demand']} MB")
    p(f"  (i)  UE footprint       : CPU={r['cpu_footprint_pct']:.1f}% of server capacity,  "
      f"MEM={r['mem_footprint_pct']:.1f}% of server capacity")
    p(f"  (ii) Server slack       : CPU={r['cpu_slack']} units  ({r['cpu_fragility']:.0f}% of this UE's CPU demand)")
    p(f"                            MEM={r['mem_slack']} MB     ({r['mem_fragility']:.0f}% of this UE's MEM demand)")
    p(f"  Fragility               : {r['fragility_label']}")
    return p.text()


# --- Instance summary ---

def format_summary(s: dict) -> str:
    n_served = s["n_served"]
    p = _Lines()
    p("\n" + "=" * 65)
    p(f"  INSTANCE SUMMARY — {s['dataset']} / {s['instance']}")
    p("=" * 65)

    p(f"\n  {n_served}/{s['n_ues']} UEs served   |   {s['n_unserved']} unserved")

    if n_served:
        p(f"\n--- Assignment proximity (idea 1) ---")
        p(f"  {s['n_nearest']}/{n_served} UEs ({100*s['n_nearest']/n_served:.1f}%) were assigned to their nearest reachable server.")
        if s["n_forced"]:
            p(f"  {s['n_forced']} UE(s) were pushed to a farther server because their nearest was at capacity.")
            for r in s["top_forced"]:
                p(f"    UE {r['ue_id']:>3}: nearest=S{r['nearest_server']}  assigned=S{r['assigned_server']}  "
                  f"deviation=+{r['deviation']:.4f} km")
        if s["n_optimizer_choice"]:
            p(f"  {s['n_optimizer_choice']} UE(s) were assigned to a non-nearest server by optimizer choice "
              f"(nearest had capacity).")

        p(f"\n--- Fragility (idea 3) ---")
        for lbl in FRAGILITY_LEVELS:
            count = s["fragility_counts"][lbl]
            if count:
                p(f"  {lbl:<10}: {count} UE(s)  ({100*count/n_served:.1f}%)")
        if s["critical_ues"]:
            p(f"  Critical UEs (server at full CPU capacity): {s['critical_ues']}")

    if s["n_unserved"]:
        p(f"\n--- Unserved UEs (idea 2) ---")
        if s["n_coverage_gap"]:
            p(f"  {s['n_coverage_gap']} UE(s) unserved due to COVERAGE GAP (no server in range).")
        if s["capacity_exhausted"]:
            p(f"  {len(s['capacity_exhausted'])} UE(s) unserved due to CAPACITY EXHAUSTION (all reachable servers full).")
            for r in s["capacity_exhausted"]:
                blockers = ", ".join(f"S{b['server']}({b['blocker']})" for b in r["blocking_servers"])
                p(f"    UE {r['ue_id']:>3}: reachable=[{', '.join(f'S{j}' for j in r['reachable'])}]  blockers: {blockers}")
        if s["optimizer_dropped"]:
            p(f"  {len(s['optimizer_dropped'])} UE(s) dropped by optimizer despite having reachable servers with capacity.")
            for r in s["optimizer_dropped"]:
                p(f"    UE {r['ue_id']:>3}: reachable=[{', '.join(f'S{j}' for j in r['reachable'])}]  "
                  f"(serving them would have worsened the global objective)")
    else:
        p(f"\n  All UEs are served — no rejections.")

    p()
    return p.text()


# --- Statistic 1: nearest-possible assignments ---

def format_nearest_stat(row: dict | None, dataset: str, instance: str) -> str:
    p = _Lines()
    if row is None:
        p("No served UEs — cannot compute statistic.")
        return p.text()

    p(f"\n{'='*72}")
    p(f"  STATISTIC 1 — Nearest-possible assignments  "
      f"[{dataset} / {instance}]")
    p(f"{'='*72}")
    p(f"\n  {'Served%':>8} {'Nearest%':>9} {'Forced%':>8} {'OptChoice%':>11} {'Critical%':>10}")
    p("  " + "-" * 55)
    p(f"  {row['pct_served']:>7.1f}% {row['pct_nearest']:>8.1f}% "
      f"{row['pct_forced']:>7.1f}% {row['pct_opt_choice']:>10.1f}% {row['pct_critical']:>9.1f}%")
    p(f"""
  Interpretation:
  - Nearest%   : % of served UEs on their nearest reachable server.
                 High → loose instance.  Low → capacity forcing global rearrangement.
  - Forced%    : nearest was at capacity — pushed to farther server.
  - OptChoice% : nearest had room — optimizer deviated for global reasons.
  - Critical%  : % of served UEs on a server with zero CPU slack.
""")
    return p.text()


def format_global_nearest_stat(rows: list[dict], dataset: str) -> str:
    p = _Lines()
    p(f"\n{'='*72}")
    p(f"  GLOBAL STATISTIC 1 — Nearest-possible assignments  [{dataset}]")
    p(f"{'='*72}")
    p(f"\n  {'Instance':<14} {'Served%':>8} {'Nearest%':>9} {'Forced%':>8} {'OptChoice%':>11} {'Critical%':>10}")
    p("  " + "-" * 65)
    for row in rows:
        p(f"  {row['instance']:<14} {row['pct_served']:>7.1f}% {row['pct_nearest']:>8.1f}% "
          f"{row['pct_forced']:>7.1f}% {row['pct_opt_choice']:>10.1f}% {row['pct_critical']:>9.1f}%")
    p("  " + "-" * 65)
    means = column_means(rows, NEAREST_COLUMNS)
    p(f"  {'AVERAGE':<14} {means['pct_served']:>7.1f}% {means['pct_nearest']:>8.1f}% "
      f"{means['pct_forced']:>7.1f}% {means['pct_opt_choice']:>10.1f}% {means['pct_critical']:>9.1f}%")

    p(f"""
  Interpretation:
  - Nearest%   : how often the optimizer simply assigned UEs to the closest server.
                 High → loose instance (capacity not a bottleneck).
                 Low  → tight instance (capacity forces global rearrangement).
  - Forced%    : subset of non-nearest where the nearest server was at capacity.
  - OptChoice% : subset of non-nearest where the nearest had room — optimizer
                 deviated for global reasons (e.g. to keep space for other UEs).
  - Critical%  : % of served UEs whose server has zero CPU slack — fragile assignments.
""")
    return p.text()


# --- Statistic 2: greedy baseline deviation ---

def format_greedy_stat(row: dict, dataset: str, instance: str) -> str:
    p = _Lines()
    p(f"\n{'='*72}")
    p(f"  STATISTIC 2 — Greedy baseline deviation  "
      f"[{dataset} / {instance}]")
    p(f"{'='*72}")
    p(f"""
  {'':30} {'Gurobi':>10}  {'Greedy':>10}
  {'-'*52}
  UEs served                     {row['n_gurobi_served']:>10}  {row['n_greedy_served']:>10}
  % of all UEs served            {row['pct_gurobi_served']:>9.1f}%  {row['pct_greedy_served']:>9.1f}%
  Active servers                 {row['n_gurobi_active']:>10}  {row['n_greedy_active']:>10}
  {'-'*52}
  Assignments in common          {row['n_matching_assignments']:>10}  ({row['pct_matching']:.1f}% of Gurobi's served UEs)
  Extra UEs served by Gurobi     {row['extra_served']:>10}
""")

    if row["pct_matching"] >= 80:
        p("  Greedy captures most of the solution — instance is not highly constrained.")
    elif row["pct_matching"] >= 50:
        p("  Greedy overlaps moderately — capacity pressure causes meaningful divergence.")
    else:
        p("  Low overlap — greedy misses a large fraction of Gurobi's assignments,")
        p("  indicating a tight instance where global optimisation matters significantly.")
    p()
    return p.text()


def format_global_greedy_stat(rows: list[dict], dataset: str) -> str:
    p = _Lines()
    p(f"\n{'='*80}")
    p(f"  GLOBAL STATISTIC 2 — Greedy baseline deviation  [{dataset}]")
    p(f"{'='*80}")
    p(f"\n  {'Instance':<14} {'Gurobi%':>8} {'Greedy%':>8} {'Extra':>6} "
      f"{'Match%':>8} {'GurobiSrv':>10} {'GreedySrv':>10}")
    p("  " + "-" * 70)
    for r in rows:
        p(f"  {r['instance']:<14} {r['pct_gurobi_served']:>7.1f}% {r['pct_greedy_served']:>7.1f}% "
          f"{r['extra_served']:>6} {r['pct_matching']:>7.1f}% "
          f"{r['n_gurobi_active']:>10} {r['n_greedy_active']:>10}")
    p("  " + "-" * 70)
    means = column_means(rows, GREEDY_COLUMNS)
    p(f"  {'AVERAGE':<14} {means['pct_gurobi_served']:>7.1f}% {means['pct_greedy_served']:>7.1f}% "
      f"{means['extra_served']:>6.1f} {means['pct_matching']:>7.1f}% "
      f"{means['n_gurobi_active']:>10.1f} {means['n_greedy_active']:>10.1f}")
    p(f"""
  Interpretation:
  - Gurobi% vs Greedy% : service rate gap — how many more UEs the optimizer serves.
  - Extra               : absolute UEs gained by Gurobi over greedy.
  - Match%              : % of Gurobi's served UEs that greedy also assigned to the
                          same server. High → greedy approximates the optimal well.
                          Low  → global optimisation is doing real work.
  - GurobiSrv/GreedySrv : number of active servers in each solution.
""")
    return p.text()

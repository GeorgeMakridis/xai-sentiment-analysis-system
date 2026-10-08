from __future__ import annotations

"""
Instance loader for UC3 telecom (Edge User Assignment).

Ported from uc3_telecom/explore_instance.py::load_instance().
Key adaptations:
  - Reads CSV bytes (fetched from MinIO by the caller) instead of local paths.
  - Plain Python structures instead of DataFrames, so results are JSON-ready
    and the per-UE lookups are dict accesses.
  - The solution is parsed from the stored gurobi_solution.csv. parse_solution()
    is the one piece to replace with a model API call once a solver exists.
"""
import ast
import csv
import io

# Object names inside an instance prefix (datasets/<dataset>/<instance>/...)
SERVER_FILE = "data/server_data.csv"
USER_FILE = "data/user_data.csv"
SOLUTION_FILE = "gurobi_solution.csv"
INSTANCE_FILES = (SERVER_FILE, USER_FILE, SOLUTION_FILE)


def _rows(csv_bytes: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))


def parse_servers(csv_bytes: bytes) -> list[dict]:
    """One dict per edge server, in file order."""
    servers = []
    for row in _rows(csv_bytes):
        cpu_cap, mem_cap = ast.literal_eval(row["Capacity"])
        servers.append(dict(
            id=int(row["Id"]),
            latitude=float(row["Latitude"]),
            longitude=float(row["Longitude"]),
            cpu_cap=cpu_cap,
            mem_cap=mem_cap,
            coverage=float(row["Coverage"]),
            possible_users=set(ast.literal_eval(row["Possible_users"])),
        ))
    return servers


def parse_users(csv_bytes: bytes) -> list[dict]:
    """One dict per UE, in file order. distances[j] is the distance to server j."""
    users = []
    for row in _rows(csv_bytes):
        cpu_demand, mem_demand = ast.literal_eval(row["Demand"])
        users.append(dict(
            id=int(row["Id"]),
            latitude=float(row["Latitude"]),
            longitude=float(row["Longitude"]),
            cpu_demand=cpu_demand,
            mem_demand=mem_demand,
            distances=ast.literal_eval(row["Distances"]),
        ))
    return users


def parse_solution(csv_bytes: bytes) -> dict:
    """
    Parse gurobi_solution.csv into assignments and active servers.

    Returns:
        {
            "assignments": {ue_id: server_id},   # insertion order = file order
            "active_servers": set of server ids,
            "elapsed_s": float,
            "objective": float,
        }
    """
    assignments = {}
    active_servers = set()
    elapsed = None
    objective = None

    for row in _rows(csv_bytes):
        if elapsed is None and row["Elapsed Time (s)"]:
            elapsed = float(row["Elapsed Time (s)"])
        if objective is None and row["Energy"]:
            objective = float(row["Energy"])

        var = row["Variable"]
        if not var or round(float(row["Value"])) != 1:
            continue
        if var.startswith("x["):
            i, j = map(int, var[2:-1].split(","))
            assignments[i] = j
        elif var.startswith("y["):
            active_servers.add(int(var[2:-1]))

    return dict(
        assignments=assignments,
        active_servers=active_servers,
        elapsed_s=elapsed,
        objective=objective,
    )


def build_instance(servers: list[dict], users: list[dict], solution: dict,
                   dataset: str, instance: str) -> dict:
    """Combine parsed inputs and a solution into the dict all UC3 methods take."""
    user_by_id = {u["id"]: u for u in users}
    assignments = solution["assignments"]

    # reachable servers per UE: those that list the UE in Possible_users
    reachable = {
        u["id"]: [s["id"] for s in servers if u["id"] in s["possible_users"]]
        for u in users
    }

    # per-server load
    server_load = {}
    for s in servers:
        j = s["id"]
        ues = [i for i, srv in assignments.items() if srv == j]
        server_load[j] = dict(
            ues=ues,
            cpu_used=sum(user_by_id[i]["cpu_demand"] for i in ues),
            mem_used=sum(user_by_id[i]["mem_demand"] for i in ues),
            cpu_cap=s["cpu_cap"],
            mem_cap=s["mem_cap"],
        )

    return dict(
        servers=servers, users=users,
        user_by_id=user_by_id,
        server_by_id={s["id"]: s for s in servers},
        reachable=reachable,
        assignments=assignments,
        active_servers=solution["active_servers"],
        elapsed_s=solution["elapsed_s"],
        objective=solution["objective"],
        server_load=server_load,
        dataset=dataset, instance=instance,
    )


def load_instance(server_csv: bytes, user_csv: bytes, solution_csv: bytes,
                  dataset: str, instance: str) -> dict:
    """Parse the three instance files and return the instance dict."""
    return build_instance(
        parse_servers(server_csv),
        parse_users(user_csv),
        parse_solution(solution_csv),
        dataset, instance,
    )

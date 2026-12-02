"""Lineup generation and portfolio selection as mixed-integer programs (PuLP + CBC).

Two stages, simplified from the private engine:

1. build_lineups: solve one MILP per lineup. Maximize (optionally perturbed)
   projected points under a salary cap and roster shape, with stacking rules,
   a minimum number of differing players between lineups, and a cap on how
   many lineups any one player may appear in.

2. select_portfolio: given many candidate lineups and their simulated
   outcomes, choose the best N as one MILP. The objective blends percentile
   ranks of simulated metrics; constraints limit player exposure, pairwise
   overlap between chosen lineups, and how often one team's stack repeats.
"""
import math
import random

import pulp

SALARY_CAP = 50000
SLOTS = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "DST"]
FLEX_OK = ("RB", "WR", "TE")


def _solver():
    return pulp.PULP_CBC_CMD(msg=False)


def assign_slots(players, idx):
    """Order a chosen set of 9 players into roster slots (extra RB/WR/TE -> FLEX)."""
    by_pos = {}
    for i in sorted(idx, key=lambda i: -players[i]["proj"]):
        by_pos.setdefault(players[i]["pos"], []).append(i)
    out = []
    for slot in SLOTS:
        if slot == "FLEX":
            continue
        out.append((slot, by_pos[slot].pop(0)))
    leftover = [i for pos in FLEX_OK for i in by_pos.get(pos, [])]
    out.insert(7, ("FLEX", leftover[0]))
    return out


def build_lineups(players, n=60, min_unique=2, max_exposure=0.5, randomness=0.12, seed=3):
    """Generate up to n distinct lineups.

    Rules encoded as linear constraints:
      * salary <= cap; exactly 9 players; 1 QB, 1 DST, 2-3 RB, 3-4 WR, 1-2 TE
      * QB stack: the QB must be paired with >= 1 receiver (WR/TE) from his team
      * no defense facing the lineup's own QB
      * every new lineup differs from each earlier one by >= min_unique players
      * a player stops being eligible once he is in ceil(max_exposure * n) lineups
    randomness adds Gaussian noise to the projections per lineup so the set
    explores near-optimal alternatives instead of 60 copies of one idea.
    """
    rng = random.Random(seed)
    P = range(len(players))
    pos = lambda p: [i for i in P if players[i]["pos"] == p]
    cap_count = math.ceil(max_exposure * n)
    used = [0] * len(players)
    lineups = []
    for k in range(n):
        m = pulp.LpProblem("lineup_%d" % k, pulp.LpMaximize)
        x = {i: pulp.LpVariable("x%d" % i, cat="Binary") for i in P}
        noisy = {i: players[i]["proj"] * (1 + rng.gauss(0, randomness)) for i in P}
        m += pulp.lpSum(noisy[i] * x[i] for i in P)
        m += pulp.lpSum(players[i]["salary"] * x[i] for i in P) <= SALARY_CAP
        m += pulp.lpSum(x.values()) == 9
        m += pulp.lpSum(x[i] for i in pos("QB")) == 1
        m += pulp.lpSum(x[i] for i in pos("DST")) == 1
        for p, lo, hi in (("RB", 2, 3), ("WR", 3, 4), ("TE", 1, 2)):
            m += pulp.lpSum(x[i] for i in pos(p)) >= lo
            m += pulp.lpSum(x[i] for i in pos(p)) <= hi
        for q in pos("QB"):
            team = players[q]["team"]
            receivers = [i for i in P if players[i]["team"] == team and players[i]["pos"] in ("WR", "TE")]
            m += x[q] <= pulp.lpSum(x[i] for i in receivers)
            for d in pos("DST"):
                if players[d]["opp"] == team:
                    m += x[q] + x[d] <= 1
        for prev in lineups:
            m += pulp.lpSum(x[i] for i in prev["players"]) <= 9 - min_unique
        for i in P:
            if used[i] >= cap_count:
                m += x[i] == 0
        if m.solve(_solver()) != pulp.LpStatusOptimal:
            break
        chosen = [i for i in P if x[i].value() > 0.5]
        for i in chosen:
            used[i] += 1
        qb = next(i for i in chosen if players[i]["pos"] == "QB")
        stack = [i for i in chosen if players[i]["team"] == players[qb]["team"] and i != qb]
        lineups.append({
            "players": chosen,
            "slots": assign_slots(players, chosen),
            "salary": sum(players[i]["salary"] for i in chosen),
            "proj": sum(players[i]["proj"] for i in chosen),
            "stack_team": players[qb]["team"],
            "stack_size": 1 + len(stack),
        })
    return lineups


def _percentiles(values):
    """Percentile rank (0-100) of each value within the list."""
    order = sorted(values)
    n = len(values)
    out = []
    for v in values:
        below = sum(1 for o in order if o < v)
        eq = sum(1 for o in order if o == v)
        out.append(100.0 * (below + 0.5 * (eq - 1)) / max(1, n - 1))
    return out


def blend_scores(sim, weights):
    """Average of per-metric percentile ranks, weighted. Ranking by percentiles
    keeps metrics on different scales (points vs %) from dominating each other."""
    ranks = {m: _percentiles([s[m] for s in sim]) for m in weights}
    total = float(sum(weights.values()))
    return [sum(w * ranks[m][i] for m, w in weights.items()) / total for i in range(len(sim))]


def select_portfolio(players, lineups, sim, n=12, max_exposure=0.5, max_shared=6,
                     max_team_stack=0.34, weights=None, min_exposure=None):
    """Pick n lineups from the candidates as one MILP.

      maximize   sum(blend_i * y_i)
      subject to sum(y_i) == n
                 per player: lineups containing him <= max_exposure * n
                 optional per-player minimums (min_exposure = {player index: share})
                 any two chosen lineups share <= max_shared players
                 any one team is the QB stack in <= max_team_stack * n lineups
    """
    weights = weights or {"mean": 1.0, "ceil_p90": 1.0, "floor_p10": 1.0}
    score = blend_scores(sim, weights)
    L = range(len(lineups))
    m = pulp.LpProblem("portfolio", pulp.LpMaximize)
    y = {i: pulp.LpVariable("y%d" % i, cat="Binary") for i in L}
    m += pulp.lpSum(score[i] * y[i] for i in L)
    m += pulp.lpSum(y.values()) == n

    containing = {}
    for i in L:
        for p in lineups[i]["players"]:
            containing.setdefault(p, []).append(i)
    cap = math.floor(max_exposure * n + 1e-9)
    for p, ls in containing.items():
        m += pulp.lpSum(y[i] for i in ls) <= cap
    for p, share in (min_exposure or {}).items():
        m += pulp.lpSum(y[i] for i in containing.get(p, [])) >= math.ceil(share * n - 1e-9)

    sets = [set(lu["players"]) for lu in lineups]
    for a in L:
        for b in range(a + 1, len(lineups)):
            if len(sets[a] & sets[b]) > max_shared:
                m += y[a] + y[b] <= 1

    stack_cap = math.floor(max_team_stack * n + 1e-9)
    for team in {lu["stack_team"] for lu in lineups}:
        m += pulp.lpSum(y[i] for i in L if lineups[i]["stack_team"] == team) <= stack_cap

    status = m.solve(_solver())
    if status != pulp.LpStatusOptimal:
        raise RuntimeError("No portfolio satisfies the constraints (%s). Loosen a limit."
                           % pulp.LpStatus[status])
    chosen = [i for i in L if y[i].value() > 0.5]
    return sorted(chosen, key=lambda i: -score[i]), score

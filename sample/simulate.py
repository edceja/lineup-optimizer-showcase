"""Correlated Monte Carlo simulation of player and lineup outcomes (stdlib only).

Simplified from the private engine. The ideas it keeps:

* Players in the same game are correlated. A quarterback and his receivers rise
  and fall together; a defense moves against the opposing offense. Each game
  gets a correlation matrix built from role pairs, factored once with Cholesky,
  then used to turn independent normal draws into correlated ones.
* Fantasy scores are right-skewed (a few huge games, many average ones). A
  Cornish-Fisher adjustment bends each correlated normal draw into a skewed one
  while keeping mean 0 and variance 1.
* Each player's spread comes from his own ceiling/floor, so volatile players
  get wider distributions than steady ones.
* One draw per player per simulation is shared by every lineup, so lineups are
  compared on the same simulated slate.

The correlation and skew values below are illustrative round numbers, chosen
for the demo rather than fitted to real data.
"""
import random
from collections import defaultdict

Z85 = 1.036  # ceiling ~ 85th percentile, floor ~ 15th -> (ceil - floor) spans ~2.07 sd

ROLE_SKEW = {"QB1": 0.4, "QB2": 0.6, "RB1": 0.6, "RB2": 0.8, "RB3": 0.9, "WR1": 0.8, "WR2": 0.9,
             "WR3": 1.0, "WR4": 1.0, "TE1": 0.9, "TE2": 1.0, "DST": 0.7}

# (role_a, role_b, relation) -> correlation; relation "same" = same team, "opp" = opponents.
_PAIRS = {
    ("QB1", "WR1", "same"): 0.45, ("QB1", "WR2", "same"): 0.35, ("QB1", "WR3", "same"): 0.25,
    ("QB1", "TE1", "same"): 0.30, ("QB1", "RB1", "same"): 0.10, ("QB1", "RB2", "same"): 0.05,
    ("RB1", "RB2", "same"): -0.20, ("WR1", "WR2", "same"): -0.05, ("WR1", "TE1", "same"): -0.05,
    ("DST", "QB1", "same"): -0.05, ("DST", "RB1", "same"): 0.15,
    ("QB1", "QB1", "opp"): 0.20, ("QB1", "WR1", "opp"): 0.15, ("QB1", "WR2", "opp"): 0.10,
    ("DST", "QB1", "opp"): -0.35, ("DST", "WR1", "opp"): -0.20, ("DST", "RB1", "opp"): -0.15,
    ("DST", "TE1", "opp"): -0.15, ("DST", "DST", "opp"): -0.10,
}
CORR = {}
for (a, b, rel), r in _PAIRS.items():
    CORR[(a, b, rel)] = CORR[(b, a, rel)] = r
DEFAULT_R = {"same": 0.05, "opp": 0.03}


def player_cv(p):
    """Coefficient of variation implied by the player's ceiling/floor spread."""
    mean = p["proj"]
    if mean <= 0 or p["ceiling"] <= p["floor"]:
        return 0.6
    return min(1.5, max(0.05, (p["ceiling"] - p["floor"]) / (2 * Z85) / mean))


def cholesky_psd(R):
    """Cholesky factor of R; if R isn't positive-definite, shrink the
    off-diagonals toward zero until it factors."""
    n = len(R)
    for lam in (0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0):
        M = [[R[i][j] if i == j else R[i][j] * (1 - lam) for j in range(n)] for i in range(n)]
        L = [[0.0] * n for _ in range(n)]
        ok = True
        for i in range(n):
            for j in range(i + 1):
                s = M[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
                if i == j:
                    if s <= 1e-12:
                        ok = False
                        break
                    L[i][j] = s ** 0.5
                else:
                    L[i][j] = s / L[j][j]
            if not ok:
                break
        if ok:
            return L
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


class SimEngine:
    """Built once per player pool; draw(rng) returns one simulated score per player."""

    def __init__(self, players):
        by_game = defaultdict(list)
        for i, p in enumerate(players):
            by_game[p["game"]].append(i)
        self.blocks = []
        for idx in by_game.values():
            k = len(idx)
            R = [[1.0] * k for _ in range(k)]
            for a in range(k):
                for b in range(a + 1, k):
                    pa, pb = players[idx[a]], players[idx[b]]
                    rel = "same" if pa["team"] == pb["team"] else "opp"
                    R[a][b] = R[b][a] = CORR.get((pa["role"], pb["role"], rel), DEFAULT_R[rel])
            means = [players[i]["proj"] for i in idx]
            cvs = [player_cv(players[i]) for i in idx]
            skews = [ROLE_SKEW.get(players[i]["role"], 0.5) for i in idx]
            self.blocks.append((idx, means, cvs, skews, cholesky_psd(R)))
        self.n = len(players)

    def draw(self, rng):
        out = [0.0] * self.n
        for idx, means, cvs, skews, L in self.blocks:
            u = [rng.gauss(0.0, 1.0) for _ in idx]
            for a in range(len(idx)):
                z = sum(L[a][j] * u[j] for j in range(a + 1))
                g = skews[a]
                if g:  # Cornish-Fisher skew, renormalized to keep unit variance
                    c = g / 6.0
                    z = (z + c * (z * z - 1.0)) / (1.0 + 2.0 * c * c) ** 0.5
                v = means[a] * (1.0 + cvs[a] * z)
                out[idx[a]] = v if v > 0 else 0.0
        return out


def _pct(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def simulate_lineups(players, lineups, n_sims=4000, seed=11, top_share=0.05):
    """Score every lineup in every simulation and summarize each one.

    Returns one dict per lineup:
      mean       average simulated score
      floor_p10  10th percentile (bad-day outcome)
      ceil_p90   90th percentile (good-day outcome)
      top_rate   % of sims where the lineup finishes in the top `top_share`
                 of all lineups in the pool (how often it is a "winning" build)
    """
    rng = random.Random(seed)
    engine = SimEngine(players)
    n = len(lineups)
    scores = [[0.0] * n_sims for _ in range(n)]
    top_hits = [0] * n
    cut_rank = max(1, int(round(top_share * n)))
    for s in range(n_sims):
        pts = engine.draw(rng)
        sim_scores = []
        for li, lu in enumerate(lineups):
            v = sum(pts[i] for i in lu["players"])
            scores[li][s] = v
            sim_scores.append(v)
        cutoff = sorted(sim_scores, reverse=True)[cut_rank - 1]
        for li, v in enumerate(sim_scores):
            if v >= cutoff:
                top_hits[li] += 1
    results = []
    for li in range(n):
        vals = sorted(scores[li])
        results.append({
            "mean": sum(vals) / n_sims,
            "floor_p10": _pct(vals, 0.10),
            "ceil_p90": _pct(vals, 0.90),
            "top_rate": 100.0 * top_hits[li] / n_sims,
        })
    return results

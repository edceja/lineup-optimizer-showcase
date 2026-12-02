"""End-to-end demo on SYNTHETIC data:

    load pool -> blend two projection sources -> build candidate lineups (MILP)
    -> Monte Carlo simulate them -> select a constrained portfolio (MILP) -> CSV

Run from the repo root:  python sample/run_demo.py
"""
import csv
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from optimize import build_lineups, select_portfolio  # noqa: E402
from simulate import simulate_lineups  # noqa: E402

DATA = os.path.join(HERE, "data", "players.csv")
OUT_DIR = os.path.join(HERE, "output")

MODEL_WEIGHT = 0.6        # projection blend: 60% model source, 40% market-implied source
N_CANDIDATES = 60
N_SIMS = 4000
N_PICK = 12


def load_players(path):
    players = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in ("salary",):
                r[k] = int(r[k])
            for k in ("team_total", "proj_model", "proj_market", "ceiling", "floor"):
                r[k] = float(r[k])
            players.append(r)
    return players


def blend_projections(players, w):
    """Weighted blend of two sources. Ceiling/floor (published with the model
    source) are rescaled so the spread moves with the blended mean."""
    for p in players:
        p["proj"] = w * p["proj_model"] + (1 - w) * p["proj_market"]
        ratio = p["proj"] / p["proj_model"] if p["proj_model"] > 0 else 1.0
        p["ceiling"] *= ratio
        p["floor"] *= ratio
    return players


def main():
    t0 = time.time()
    if not os.path.exists(DATA):
        sys.exit("Missing %s. Run: python sample/generate_data.py" % DATA)
    players = blend_projections(load_players(DATA), MODEL_WEIGHT)
    games = sorted({p["game"] for p in players})
    print("Synthetic pool: %d players, %d teams, %d games" % (
        len(players), len({p["team"] for p in players}), len(games)))
    print("Projection blend: %.0f%% model / %.0f%% market\n" % (100 * MODEL_WEIGHT, 100 * (1 - MODEL_WEIGHT)))

    t = time.time()
    lineups = build_lineups(players, n=N_CANDIDATES, min_unique=2, max_exposure=0.5, randomness=0.12)
    print("[1] Built %d candidate lineups in %.1fs (salary cap, roster shape, QB stack, "
          "uniqueness, 50%% exposure cap)" % (len(lineups), time.time() - t))

    t = time.time()
    sim = simulate_lineups(players, lineups, n_sims=N_SIMS)
    print("[2] Simulated %s correlated outcomes in %.1fs" % (format(N_SIMS, ","), time.time() - t))

    t = time.time()
    chosen, score = select_portfolio(players, lineups, sim, n=N_PICK, max_exposure=0.5,
                                     max_shared=6, max_team_stack=0.34)
    print("[3] Selected %d lineups in %.1fs (blend objective; 50%% max exposure, <=6 shared "
          "players per pair, <=34%% per team stack)\n" % (len(chosen), time.time() - t))

    hdr = "%-4s %-5s %7s %6s %6s %6s %6s %6s  %s"
    print(hdr % ("#", "stack", "salary", "proj", "mean", "p10", "p90", "top5%", "blend"))
    for i in chosen:
        lu, s = lineups[i], sim[i]
        print("%-4d %-5s %7d %6.1f %6.1f %6.1f %6.1f %5.1f%%  %5.1f" % (
            i + 1, "%s-%d" % (lu["stack_team"], lu["stack_size"]), lu["salary"], lu["proj"],
            s["mean"], s["floor_p10"], s["ceil_p90"], s["top_rate"], score[i]))

    exp = Counter(p for i in chosen for p in lineups[i]["players"])
    print("\nMost-used players in the portfolio:")
    for p, c in exp.most_common(6):
        pl = players[p]
        print("  %-28s %-3s %-3s %3.0f%%" % (pl["name"], pl["pos"], pl["team"], 100.0 * c / len(chosen)))

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "portfolio.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lineup"] + [s for s in ("QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST")]
                   + ["salary", "proj", "sim_mean", "sim_p10", "sim_p90", "top5_pct", "blend"])
        for i in chosen:
            lu, s = lineups[i], sim[i]
            w.writerow([i + 1] + [players[p]["name"] for _slot, p in lu["slots"]]
                       + [lu["salary"], round(lu["proj"], 2), round(s["mean"], 2), round(s["floor_p10"], 2),
                          round(s["ceil_p90"], 2), round(s["top_rate"], 2), round(score[i], 1)])
    print("\nWrote %s  (total %.1fs)" % (os.path.relpath(out), time.time() - t0))


if __name__ == "__main__":
    main()

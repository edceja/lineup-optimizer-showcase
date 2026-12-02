"""Generate a SYNTHETIC player pool for the demo.

Every team, player, salary and projection here is invented. The generator is
seeded, so re-running it reproduces sample/data/players.csv exactly.

Two independent "projection sources" are produced per player (a model-based
number and a market-implied number) so the demo can show projection blending.
"""
import csv
import os
import random

SEED = 7
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "players.csv")

# Invented teams (abbreviation, name). Four games: 0v1, 2v3, 4v5, 6v7.
TEAMS = [
    ("HGL", "Harbor City Gulls"), ("RVR", "Riverton Herons"),
    ("MSA", "Mesa Vista Sidewinders"), ("IRN", "Ironvale Forgers"),
    ("CPR", "Copper Ridge Prospectors"), ("GLD", "Glendower Owls"),
    ("NVA", "Nova Bay Comets"), ("SUM", "Summit Falls Lynx"),
]

FIRST = ["Arlo", "Bram", "Cael", "Dorian", "Ezra", "Fenn", "Garrick", "Hollis", "Ivo", "Jory",
         "Kestrel", "Lisandro", "Merrit", "Nolan", "Orrin", "Pax", "Quill", "Rennick", "Soren",
         "Tobiah", "Ulric", "Vance", "Wilder", "Xavi", "Yancy", "Zeke", "Ansel", "Briar", "Cyprian",
         "Dashiell", "Emrys", "Fallon", "Gideon", "Harlan", "Ignatius", "Jubal", "Keaton", "Lowell"]
LAST = ["Ashcombe", "Bellwether", "Calloway-Finch", "Draycott", "Elderidge", "Fairbourne",
        "Grimsditch", "Hawtrey", "Ingleby", "Jessup-Vane", "Kettering", "Larkspur", "Marchbanks",
        "Nettleford", "Oakhurst", "Pellworth", "Quarrington", "Rookwood", "Saltonstall",
        "Thistlewood", "Underhay", "Varnum", "Wexcombe", "Yardley-Stroud", "Zeller-Moss",
        "Applegarth", "Brightwater", "Coldharbour", "Dunsmore", "Everleigh", "Foxworth-Pell",
        "Gallowglass", "Halloran-Twigg", "Ironmonger", "Juniperbrook", "Kingsmere", "Lockridge",
        "Mistlethwaite", "Northcote-Ames", "Oxenbridge"]

# role -> (position, share of implied team total that becomes projected points)
ROLES = [
    ("QB1", "QB", 0.78), ("QB2", "QB", 0.18),
    ("RB1", "RB", 0.60), ("RB2", "RB", 0.30), ("RB3", "RB", 0.12),
    ("WR1", "WR", 0.70), ("WR2", "WR", 0.50), ("WR3", "WR", 0.32), ("WR4", "WR", 0.14),
    ("TE1", "TE", 0.40), ("TE2", "TE", 0.14),
]
# salary = base + slope * projection (+ noise): deliberate mispricing gives the optimizer edges
PRICE = {"QB": (3800, 190), "RB": (3000, 330), "WR": (3000, 330), "TE": (2500, 330), "DST": (2000, 250)}
# rough coefficient of variation by role, used to set ceiling/floor
CV = {"QB1": 0.40, "QB2": 0.70, "RB1": 0.50, "RB2": 0.65, "RB3": 0.80, "WR1": 0.55, "WR2": 0.65,
      "WR3": 0.75, "WR4": 0.90, "TE1": 0.65, "TE2": 0.90, "DST": 0.85}
Z85 = 1.036  # ceiling ~ 85th percentile, floor ~ 15th


def main():
    rng = random.Random(SEED)
    names = set()

    def new_name():
        while True:
            n = "%s %s" % (rng.choice(FIRST), rng.choice(LAST))
            if n not in names:
                names.add(n)
                return n

    totals = {abbr: round(rng.uniform(17.0, 29.0), 1) for abbr, _ in TEAMS}
    rows, pid = [], 0
    for t in range(len(TEAMS)):
        abbr, team_name = TEAMS[t]
        opp = TEAMS[t + 1 if t % 2 == 0 else t - 1][0]
        game = "G%d" % (t // 2 + 1)
        players = [(new_name(), role, pos, share * totals[abbr]) for role, pos, share in ROLES]
        players.append((team_name.split()[-1] + " Defense", "DST", "DST",
                        max(2.0, 7.0 + 0.3 * (24.0 - totals[opp]))))
        for name, role, pos, base in players:
            pid += 1
            model = base * (1 + rng.gauss(0, 0.08))
            market = base * (1 + rng.gauss(0, 0.10))
            b, s = PRICE[pos]
            salary = int(round((b + s * base + rng.gauss(0, 550)) / 100.0)) * 100
            salary = max(2000 if pos != "QB" else 4000, min(9500, salary))
            spread = CV[role] * Z85 * model
            rows.append({
                "id": "P%03d" % pid, "name": name, "team": abbr, "opp": opp, "game": game,
                "pos": pos, "role": role, "salary": salary, "team_total": totals[abbr],
                "proj_model": round(model, 2), "proj_market": round(market, 2),
                "ceiling": round(model + spread * 1.15, 2),   # right-skewed: more room up than down
                "floor": round(max(0.0, model - spread * 0.85), 2),
            })

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote %d synthetic players -> %s" % (len(rows), os.path.relpath(OUT)))


if __name__ == "__main__":
    main()

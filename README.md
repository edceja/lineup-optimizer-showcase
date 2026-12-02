# Lineup Optimization & Simulation Engine (NFL)

A sports analytics engine that builds many correlated NFL lineups under salary and exposure constraints, simulates them against thousands of possible game outcomes, and selects the strongest portfolio.

> Full source is private; available on request. This repo has the write-up, screenshots, and a small runnable sample on synthetic data.
> Contact: **https://ecejaresume.com/**

---

## The problem

Each week a slate of games produces a player pool with salaries and projections. The task is to submit a **set** of lineups, not one:

- Each lineup must fit a **salary cap** and a fixed **roster shape** (QB, 2 RB, 3 WR, TE, FLEX, DST, or a single-game format with a 1.5x multiplier slot).
- Lineups are **correlated**: a quarterback and his receivers succeed together, and a defense moves against the opposing offense. Good lineups need correct stacks, not just high projections.
- The set needs **exposure control**. Putting one player in every lineup concentrates risk, and spreading too thin dilutes the edge.
- Outcomes are **uncertain and skewed**. A lineup's average projection says little about how often it produces a top score, so each candidate has to be evaluated across a distribution of outcomes.

The result is a constrained optimization problem with stochastic evaluation. I solve it with mixed-integer programming plus Monte Carlo simulation.

## Features

- **Projection blending from multiple sources.** Model projections, market-implied player stat expectations (converted to expected fantasy points), and recent-form game logs are blended with per-source weights. Ceilings and floors rescale with the blended mean.
- **Monte Carlo outcome simulation.** Up to 10,000 correlated simulations per slate:
  - per-game correlation matrices by player role (QB1, WR1, RB2, …), fit to public play-by-play data and bucketed by game total
  - a Cholesky factorization with a positive-semidefinite repair step
  - a Cornish-Fisher skew so big games happen at realistic rates
  - each player's own volatility taken from his ceiling and floor
  - an optional "bust" tail for fragile quarterbacks
- **Lineup generation (MILP).** PuLP with the CBC solver. Supports salary and roster constraints, locks and excludes, per-player and global exposure limits, uniqueness between lineups, team limits, stacking and bring-back rules, conditional "if X then Y" player rules, and controlled randomness.
- **Constraint-based portfolio selection.** A second MILP picks the final N lineups from hundreds of candidates:
  - objective: a percentile blend of simulated metrics
  - limits: exposure ranges, captain counts, maximum players shared between any two lineups, and per-team stack caps
  - a required "core shape" share and soft constraints with penalties instead of hard limits
- **Reusable templates.** Saved rule sets for different build styles, scoped to the right format so they can't be loaded on the wrong slate type.
- **CSV import/export.** Player pools, projection files, and lineups go in and out as CSV, including re-importing lineups to re-simulate them.
- **Results review loop.** After a slate I import the final standings. The app then:
  - compares projections to actual results
  - measures how well each simulated metric ranked the real finishes (Spearman rank correlation, kept as a running scoreboard)
  - refits a duplication model

  Those numbers decide which objective the portfolio picker uses next week.

## Architecture

```mermaid
flowchart LR
    A[Data import<br/>player pool CSV/JSON<br/>projection files<br/>market expectations<br/>game logs] --> B[Projection blending<br/>weighted sources<br/>ceiling/floor rescale<br/>overrides]
    B --> C[Lineup generation<br/>MILP: PuLP + CBC<br/>cap, roster, stacks,<br/>exposure, uniqueness]
    C --> D[Monte Carlo simulation<br/>per-game Cholesky<br/>skewed draws<br/>shared outcomes]
    D --> E[Portfolio selection<br/>MILP over candidates<br/>exposure, overlap,<br/>stack and core rules]
    E --> F[Portfolio export<br/>CSV]
    F --> G[Post-results review<br/>actual vs projected<br/>metric calibration<br/>model refit]
    G -. updates weights and rules .-> B
    G -. picks next objective .-> E
```

## Tech stack

| Layer | What I used |
|---|---|
| Language | Python 3.9 |
| Web app | Flask (local single-user app), Jinja templates, vanilla JavaScript, inline SVG charts |
| Optimization | PuLP with the CBC mixed-integer solver |
| Simulation | Pure-Python Monte Carlo (stdlib `random`, Cholesky, Cornish-Fisher) |
| Data builders | pandas, used only by offline scripts that fit correlations and game logs from public nflverse data |
| Files | openpyxl, CSV, JSON-file persistence |
| Desktop | macOS app bundle and launch scripts |
| Size | ~15K lines across the server, optimizer, and UI |

## How I built it

- **Iterative development with Claude Code.** I built the app feature by feature in conversation with Claude Code: I described each workflow problem, reviewed the change, and tested it against real weekly use before keeping it.
- **Versioned releases.** It's currently at **v2.7.5**. Every user-facing change is a version bump with a changelog entry, shown on an in-app version-notes page.
- **Git** for history and rollback, with dated backups before larger changes.
- **Separate dev and live instances.** New features are tested on a copy of the data, on a separate port or machine, before they touch the live instance I use each week.
- **A rule ledger.** Strategy decisions are written down with where they came from and a record per slate. A rule becomes "core" only after it holds on three slates, and rules that fail are dropped or put on probation. This keeps the model from chasing one week's noise.

## Screenshots

| | |
|---|---|
| ![Player pool](docs/screenshots/player-pool.png) | ![Optimizer settings and rules](docs/screenshots/settings-rules.png) |
| Player pool: projections, ceilings, matchups, exposure | Settings: stacking, correlation and group rules |
| ![Lineups with simulation results](docs/screenshots/lineups-sim.png) | ![Exposure heatmap](docs/screenshots/exposure-heatmap.png) |
| Generated lineups with simulated metrics | Player × lineup exposure heatmap |
| ![Portfolio picker](docs/screenshots/portfolio-picker.png) | ![Results review](docs/screenshots/results-review.png) |
| Portfolio selection constraints and result | Post-results review and metric calibration |

## Runnable sample

[`sample/`](sample/) is a simplified, self-contained version of the core pipeline running on **synthetic data only**. Every team, player, salary, and projection in it is invented.

| File | What it does |
|---|---|
| `sample/generate_data.py` | Seeded generator for a fake 8-team, 4-game pool with two projection sources |
| `sample/simulate.py` | Correlated Monte Carlo: per-game Cholesky, Cornish-Fisher skew, ceiling/floor-based spread |
| `sample/optimize.py` | Lineup MILP (cap, roster, QB stack, uniqueness, exposure) and portfolio MILP (blend objective, exposure, overlap, stack caps) |
| `sample/run_demo.py` | Runs it end to end and writes `sample/output/portfolio.csv` |

### How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python sample/run_demo.py
# optional: regenerate the synthetic pool
python sample/generate_data.py
```

It takes about 5 seconds and prints the candidate build, the simulation, the selected portfolio (salary, projection, simulated mean/p10/p90, top-5% rate, blend score), and the most-used players.

## License

The sample code is released under the [MIT License](LICENSE). The full application is not included in this repository.

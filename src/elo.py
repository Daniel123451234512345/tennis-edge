"""Phase 3: Elo ratings (overall + per surface), updated after every match.

How Elo works (plain version)
-----------------------------
Every player has a rating, starting at 1500. Before a match, the rating gap
gives a win probability:

    P(A beats B) = 1 / (1 + 10 ** ((R_B - R_A) / 400))

so +100 points means about 64%, and +200 about 76%. After the match, each
player's rating moves by K * (result - expected), where result is 1 for a win
and 0 for a loss. Beating someone you were expected to beat moves you a little;
an upset moves you a lot.

K-factor (FiveThirtyEight style): K = 250 / (matches_played + 5) ** 0.4
  0 matches -> K about 132 (we know nothing; let the rating move fast)
  100 matches -> K about 40, and 500 matches -> K about 21 (settled; small moves)

Surface Elo: the same idea run separately on Hard, Clay and Grass. Its K uses the
player's match count ON THAT SURFACE. Carpet (gone since 2009) counts as Hard.

Leakage rule: for each match we SAVE the ratings first, THEN update. Matches are
processed in `seq` order (date, then round within each tournament). So a match's
ratings only reflect matches that finished before it.

Walkovers are skipped (no tennis was played). Retirements count as normal results.

Extra input: Challenger + tour-qualifying matches (Sackmann, through Apr 2026) also
update ratings. Many players spend months below tour level, and without these
matches their ratings go stale. We never PREDICT these matches; they only feed Elo.

Usage:  python -m src.elo
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import glob

import numpy as np
import pandas as pd

from src.matching import CUTOFF, ROUND_RANK, est_match_date

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

START = 1500.0
SURF = {"Hard": "Hard", "Clay": "Clay", "Grass": "Grass", "Carpet": "Hard"}


def k_factor(n: int) -> float:
    return 250.0 / (n + 5) ** 0.4


def win_prob(ra, rb):
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


class Elo:
    def __init__(self):
        self.r = defaultdict(lambda: START)                       # overall
        self.n = defaultdict(int)
        self.rs = {s: defaultdict(lambda: START) for s in ("Hard", "Clay", "Grass")}
        self.ns = {s: defaultdict(int) for s in ("Hard", "Clay", "Grass")}
        self.last = {}

    def update(self, w, l, surface, date):
        e = win_prob(self.r[w], self.r[l])
        kw, kl = k_factor(self.n[w]), k_factor(self.n[l])
        self.r[w] += kw * (1 - e)
        self.r[l] -= kl * (1 - e)
        self.n[w] += 1; self.n[l] += 1
        if surface:
            R, N = self.rs[surface], self.ns[surface]
            e = win_prob(R[w], R[l])
            kw, kl = k_factor(N[w]), k_factor(N[l])
            R[w] += kw * (1 - e)
            R[l] -= kl * (1 - e)
            N[w] += 1; N[l] += 1
        self.last[w] = self.last[l] = date

    def table(self, names: dict) -> pd.DataFrame:
        pids = list(self.r)
        d = pd.DataFrame({"pid": pids, "name": [names.get(p, p) for p in pids],
                          "elo": [self.r[p] for p in pids], "n": [self.n[p] for p in pids],
                          "last_match": [self.last.get(p) for p in pids]})
        for s in ("Hard", "Clay", "Grass"):
            d[f"elo_{s.lower()}"] = [self.rs[s][p] for p in pids]
            d[f"n_{s.lower()}"] = [self.ns[s][p] for p in pids]
        return d


QUAL_RANK = {"Q1": 0.1, "Q2": 0.2, "Q3": 0.3, "Q4": 0.4}


def load_extra() -> pd.DataFrame:
    """Challenger + tour-qualifying matches, in the same shape as the main table."""
    files = sorted(glob.glob(str(RAW / "sackmann_chall" / "atp_matches_qual_chall_*.csv")))
    d = pd.concat([pd.read_csv(f, low_memory=False, usecols=[
        "tourney_id", "surface", "tourney_date", "match_num", "winner_id", "loser_id",
        "winner_name", "loser_name", "score", "round", "tourney_level",
        "w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon"]) for f in files],
        ignore_index=True)
    d["tourney_dt"] = pd.to_datetime(d.tourney_date.astype(str))
    d = d[d.tourney_dt <= CUTOFF]
    d["winner_pid"] = "S" + d.winner_id.astype(str)
    d["loser_pid"] = "S" + d.loser_id.astype(str)
    d["round_rank"] = d["round"].map(QUAL_RANK | ROUND_RANK).fillna(3)
    d["is_walkover"] = d.score.fillna("").str.contains("W/O")
    d["seq"] = -1
    # No exact match dates here, so estimate them the same way as the main table
    d["match_date"] = est_match_date(d.tourney_dt, d.round_rank, d.tourney_level)
    return d


EVENT_COLS = ["seq", "winner_pid", "loser_pid", "winner_name", "loser_name", "surface",
              "tourney_dt", "match_date", "is_walkover", "round_rank", "match_num", "tourney_id", "score",
              "w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon"]


def event_stream(m: pd.DataFrame, extra: pd.DataFrame | None) -> pd.DataFrame:
    """All matches in processing order. Main-table matches (seq >= 0) keep their own
    order; extra matches (seq == -1) slot in by date, then round. Elo and the features
    both use this, so they always see history in exactly the same order."""
    ev = m[EVENT_COLS].copy()
    if extra is not None:
        ev = pd.concat([ev, extra[EVENT_COLS]], ignore_index=True)
        ev["_k"] = np.where(ev.seq >= 0, ev.seq, -1)
        ev = ev.sort_values(["tourney_dt", "round_rank", "_k", "match_num"], kind="stable")
    return ev.reset_index(drop=True)


def run(m: pd.DataFrame, snapshot_before: str | None = None, extra: pd.DataFrame | None = None):
    """Return (pre-match ratings per main-table match, final Elo object, snapshot table, names).

    `extra` rows (seq == -1) update ratings but get no output row.
    """
    ev = event_stream(m, extra)
    elo = Elo()
    names = dict(zip(ev.winner_pid, ev.winner_name)) | dict(zip(ev.loser_pid, ev.loser_name))
    names |= dict(zip(m.winner_pid, m.winner_name)) | dict(zip(m.loser_pid, m.loser_name))
    pos = {s: i for i, s in enumerate(m.seq.values)}
    out = np.full((len(m), 8), np.nan)
    snap = None
    snap_t = np.datetime64(pd.Timestamp(snapshot_before)) if snapshot_before else None
    surf = ev.surface.map(SURF).values
    for sq, w, l, s, d, wo in zip(ev.seq.values, ev.winner_pid.values, ev.loser_pid.values, surf,
                                  ev.tourney_dt.values, ev.is_walkover.values):
        if snap_t is not None and snap is None and d >= snap_t:
            snap = elo.table(names)
        ss = s if isinstance(s, str) else None
        if sq >= 0:
            # 1) record PRE-match state (this is all a feature may use)
            i = pos[sq]
            out[i, 0], out[i, 1] = elo.r[w], elo.r[l]
            out[i, 2], out[i, 3] = elo.n[w], elo.n[l]
            if ss:
                out[i, 4], out[i, 5] = elo.rs[ss][w], elo.rs[ss][l]
                out[i, 6], out[i, 7] = elo.ns[ss][w], elo.ns[ss][l]
        # 2) then update with the result
        if not wo:
            elo.update(w, l, ss, d)
    cols = ["w_elo", "l_elo", "w_n", "l_n", "w_selo", "l_selo", "w_sn", "l_sn"]
    pre = pd.DataFrame(out, columns=cols)
    pre.insert(0, "seq", m.seq.values)
    return pre, elo, snap, names


def metrics(p, y=None):
    """Probabilities are for the listed winner, so the true outcome is always 1."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.ones_like(p) if y is None else y
    return {"n": len(p), "accuracy": float(np.mean((p > 0.5) == (y == 1))),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "brier": float(np.mean((p - y) ** 2))}


def main() -> None:
    m = pd.read_parquet(PROC / "matches.parquet")
    assert m.seq.is_monotonic_increasing
    extra = load_extra()
    print(f"main-table matches {len(m):,} + Challenger/qualifying matches {len(extra):,} (ratings only)")
    pre, elo, snap, names = run(m, snapshot_before="2024-01-01", extra=extra)
    pre.to_parquet(PROC / "elo.parquet", index=False)
    cur = elo.table(names)
    cur.to_parquet(PROC / "elo_current.parquet", index=False)

    # ---- choose the surface/overall blend weight on 2022-23 ONLY (validation)
    d = m.merge(pre, on="seq")
    d = d[~d.is_walkover & d.w_selo.notna()]
    val = d[d.year.between(2022, 2023)]
    grid = np.round(np.arange(0, 1.01, 0.1), 1)
    ll = {w: metrics(win_prob(w * val.w_selo + (1 - w) * val.w_elo, w * val.l_selo + (1 - w) * val.l_elo))["log_loss"]
          for w in grid}
    best_w = min(ll, key=ll.get)

    # ---- report
    L = ["# Phase 3 — Elo", ""]
    act = snap[(snap.last_match >= np.datetime64("2023-01-01"))]
    L += ["## Top 10 at the end of 2023", "",
          "Players with at least one match in 2023. Ratings frozen on 31 Dec 2023, using only matches before that date.",
          "Elo is fed tour-level, Challenger and tour-qualifying matches.", ""]
    for col, nc, title in [("elo", "n", "Overall"), ("elo_hard", "n_hard", "Hard"),
                           ("elo_clay", "n_clay", "Clay"), ("elo_grass", "n_grass", "Grass")]:
        t = act.sort_values(col, ascending=False).head(10)[["name", col, nc]].copy()
        t[col] = t[col].round(0).astype(int)
        t.insert(0, "#", range(1, 11))
        L += [f"### {title}", "", t.rename(columns={col: "Elo", nc: "matches"}).to_markdown(index=False), ""]

    rows = []
    for label, sub in [("train 2010–21", d[d.year.between(2010, 2021)]), ("validation 2022–23", val)]:
        o = sub[sub.PSW.notna() & sub.PSL.notna()]
        mk = (1 / o.PSW) / (1 / o.PSW + 1 / o.PSL)
        for name, p in [("Overall Elo", win_prob(o.w_elo, o.l_elo)),
                        ("Surface Elo", win_prob(o.w_selo, o.l_selo)),
                        (f"Blend (w={best_w})", win_prob(best_w * o.w_selo + (1 - best_w) * o.w_elo,
                                                        best_w * o.l_selo + (1 - best_w) * o.l_elo)),
                        ("Pinnacle (no vig)", mk)]:
            r = metrics(p); rows.append({"period": label, "model": name, **r})
    perf = pd.DataFrame(rows)
    L += ["## How good is Elo alone? (matches with Pinnacle odds)", "",
          perf.to_markdown(index=False, floatfmt=".4f"), "",
          "Blend weight on surface Elo, chosen on 2022–23 log loss: " +
          ", ".join(f"{w}: {v:.4f}" for w, v in ll.items()), ""]
    (REPORTS / "phase3_elo.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

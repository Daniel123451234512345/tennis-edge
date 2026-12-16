"""Phase 4: leakage-safe features, one row per match, from Player A's point of view.

THE RULE: a feature for a match may only use matches that finished BEFORE it.
We enforce it the same way as Elo. Walk through every match in order (the shared
`event_stream`), and for each match:
    1. read each player's history as it stands  -> features
    2. only then add this match to their history
So the match itself, and everything after it, can never leak in.
`python -m src.leakage_check` tests this by deleting the future and confirming
that no past feature changes.

History comes from tour-level, Challenger and tour-qualifying matches (they're
all real matches the player played). Challenger data ends Apr 2026.

Features (all pre-match)
  Elo        overall, surface, blend (0.4 surface + 0.6 overall), matches played
  Serve      % of service points won, last 365 days, surface-weighted
             (same surface counts 1, other surfaces 0.3), shrunk toward the
             tour average with 300 pseudo-points so small samples aren't extreme
  Return     % of return points won, same treatment
  Form       win rate over the last 10 and the last 20 matches, Laplace-smoothed
  Fatigue    matches and sets played in the last 7 and 14 days
  Rust       days since the player's last match (catches injury layoffs)
  H2H        A's head-to-head win share, shrunk toward 50% with 4 pseudo-matches
  Other      age, tournament level, round, best-of-3/5, surface
  Not used   ranking (missing in 2025-26), betting odds (the benchmark, never a
             feature), anything decided by the match (score, retirement, stats)

Player A / B: for each match a fixed coin flip (a hash of `seq`, so it's
reproducible) decides whether the winner is A. Target y = 1 if A won.

Usage:  python -m src.features
"""
from __future__ import annotations

import re
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from src.elo import PROC, SURF, event_stream, load_extra, win_prob

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

BLEND_W = 0.4          # surface share of the blended Elo (chosen on 2022-23 in Phase 3)
SERVE_WINDOW = 365     # days
OTHER_SURF_W = 0.3     # weight of other-surface matches in serve/return %
SHRINK_PTS = 300       # pseudo-points for serve/return shrinkage
H2H_PRIOR = 4          # pseudo-matches for head-to-head shrinkage
SURFS = ("Hard", "Clay", "Grass")
_SET = re.compile(r"^\d+-\d+")


def n_sets(score) -> int:
    return sum(bool(_SET.match(t)) for t in str(score).split())


def tour_averages(ev: pd.DataFrame, before: str = "2010-01-01") -> tuple[float, float]:
    """Average serve-points-won %, from the 2000-09 warm-up years only.

    Every modelled match is 2010+, so this constant uses nothing from the future.
    (An earlier version averaged up to 2021, which let 2016-21 data nudge 2015
    features. The leakage check caught it.)"""
    e = ev[(ev.tourney_dt < before) & ev.w_svpt.gt(0) & ev.l_svpt.gt(0)]
    won = (e.w_1stWon + e.w_2ndWon).sum() + (e.l_1stWon + e.l_2ndWon).sum()
    pts = e.w_svpt.sum() + e.l_svpt.sum()
    sv = float(won / pts)
    return sv, 1 - sv


class History:
    """Everything we know about one player, up to (not including) the current match."""
    __slots__ = ("pts", "sums", "results", "recent", "last")

    def __init__(self):
        self.pts = deque()                                     # (date, surface, svpt, svwon, rtpt, rtwon)
        self.sums = {s: np.zeros(4) for s in SURFS + ("?",)}   # running sums inside the 365-day window
        self.results = deque(maxlen=20)                        # 1 = win, 0 = loss
        self.recent = deque()                                  # (date, sets) inside 14 days
        self.last = None

    def prune(self, date):
        lim = date - np.timedelta64(SERVE_WINDOW, "D")
        while self.pts and self.pts[0][0] < lim:
            _, s, *v = self.pts.popleft()
            self.sums[s] -= v
        lim14 = date - np.timedelta64(14, "D")
        while self.recent and self.recent[0][0] < lim14:
            self.recent.popleft()


def player_feats(h: History, s: str, d, sv_avg: float, rt_avg: float) -> list:
    """One player's history-based features for a match on surface s, date d."""
    h.prune(d)
    tot = sum(h.sums.values())
    same = h.sums[s] if s != "?" else np.zeros(4)
    wsum = same + OTHER_SURF_W * (tot - same)
    sv = (wsum[1] + sv_avg * SHRINK_PTS) / (wsum[0] + SHRINK_PTS)
    rt = (wsum[3] + rt_avg * SHRINK_PTS) / (wsum[2] + SHRINK_PTS)
    r = list(h.results)
    f10 = (sum(r[-10:]) + 1) / (len(r[-10:]) + 2)
    f20 = (sum(r) + 1) / (len(r) + 2)
    lim7 = d - np.timedelta64(7, "D")
    m7 = [x for x in h.recent if x[0] >= lim7]
    # max(0, .): estimated dates can be off by a day or two
    days = max(0.0, float((d - h.last) / np.timedelta64(1, "D"))) if h.last is not None else np.nan
    return [sv, rt, wsum[0], f10, f20, len(r), len(m7), sum(x[1] for x in m7),
            len(h.recent), sum(x[1] for x in h.recent), days]


P_FEATS = ["serve", "return", "svc_pts_365", "form10", "form20", "n_recent",
           "m7", "sets7", "m14", "sets14", "days_since"]


def derive(out: pd.DataFrame) -> pd.DataFrame:
    """A_/B_ base columns (elo, selo, n, age, P_FEATS, h2h wins) -> gap features.
    Shared by training and the prediction CLI, so both compute features identically."""
    out["A_selo"] = out.A_selo.fillna(out.A_elo)   # no surface (rare) -> fall back to overall
    out["B_selo"] = out.B_selo.fillna(out.B_elo)
    out["A_blend"] = BLEND_W * out.A_selo + (1 - BLEND_W) * out.A_elo
    out["B_blend"] = BLEND_W * out.B_selo + (1 - BLEND_W) * out.B_elo
    for p in ["elo", "selo", "blend", "age", "serve", "return", "form10", "form20", "m7", "sets7", "m14", "sets14"]:
        out[f"d_{p}"] = out[f"A_{p}"] - out[f"B_{p}"]
    out["d_log_n"] = np.log1p(out.A_n) - np.log1p(out.B_n)
    out["d_log_days"] = np.log1p(out.A_days_since.fillna(365).clip(upper=365)) - \
                        np.log1p(out.B_days_since.fillna(365).clip(upper=365))
    # serve vs return matchup: how A's serve should fare against B's return, and vice versa
    out["d_matchup"] = (out.A_serve - out.B_return) - (out.B_serve - out.A_return)
    out["h2h_n"] = out.A_h2h_wins + out.B_h2h_wins
    out["h2h"] = (out.A_h2h_wins + H2H_PRIOR * 0.5) / (out.h2h_n + H2H_PRIOR)
    out["p_elo_surface"] = win_prob(out.A_selo, out.B_selo)
    out["p_elo_blend"] = win_prob(out.A_blend, out.B_blend)
    return out


def build(m: pd.DataFrame, extra: pd.DataFrame | None, elo_pre: pd.DataFrame, return_state: bool = False):
    ev = event_stream(m, extra)
    sv_avg, rt_avg = tour_averages(ev)
    hist: dict[str, History] = defaultdict(History)
    h2h: dict[tuple[str, str], int] = defaultdict(int)          # (winner, loser) -> wins
    feats = {}

    surf = ev.surface.map(SURF).fillna("?").values
    date = ev.match_date.values.astype("datetime64[D]")
    cols = [ev[c].values for c in ("seq", "winner_pid", "loser_pid", "is_walkover", "score",
                                   "w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon")]

    for i in range(len(ev)):
        sq, w, l, wo, sc, wsv, w1, w2, lsv, l1, l2 = (c[i] for c in cols)
        s, d = surf[i], date[i]
        hw, hl = hist[w], hist[l]
        if sq >= 0:                               # 1) features from history so far
            feats[sq] = (player_feats(hw, s, d, sv_avg, rt_avg), player_feats(hl, s, d, sv_avg, rt_avg),
                         h2h[(w, l)], h2h[(l, w)])
        if wo:                                    # walkover: nothing was played
            continue
        # 2) only now add this match to both players' history
        if wsv > 0 and lsv > 0:
            wwon, lwon = w1 + w2, l1 + l2
            for h, v in ((hw, (wsv, wwon, lsv, lsv - lwon)), (hl, (lsv, lwon, wsv, wsv - wwon))):
                h.pts.append((d, s, *v))
                h.sums[s] += v
        k = n_sets(sc)
        for h, res in ((hw, 1), (hl, 0)):
            h.results.append(res)
            h.recent.append((d, k))
            h.last = d
        h2h[(w, l)] += 1

    # ---- assemble, from Player A's point of view
    seqs = m.seq.values
    fw = np.array([feats[q][0] for q in seqs], float)
    fl = np.array([feats[q][1] for q in seqs], float)
    hw_ = np.array([feats[q][2] for q in seqs], float)
    hl_ = np.array([feats[q][3] for q in seqs], float)

    e = elo_pre.set_index("seq").loc[seqs]
    # Fixed coin flip per match: hash of seq (same answer whatever data is loaded)
    a_is_w = ((seqs.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)) < np.uint64(2**31)

    def pick(wv, lv):
        wv, lv = np.asarray(wv, float), np.asarray(lv, float)
        return np.where(a_is_w, wv, lv), np.where(a_is_w, lv, wv)

    out = pd.DataFrame({"seq": seqs, "date": m.match_date.values, "year": m.year.values,
                        "surface": m.surface.map(SURF).values, "level": m.tourney_level.values,
                        "round": m["round"].values, "round_rank": m.round_rank.values,
                        "best_of": m.best_of.values, "tourney": m.tourney_name.values,
                        "src": m.src.values, "y": a_is_w.astype(int)})
    out["A_pid"] = np.where(a_is_w, m.winner_pid, m.loser_pid)
    out["B_pid"] = np.where(a_is_w, m.loser_pid, m.winner_pid)
    out["A_name"] = np.where(a_is_w, m.winner_name, m.loser_name)
    out["B_name"] = np.where(a_is_w, m.loser_name, m.winner_name)

    for name, (wv, lv) in {"elo": (e.w_elo, e.l_elo), "selo": (e.w_selo, e.l_selo),
                           "n": (e.w_n, e.l_n), "sn": (e.w_sn, e.l_sn),
                           "age": (m.winner_age, m.loser_age)}.items():
        out[f"A_{name}"], out[f"B_{name}"] = pick(wv, lv)
    for j, p in enumerate(P_FEATS):
        out[f"A_{p}"], out[f"B_{p}"] = pick(fw[:, j], fl[:, j])
    out["A_h2h_wins"], out["B_h2h_wins"] = pick(hw_, hl_)
    out = derive(out)

    # ---- odds, re-oriented to A (benchmark + backtest only, NEVER features)
    for col_w, col_l, name in [("PSW", "PSL", "ps"), ("AvgW", "AvgL", "avg"), ("MaxW", "MaxL", "max"),
                               ("kg_avgw", "kg_avgl", "kgavg"), ("kg_bestw", "kg_bestl", "kgbest")]:
        out[f"A_odds_{name}"], out[f"B_odds_{name}"] = pick(m[col_w], m[col_l])
    pw_open = m.kg_open_pw.values.astype(float)
    out["A_kg_open_prob"] = np.where(a_is_w, pw_open, 1 - pw_open)
    out["odds_src"] = m.odds_src.values
    out["is_retired"] = m.is_retired.values
    out["is_walkover"] = m.is_walkover.values
    if return_state:
        return out, {"hist": hist, "h2h": h2h, "sv_avg": sv_avg, "rt_avg": rt_avg}
    return out


FEATURES = ["d_elo", "d_selo", "d_blend", "d_log_n", "d_serve", "d_return", "d_matchup",
            "d_form10", "d_form20", "d_m7", "d_sets7", "d_m14", "d_sets14", "d_log_days",
            "h2h", "h2h_n", "d_age", "A_age", "B_age", "round_rank", "best_of"]
CATEGORICAL = ["surface", "level"]


def main() -> None:
    m = pd.read_parquet(PROC / "matches.parquet")
    elo_pre = pd.read_parquet(PROC / "elo.parquet")
    f = build(m, load_extra(), elo_pre)
    f = f[(f.year >= 2010) & ~f.is_walkover].reset_index(drop=True)   # 2000-09 = warm-up only
    f.to_parquet(PROC / "features.parquet", index=False)
    print(f"features.parquet: {len(f):,} rows x {f.shape[1]} cols, {f.date.min():%Y-%m-%d} .. {f.date.max():%Y-%m-%d}")
    print(f"Player A won {f.y.mean():.3f} of rows (should be about 0.5)")


if __name__ == "__main__":
    main()

"""Phase 2: link the three sources into one chronological match table with odds.

Sources and how they're used
----------------------------
- Sackmann (2010 -> Apr 2026): the backbone. Results, serve stats, player ids.
- tennis-data (2010 -> 28 Jun 2025): odds (Pinnacle PS*, average Avg*, max Max*).
  Linked to Sackmann rows by: date window + both players' (surname, first initial).
- Kaggle "Sackmann format + odds" (2025 -> 15 Nov 2026):
    * up to CUTOFF it overlaps Sackmann, so we link it the same way and use those
      links to learn which Kaggle player id is which Sackmann player;
    * after CUTOFF its rows ARE the matches (Sackmann stops), with consensus odds.

Nothing is dropped silently: every odds row that fails to link is written to
data/processed/unmatched_*.csv with a reason, and the summary is in
reports/phase2_matching.md.

Usage:  python -m src.matching
"""
from __future__ import annotations

import glob
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.names import abbrev_key, full_name_keys, norm, surname_tokens

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

# Sackmann has every tournament complete through Madrid (starts 22 Apr 2026);
# Kaggle's next event is Rome (6 May). So: Sackmann <= CUTOFF, Kaggle > CUTOFF.
CUTOFF = pd.Timestamp("2026-04-30")

# A match is played between ~4 days before and ~20 days after the tournament's
# listed start date (Grand Slams last two weeks; some events list a Monday start
# but play from Saturday).
WINDOW = (-4, 20)

ROUND_RANK = {"R128": 1, "R64": 2, "R32": 3, "RR": 3.5, "R16": 4, "QF": 5,
              "SF": 6, "BR": 6.5, "F": 7}

TD_ODDS = ["PSW", "PSL", "AvgW", "AvgL", "MaxW", "MaxL", "B365W", "B365L"]


# --------------------------------------------------------------------------- loading
def load_sackmann() -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW / "sackmann" / "atp_matches_*.csv")))
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df["tourney_dt"] = pd.to_datetime(df.tourney_date.astype(str))
    df["winner_pid"] = "S" + df.winner_id.astype(str)
    df["loser_pid"] = "S" + df.loser_id.astype(str)
    df["src"] = "sackmann"
    return df


def load_tennis_data() -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW / "tennis_data" / "*.xls*")))
    parts = []
    for f in files:
        d = pd.read_excel(f)
        d["td_file"] = Path(f).name
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["Date"] = pd.to_datetime(df.Date)
    for c in TD_ODDS:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    return df.reset_index(drop=True)


def load_kaggle() -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW / "kaggle" / "atp_matches_*.csv")))
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df["tourney_dt"] = pd.to_datetime(df.tourney_date.astype(str))
    df["match_date"] = pd.to_datetime(df.start_time_utc, utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    df.loc[df["round"].isna(), "round"] = "RR"  # Tour Finals group stage has no round label
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- linking
class SackmannIndex:
    """Lookups for finding a Sackmann match from two abbreviated names + a date."""

    def __init__(self, sk: pd.DataFrame):
        self.sk = sk
        self.tdt = sk.tourney_dt.values
        names = pd.concat([sk[["winner_pid", "winner_name"]].set_axis(["pid", "name"], axis=1),
                           sk[["loser_pid", "loser_name"]].set_axis(["pid", "name"], axis=1)])
        self.pid_name = names.groupby("pid").name.agg(lambda s: s.mode().iat[0]).to_dict()
        self.key_index: dict[tuple[str, str], set[str]] = defaultdict(set)
        for pid, name in self.pid_name.items():
            for k in full_name_keys(name):
                self.key_index[k].add(pid)
        self.pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, (w, l) in enumerate(zip(sk.winner_pid.values, sk.loser_pid.values)):
            self.pairs[(w, l)].append(i)
        # fuzzy fallback: name tokens per row, rows sorted by date for window slicing
        self.w_tok = [set(norm(n).split()) for n in sk.winner_name.values]
        self.l_tok = [set(norm(n).split()) for n in sk.loser_name.values]
        self.order = np.argsort(self.tdt, kind="stable")
        self.sorted_tdt = self.tdt[self.order]
        self.tid = sk.tourney_id.astype(str).values

    def _in_window(self, i: int, date: np.datetime64) -> int | None:
        delta = int((date - self.tdt[i]) / np.timedelta64(1, "D"))
        return delta if WINDOW[0] <= delta <= WINDOW[1] else None

    def _pair_hits(self, cw, cl, date):
        hits = []
        for a in cw:
            for b in cl:
                for i in self.pairs.get((a, b), ()):
                    d = self._in_window(i, date)
                    if d is not None:
                        hits.append((i, d))
        return hits

    def find(self, w_name: str, l_name: str, date, surface: str | None,
             learned: dict[str, str] | None = None, only_tid: str | None = None):
        """Return (sk_row, method, reason). sk_row is None when not linked."""
        date = np.datetime64(date)
        kw, kl = abbrev_key(w_name), abbrev_key(l_name)
        cw = set(self.key_index.get(kw, ()))
        cl = set(self.key_index.get(kl, ()))
        if learned:
            if w_name in learned: cw = {learned[w_name]}
            if l_name in learned: cl = {learned[l_name]}

        hits = self._pair_hits(cw, cl, date)
        if only_tid is not None:
            hits = [h for h in hits if self.tid[h[0]] == only_tid]
        if hits:
            if len(hits) > 1 and surface is not None:  # tie-break on surface, then date
                same = [h for h in hits if self.sk.surface.iat[h[0]] == surface]
                hits = same or hits
            i, _ = min(hits, key=lambda h: abs(h[1]))
            return i, "learned" if learned else "exact", None
        if self._pair_hits(cl, cw, date):
            return None, None, "winner_differs"

        # Fuzzy fallback: any surname token in common, restricted to the date window
        lo = np.searchsorted(self.sorted_tdt, date - np.timedelta64(WINDOW[1], "D"))
        hi = np.searchsorted(self.sorted_tdt, date - np.timedelta64(WINDOW[0], "D"), side="right")
        tw = surname_tokens(w_name, abbreviated=True)
        tl = surname_tokens(l_name, abbreviated=True)
        found = [j for j in self.order[lo:hi] if tw & self.w_tok[j] and tl & self.l_tok[j]
                 and (only_tid is None or self.tid[j] == only_tid)]
        if surface is not None and len(found) > 1:
            found = [j for j in found if self.sk.surface.iat[j] == surface] or found
        if len(found) == 1:
            return int(found[0]), "fuzzy", None
        if len(found) > 1:
            return None, None, "ambiguous"
        if not cw or not cl:
            return None, None, "player_not_found"
        return None, None, "no_match_in_window"


def est_match_date(tourney_dt: pd.Series, round_rank: pd.Series, level: pd.Series) -> pd.Series:
    """Estimated match date when no source gives one. Count back from the final:
    Grand Slams finish on day 13 with rounds 2 days apart; other events finish on
    day 6 with rounds 1 day apart. Qualifying (rank < 1) runs the 3 days before."""
    rr = round_rank.astype(float)
    gs = level.astype(str).eq("G").values
    off = np.where(gs, 13 - 2 * (7 - rr), 6 - (7 - rr))
    off = np.where(rr < 1, -3 + rr * 10, np.clip(off, 0, None))
    return tourney_dt + pd.to_timedelta(off, unit="D")


def link_rows(idx: SackmannIndex, df: pd.DataFrame, wcol: str, lcol: str, dcol: str,
              scol: str | None, tkey: pd.Series | None = None) -> pd.DataFrame:
    """Link every row of df to a Sackmann row. Two passes: name keys, then learned names."""
    out = pd.DataFrame(index=df.index, columns=["sk_row", "method", "reason"], dtype=object)

    def run(rows, learned=None):
        for r in rows:
            row = df.loc[r]
            surf = row[scol] if scol else None
            i, m, why = idx.find(row[wcol], row[lcol], row[dcol], surf, learned)
            out.loc[r] = [i, m, why]

    run(df.index)
    # Learn "abbreviated name -> Sackmann pid" from confident links, then retry the rest
    votes: dict[str, Counter] = defaultdict(Counter)
    for r in out.index[out.method == "exact"]:
        sr = idx.sk.iloc[int(out.at[r, "sk_row"])]
        votes[df.at[r, wcol]][sr.winner_pid] += 1
        votes[df.at[r, lcol]][sr.loser_pid] += 1
    learned = {n: c.most_common(1)[0][0] for n, c in votes.items()
               if c.most_common(1)[0][1] >= 2 and c.most_common(1)[0][1] / sum(c.values()) >= 0.9}
    run(out.index[out.sk_row.isna()], learned)

    # Fuzzy links whose first initial disagrees (e.g. "Rochus C." -> Olivier Rochus) are
    # accepted only when the same name -> player pairing repeats 3+ times, i.e. a
    # consistent spelling difference ("Dolgopolov O." = Alexandr Dolgopolov), not a namesake.
    fz = out.index[out.method == "fuzzy"]
    pairs = []
    for r in fz:
        sr = idx.sk.iloc[int(out.at[r, "sk_row"])]
        for nm, full, pid in ((df.at[r, wcol], sr.winner_name, sr.winner_pid),
                              (df.at[r, lcol], sr.loser_name, sr.loser_pid)):
            if abbrev_key(nm)[1] != norm(full)[:1]:
                pairs.append((r, nm, pid))
    seen = Counter((nm, pid) for _, nm, pid in pairs)
    bad = {r for r, nm, pid in pairs if seen[(nm, pid)] < 3}
    out.loc[list(bad), ["sk_row", "method", "reason"]] = [None, None, "fuzzy_initial_mismatch"]

    # Tournament consistency: all rows of one source tournament (tkey) should land in the
    # same Sackmann tournament. A row pointing elsewhere (same two players met in a
    # neighbouring week, and Sackmann lacks one of those matches) is rejected.
    if tkey is not None:
        lk = out.dropna(subset=["sk_row"])
        tid = pd.Series(idx.sk.tourney_id.values[lk.sk_row.astype(int).values], index=lk.index)
        major = tid.groupby(tkey.loc[lk.index]).agg(lambda s: s.mode().iat[0])
        tid = tid.astype(str)
        major = major.astype(str)
        wrong = tid.index[tid.values != major.loc[tkey.loc[lk.index]].values]
        # Retry inside the right tournament (e.g. Murray-Kohlschreiber met in Munich AND
        # Madrid a week later; the first pass grabbed the wrong week)
        for r in wrong:
            row = df.loc[r]
            i, m, why = idx.find(row[wcol], row[lcol], row[dcol], row[scol] if scol else None,
                                 learned, only_tid=major.loc[tkey.loc[r]])
            out.loc[r] = [i, "tournament_fix", None] if i is not None else [None, None, "wrong_tournament"]

    # One Sackmann match may be claimed only once: keep the closest date, log the rest
    linked = out.dropna(subset=["sk_row"]).copy()
    linked["gap"] = [abs((df.at[r, dcol] - idx.sk.tourney_dt.iat[int(i)]).days)
                     for r, i in linked.sk_row.items()]
    dup = linked.sort_values("gap").duplicated("sk_row", keep="first")
    out.loc[dup[dup].index, ["sk_row", "method", "reason"]] = [None, None, "duplicate"]
    return out


# --------------------------------------------------------------------------- build
def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    sk_all = load_sackmann()
    sk = sk_all[sk_all.tourney_dt <= CUTOFF].reset_index(drop=True)
    td = load_tennis_data()
    kg = load_kaggle()
    idx = SackmannIndex(sk)
    print(f"Sackmann {len(sk):,} rows | tennis-data {len(td):,} | Kaggle {len(kg):,}")

    # ---- 1. tennis-data -> Sackmann
    td_link = link_rows(idx, td, "Winner", "Loser", "Date", "Surface",
                        tkey=td.td_file + "|" + td.ATP.astype(str) + "|" + td.Tournament.astype(str))  # ATP = event number in season
    td = td.join(td_link)
    print("tennis-data linked:", td.sk_row.notna().mean().round(4))

    # ---- 2. Kaggle overlap -> Sackmann; learn Kaggle id -> Sackmann pid
    kg_ov = kg[kg.tourney_dt <= CUTOFF]
    kg_link = link_rows(idx, kg_ov, "winner_name", "loser_name", "match_date", "surface",
                        tkey=kg_ov.tourney_id.astype(str))
    kg = kg.join(kg_link)
    votes: dict[str, Counter] = defaultdict(Counter)
    for r in kg.index[kg.sk_row.notna()]:
        sr = sk.iloc[int(kg.at[r, "sk_row"])]
        votes[str(kg.at[r, "winner_id"])][sr.winner_pid] += 1
        votes[str(kg.at[r, "loser_id"])][sr.loser_pid] += 1
    kmap = {k: c.most_common(1)[0][0] for k, c in votes.items()}
    # Players not in the overlap: match by name key, preferring a unique hit among recently
    # active players (2024+), else a unique hit among all Sackmann players since 2010
    # (veterans returning, e.g. Cecchinato). Otherwise treat as a genuinely new player.
    recent = set(pd.concat([sk.loc[sk.tourney_dt >= "2024-01-01", "winner_pid"],
                            sk.loc[sk.tourney_dt >= "2024-01-01", "loser_pid"]]))
    kg_names = pd.concat([kg[["winner_id", "winner_name"]].set_axis(["kid", "name"], axis=1),
                          kg[["loser_id", "loser_name"]].set_axis(["kid", "name"], axis=1)]).drop_duplicates("kid")
    via = Counter()
    for kid, name in zip(kg_names.kid.astype(str), kg_names.name):
        if kid in kmap:
            via["overlap_links"] += 1
            continue
        every = idx.key_index.get(abbrev_key(name), set())
        c = every & recent
        if len(c) != 1:
            c = set(every)
        if len(c) == 1:
            kmap[kid] = c.pop(); via["name_key"] += 1
        else:
            kmap[kid] = "K" + kid; via["new_player"] += 1

    # ---- 3. Unified table
    sk = sk.copy()
    sk["match_date"] = pd.NaT
    sk["odds_src"] = None
    for c in TD_ODDS:
        sk[c] = np.nan
    sk["td_comment"] = None
    t = td.dropna(subset=["sk_row"])
    rows = t.sk_row.astype(int).values
    for c in TD_ODDS:
        sk.loc[rows, c] = t[c].values
    sk.loc[rows, "match_date"] = t.Date.values
    sk.loc[rows, "td_comment"] = t.Comment.values

    KG_COLS = {"winner_close_prob": "kg_close_pw", "winner_open_prob": "kg_open_pw",
               "winner_close_fair_odds": "kg_fairw", "loser_close_fair_odds": "kg_fairl",
               "winner_best_close_odds": "kg_bestw", "loser_best_close_odds": "kg_bestl",
               "margin_pct": "kg_margin", "bookmakers": "kg_books"}
    for c in KG_COLS.values():
        sk[c] = np.nan
    k = kg.dropna(subset=["sk_row"])
    krows = k.sk_row.astype(int).values
    for src, dst in KG_COLS.items():
        sk.loc[krows, dst] = k[src].values
    miss = sk.loc[krows, "match_date"].isna().values
    sk.loc[krows[miss], "match_date"] = k.match_date.values[miss]

    post = kg[kg.tourney_dt > CUTOFF].copy()
    post["winner_pid"] = post.winner_id.astype(str).map(kmap)
    post["loser_pid"] = post.loser_id.astype(str).map(kmap)
    post["src"] = "kaggle"
    post = post.rename(columns=KG_COLS)
    # Use the Sackmann spelling of names where we know the player
    post["winner_name"] = post.winner_pid.map(idx.pid_name).fillna(post.winner_name)
    post["loser_name"] = post.loser_pid.map(idx.pid_name).fillna(post.loser_name)
    keep = [c for c in sk.columns if c in post.columns]
    m = pd.concat([sk, post[keep]], ignore_index=True)

    # Average odds incl. vig for Kaggle rows (spread the median margin proportionally)
    f = 1 + m.kg_margin / 100
    m["kg_avgw"] = 1 / ((1 / m.kg_fairw) * f)
    m["kg_avgl"] = 1 / ((1 / m.kg_fairl) * f)
    has_td = m.PSW.notna() | m.AvgW.notna()
    has_kg = m.kg_close_pw.notna()
    m.loc[has_kg, "odds_src"] = "kaggle"
    m.loc[has_td, "odds_src"] = "tennis-data"  # tennis-data wins where both exist (has Pinnacle)

    m["round_rank"] = m["round"].map(ROUND_RANK).fillna(3)
    m["match_date_est"] = m.match_date.isna()
    m["match_date"] = m.match_date.fillna(est_match_date(m.tourney_dt, m.round_rank, m.tourney_level))
    sc = m.score.fillna("")
    m["is_walkover"] = sc.str.contains("W/O") | (m.td_comment == "Walkover")
    m["is_retired"] = sc.str.contains("RET") | (m.td_comment == "Retired")
    m = m.sort_values(["tourney_dt", "tourney_id", "round_rank", "match_num"], kind="stable").reset_index(drop=True)
    m["seq"] = np.arange(len(m))
    m["year"] = m.tourney_dt.dt.year
    m["tourney_id"] = m.tourney_id.astype(str)
    for c in ["winner_id", "loser_id", "winner_seed", "loser_seed", "winner_entry", "loser_entry", "td_comment", "odds_src"]:
        m[c] = m[c].astype("string")
    m.to_parquet(PROC / "matches.parquet", index=False)

    # ---- 4. Logs + report
    td_un = td[td.sk_row.isna()][["td_file", "Date", "Tournament", "Surface", "Round", "Winner", "Loser", "Comment", "reason"]]
    td_un.to_csv(PROC / "unmatched_tennis_data.csv", index=False)
    kg_ov = kg[kg.tourney_dt <= CUTOFF]
    kg_un = kg_ov[kg_ov.sk_row.isna()][["tourney_dt", "tourney_name", "tourney_level", "round", "winner_name", "loser_name", "score", "reason"]]
    kg_un.to_csv(PROC / "unmatched_kaggle.csv", index=False)
    write_report(td, kg_ov, m, via, idx)


def write_report(td, kg_ov, m, via, idx) -> None:
    L = ["# Phase 2 — Matching report", ""]
    td["year"] = td.Date.dt.year
    by = td.groupby("year").agg(rows=("Winner", "size"), linked=("sk_row", lambda s: s.notna().sum()))
    by["rate"] = (by.linked / by.rows).map("{:.1%}".format)
    L += ["## 1. tennis-data odds rows → Sackmann matches", "",
          f"**{td.sk_row.notna().sum():,} / {len(td):,} linked ({td.sk_row.notna().mean():.2%})**", "",
          by.to_markdown(), "",
          "How they were linked: " + ", ".join(f"{k} {v:,}" for k, v in td.method.value_counts().items()), "",
          "Why the rest weren't: " + ", ".join(f"{k} {v:,}" for k, v in td.reason.value_counts().items()), ""]
    lk = td.dropna(subset=["sk_row"])
    surf_ok = (lk.Surface.values == idx.sk.surface.values[lk.sk_row.astype(int).values]).mean()
    L += [f"Surface agrees on {surf_ok:.2%} of linked rows.", ""]

    kgn = kg_ov[kg_ov.tourney_level != "D"]
    L += ["## 2. Kaggle rows (Jan 2025 – Apr 2026 overlap) → Sackmann", "",
          f"**{kgn.sk_row.notna().sum():,} / {len(kgn):,} tour-level rows linked ({kgn.sk_row.notna().mean():.2%})** "
          f"(team events excluded: Sackmann and Kaggle cover different team events)", "",
          "Why the rest weren't: " + ", ".join(f"{k} {v:,}" for k, v in kgn.reason.value_counts().items()), "",
          "Kaggle player ids → Sackmann players: " + ", ".join(f"{k} {v:,}" for k, v in via.items()), ""]

    tour = m[~m.tourney_level.isin(["D"]) & (m.year >= 2010)]  # 2000-09 = Elo warm-up, no odds
    cov = tour.groupby("year").agg(matches=("seq", "size"),
                                   any_odds=("odds_src", lambda s: s.notna().mean()),
                                   pinnacle=("PSW", lambda s: s.notna().mean()))
    cov["any_odds"] = cov.any_odds.map("{:.1%}".format)
    cov["pinnacle"] = cov.pinnacle.map("{:.1%}".format)
    src = m.groupby(["year", "src"]).size().unstack(fill_value=0)
    L += ["## 3. Final table: `data/processed/matches.parquet`", "",
          f"{len(m):,} matches, {m.tourney_dt.min():%d %b %Y} – {m.tourney_dt.max():%d %b %Y}. "
          f"Walkovers {m.is_walkover.sum():,}, retirements {m.is_retired.sum():,}.", "",
          "Odds coverage of tour-level matches (excluding team events):", "", cov.to_markdown(), "",
          "Rows by source:", "", src.to_markdown(), ""]
    (REPORTS / "phase2_matching.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()

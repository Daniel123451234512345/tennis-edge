"""Phase 7: prediction CLI.

    python -m src.predict "Sinner" "Alcaraz" --surface hard --level M --odds -125 +105

Prints both model probabilities, the price's implied probabilities (raw and
vig-free), the edge, and BET A / BET B / NO BET. Every prediction is appended to
reports/paper_trades.csv so you can paper-trade the model on future matches. Fill
in the `result` column (A or B) afterwards, then run `python -m src.predict --report`.

Features are computed with the SAME code used for training (`features.player_feats`
and `features.derive`), from each player's history up to the last match in the data.

Odds can be American (-125, +105) or decimal (1.80, 2.05).
First run (or after new data): add --refresh to rebuild the player state and refit
the final models on all matches 2010-2026 (about 30 seconds).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import features as F
from src import train as T
from src.elo import PROC, load_extra
from src.names import norm

ROOT = Path(__file__).resolve().parents[1]
STATE = T.MODELS / "cli_state.pkl"
LOG = ROOT / "reports" / "paper_trades.csv"
ROUNDS = {"Q": 0.3, "R128": 1, "R64": 2, "R32": 3, "RR": 3.5, "R16": 4, "QF": 5, "SF": 6, "F": 7}
LEVELS = {"G": "Grand Slam", "M": "Masters 1000", "A": "ATP 250/500", "F": "Tour Finals", "D": "Davis Cup / team", "O": "Olympics"}
KELLY_FRACTION, KELLY_CAP = 0.25, 0.02


# ----------------------------------------------------------------------------- setup
def refresh() -> None:
    print("Rebuilding player state and refitting final models on 2010-2026 ...", file=sys.stderr)
    m = pd.read_parquet(PROC / "matches.parquet")
    elo_pre = pd.read_parquet(PROC / "elo.parquet")
    _, state = F.build(m, load_extra(), elo_pre, return_state=True)
    # Current age = age at last appearance + time since
    ages = pd.concat([m[["winner_pid", "winner_age", "tourney_dt"]].set_axis(["pid", "age", "asof"], axis=1),
                      m[["loser_pid", "loser_age", "tourney_dt"]].set_axis(["pid", "age", "asof"], axis=1)]).dropna()
    ages = ages.sort_values("asof").groupby("pid").last()
    state = {"hist": dict(state["hist"]), "h2h": dict(state["h2h"]), "sv_avg": state["sv_avg"],
             "rt_avg": state["rt_avg"], "ages": ages, "data_end": m.tourney_dt.max()}
    with open(STATE, "wb") as fh:
        pickle.dump(state, fh)
    cfg = json.loads((T.MODELS / "config.json").read_text())
    f = T.prepare(pd.read_parquet(PROC / "features.parquet"))
    joblib.dump(T.fit_lr(f, cfg["lr_C"]), T.MODELS / "final_lr.joblib")
    T.fit_xgb(f, cfg["xgb_params"], cfg["xgb_trees"]).save_model(T.MODELS / "final_xgb.json")
    print(f"Done: {len(f):,} training matches, data through {state['data_end']:%Y-%m-%d}.", file=sys.stderr)


def load():
    if not STATE.exists() or not (T.MODELS / "final_lr.joblib").exists():
        refresh()
    with open(STATE, "rb") as fh:
        state = pickle.load(fh)
    import xgboost as xgb
    xg = xgb.XGBClassifier(); xg.load_model(T.MODELS / "final_xgb.json")
    return state, joblib.load(T.MODELS / "final_lr.joblib"), xg, pd.read_parquet(PROC / "elo_current.parquet")


# ----------------------------------------------------------------------------- inputs
def parse_odds(s: str) -> float:
    s = s.strip()
    v = float(s)
    if s.startswith(("+", "-")) or abs(v) >= 100:          # American
        if abs(v) < 100:
            raise ValueError(f"American odds must be <= -100 or >= +100, got {s}")
        return 1 + (v / 100 if v > 0 else 100 / -v)
    if v <= 1.0:
        raise ValueError(f"decimal odds must be above 1.0, got {s}")
    return v


def american(d: float) -> str:
    return f"+{(d - 1) * 100:.0f}" if d >= 2 else f"-{100 / (d - 1):.0f}"


def find_player(query: str, elo: pd.DataFrame, data_end) -> pd.Series:
    q = norm(query)
    cand = elo.assign(nn=elo.name.map(norm))
    recent = cand.last_match >= data_end - pd.Timedelta(days=730)
    exact = cand[cand.nn == q]
    if len(exact) == 0:
        toks = q.split()
        hit = cand.nn.map(lambda n: all(t in n.split() or (len(t) > 3 and t in n) for t in toks))
        exact = cand[hit & recent]
        if len(exact) == 0:
            exact = cand[hit]
    if len(exact) == 0:
        raise SystemExit(f"No player matches '{query}'. Try the full name, e.g. 'Jannik Sinner'.")
    if len(exact) > 1:
        exact = exact.sort_values(["last_match", "n"], ascending=False)
        top = exact.iloc[0]
        if exact.iloc[1].last_match >= data_end - pd.Timedelta(days=365) and top.n < 5 * exact.iloc[1].n:
            opts = "\n  ".join(f"{r['name']} (last match {r.last_match:%Y-%m-%d}, {r.n} matches)"
                               for _, r in exact.head(6).iterrows())
            raise SystemExit(f"'{query}' is ambiguous. Did you mean:\n  {opts}")
        return top
    return exact.iloc[0]


# ----------------------------------------------------------------------------- core
def feature_row(a, b, surface, level, rnd, best_of, date, state) -> pd.DataFrame:
    d = np.datetime64(date, "D")
    r = {"surface": surface, "level": level, "round_rank": ROUNDS[rnd], "best_of": best_of}
    for side, p in (("A", a), ("B", b)):
        h = copy.deepcopy(state["hist"].get(p.pid, F.History()))
        vals = F.player_feats(h, surface, d, state["sv_avg"], state["rt_avg"])
        r.update({f"{side}_{k}": v for k, v in zip(F.P_FEATS, vals)})
        r[f"{side}_elo"], r[f"{side}_n"] = p.elo, p.n
        r[f"{side}_selo"] = p[f"elo_{surface.lower()}"]
        ag = state["ages"].loc[p.pid] if p.pid in state["ages"].index else None
        r[f"{side}_age"] = (ag["age"] + (pd.Timestamp(date) - ag["asof"]).days / 365.25) if ag is not None else np.nan
    r["A_h2h_wins"] = state["h2h"].get((a.pid, b.pid), 0)
    r["B_h2h_wins"] = state["h2h"].get((b.pid, a.pid), 0)
    return T.prepare(F.derive(pd.DataFrame([r])))


def main() -> None:
    ap = argparse.ArgumentParser(description="ATP match probabilities and value-bet check.")
    ap.add_argument("player_a", nargs="?")
    ap.add_argument("player_b", nargs="?")
    ap.add_argument("--surface", choices=["hard", "clay", "grass"])
    ap.add_argument("--level", choices=list(LEVELS), help="G Slam, M Masters, A 250/500, F Finals, D Davis Cup, O Olympics")
    ap.add_argument("--odds", nargs=2, metavar=("ODDS_A", "ODDS_B"), help="American (-125 +105) or decimal (1.8 2.05)")
    ap.add_argument("--round", default="R32", choices=list(ROUNDS))
    ap.add_argument("--best-of", type=int, choices=[3, 5])
    ap.add_argument("--date", default=dt.date.today().isoformat(), help="match date, YYYY-MM-DD (default today)")
    ap.add_argument("--margin", type=float, default=0.04, help="required edge over 1/odds (default 0.04)")
    ap.add_argument("--no-log", action="store_true", help="don't append to the paper-trading log")
    ap.add_argument("--refresh", action="store_true", help="rebuild player state + refit final models")
    ap.add_argument("--report", action="store_true", help="summarise settled paper trades")
    args = ap.parse_args(sys.argv[1:])

    if args.refresh:
        refresh()
        if not args.player_a:
            return
    if args.report:
        return report()
    if not (args.player_a and args.player_b and args.surface and args.level and args.odds):
        ap.error("need PLAYER_A PLAYER_B --surface --level --odds ODDS_A ODDS_B")

    state, lr, xg, elo = load()
    a = find_player(args.player_a, elo, state["data_end"])
    b = find_player(args.player_b, elo, state["data_end"])
    if a.pid == b.pid:
        raise SystemExit("Both names matched the same player.")
    surface = args.surface.capitalize()
    best_of = args.best_of or (5 if args.level == "G" else 3)
    try:
        oa, ob = parse_odds(args.odds[0]), parse_odds(args.odds[1])
    except ValueError as e:
        raise SystemExit(f"Bad odds: {e}")

    res = analyse(state, lr, xg, a, b, surface, args.level, args.round, best_of, args.date, oa, ob, args.margin)
    an, bn = res["a_name"], res["b_name"]
    w = max(len(an), len(bn), 12)
    print(f"\n{an} vs {bn}")
    print(f"{surface}, {LEVELS[args.level]}, {args.round}, best of {best_of}, {args.date}")
    print(f"(player data through {state['data_end']:%Y-%m-%d})\n")
    row = lambda lab, x, y: print(f"  {lab:<22}{x:>{w}}  {y:>{w}}")
    row("", "A: " + an.split()[-1], "B: " + bn.split()[-1])
    row("Odds (decimal)", f"{oa:.2f}", f"{ob:.2f}")
    row("Odds (American)", american(oa), american(ob))
    row("Implied by price", f"{res['implied_a']:.1%}", f"{res['implied_b']:.1%}")
    row("Market, vig removed", f"{res['market_a']:.1%}", f"{1 - res['market_a']:.1%}")
    row("Model (log. regression)", f"{res['p_lr']:.1%}", f"{1 - res['p_lr']:.1%}")
    row("Model (XGBoost)", f"{res['p_xgb']:.1%}", f"{1 - res['p_xgb']:.1%}")
    row("Edge (model − price)", f"{res['edge_a']:+.1%}", f"{res['edge_b']:+.1%}")
    print(f"\n  Bookmaker margin: {res['book_margin']:.1%}   Margin required to bet: {args.margin:.0%}")
    if res["side"]:
        print(f"\n  >>> BET {res['side']}: {res['pick']} @ {res['bet_odds']:.2f} ({american(res['bet_odds'])})")
        print(f"      expected value {res['ev']:+.1%} per unit | flat: 1 unit | ¼-Kelly: {res['kelly']:.1%} of bankroll")
    else:
        print("\n  >>> NO BET (no side beats the price by the margin)")
    for line in res["why"]:
        print(f"\n  {line}" if line is res["why"][0] else f"  {line}")
    print("\n  Warnings:")
    for s_ in res["warnings"]:
        print(f"   - {s_}")
    if not args.no_log:
        log_prediction(res)
        print(f"\n  Logged to {LOG.relative_to(ROOT)} (fill in result = A or B after the match)")
    print()


def analyse(state, lr, xg, a, b, surface: str, level: str, rnd: str, best_of: int, date: str,
            oa: float, ob: float, margin: float) -> dict:
    """Everything the CLI and the web app show, for one match. a, b = rows of the Elo table."""
    X = feature_row(a, b, surface, level, rnd, best_of, date, state)
    p_lr = float(T.predict_lr(lr, X)[0])
    p_xgb = float(T.predict_xgb(xg, X)[0])
    ia, ib = 1 / oa, 1 / ob
    nva = ia / (ia + ib)
    edge_a, edge_b = p_lr - ia, (1 - p_lr) - ib
    side = pick = p = o = None
    if edge_a > margin and edge_a >= edge_b:
        side, pick, p, o = "A", a["name"], p_lr, oa
    elif edge_b > margin:
        side, pick, p, o = "B", b["name"], 1 - p_lr, ob
    x = X.iloc[0]
    why = [f"Why: Elo blend {x.A_blend:.0f} vs {x.B_blend:.0f} | serve won {x.A_serve:.1%} vs {x.B_serve:.1%} | "
           f"return won {x.A_return:.1%} vs {x.B_return:.1%}",
           f"     form last 10 {x.A_form10:.0%} vs {x.B_form10:.0%} | head-to-head {int(x.A_h2h_wins)}-{int(x.B_h2h_wins)} | "
           f"days since last match {x.A_days_since:.0f} vs {x.B_days_since:.0f}"]
    warn = []
    if ia + ib < 1:
        warn.append(f"These odds add up to {ia + ib:.1%} (< 100%): a typo, or prices from two different books. "
                    "One bookmaker's real prices always add up to more than 100%.")
    stale = (pd.Timestamp(date) - state["data_end"]).days
    if stale > 7:
        warn.append(f"Data ends {state['data_end']:%Y-%m-%d} ({stale} days before this match): recent results, "
                    "injuries and fatigue are missing.")
    for p_, s_ in ((a, "A"), (b, "B")):
        if p_.n < 40:
            warn.append(f"{p_['name']} has only {p_.n} matches in the data; the rating is uncertain.")
        if str(p_.pid).startswith("K"):
            warn.append(f"{p_['name']} appears only in the 2026 Kaggle data (no Challenger history).")
        if x[f"{s_}_days_since"] > 60:
            warn.append(f"{p_['name']} hasn't played for {x[f'{s_}_days_since']:.0f} days (injury? the price may know).")
    if abs(p_lr - nva) > 0.10:
        warn.append(f"Model and market disagree by {abs(p_lr - nva):.0%}. In the backtest, big disagreements "
                    "were usually the model's mistake.")
    warn.append("Backtest: at closing odds this rule LOST money (about -4% ROI). Paper-trade before risking anything.")
    return {"a_name": a["name"], "b_name": b["name"], "surface": surface, "level": level, "round": rnd,
            "best_of": best_of, "date": date, "odds_a": oa, "odds_b": ob, "implied_a": ia, "implied_b": ib,
            "market_a": nva, "book_margin": ia + ib - 1, "p_lr": p_lr, "p_xgb": p_xgb,
            "edge_a": edge_a, "edge_b": edge_b, "margin": margin, "side": side, "pick": pick, "bet_odds": o,
            "ev": (p * o - 1) if side else None,
            "kelly": min(KELLY_FRACTION * (p * o - 1) / (o - 1), KELLY_CAP) if side else None,
            "why": why, "warnings": warn, "features": x}


def log_prediction(res: dict) -> None:
    LOG.parent.mkdir(exist_ok=True)
    rec = pd.DataFrame([{
        "logged_at": dt.datetime.now().isoformat(timespec="seconds"), "match_date": res["date"],
        "player_a": res["a_name"], "player_b": res["b_name"], "surface": res["surface"], "level": res["level"],
        "round": res["round"], "odds_a": round(res["odds_a"], 3), "odds_b": round(res["odds_b"], 3),
        "p_model_a": round(res["p_lr"], 4), "p_xgb_a": round(res["p_xgb"], 4), "p_market_a": round(res["market_a"], 4),
        "edge_a": round(res["edge_a"], 4), "edge_b": round(res["edge_b"], 4), "margin": res["margin"],
        "decision": f"BET {res['side']}" if res["side"] else "NO BET",
        "bet_odds": round(res["bet_odds"], 3) if res["side"] else None, "result": ""}])
    rec.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def summarise_log(t: pd.DataFrame) -> dict:
    """Paper-trading scorecard, shared by --report and the web app."""
    s = t[t.result.isin(["A", "B"])].copy()
    out = {"logged": len(t), "settled": len(s)}
    if len(s) == 0:
        return out
    y = (s.result == "A").astype(float)
    ll = lambda q: float(-(y * np.log(q.clip(1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - q.clip(1e-6, 1 - 1e-6))).mean())
    out |= {"ll_model": ll(s.p_model_a), "ll_market": ll(s.p_market_a)}
    bets = s[s.decision.str.startswith("BET")]
    if len(bets):
        won = np.where(bets.decision == "BET A", bets.result == "A", bets.result == "B")
        pl = np.where(won, bets.bet_odds - 1, -1.0)
        out |= {"bets": len(bets), "win_rate": float(won.mean()), "profit": float(pl.sum()), "roi": float(pl.mean())}
    return out


def report() -> None:
    if not LOG.exists():
        raise SystemExit("No paper trades yet.")
    r = summarise_log(pd.read_csv(LOG))
    print(f"\n{r['logged']} predictions logged, {r['settled']} settled.")
    if r["settled"]:
        print(f"Log loss: model {r['ll_model']:.4f} vs market {r['ll_market']:.4f} (lower is better)")
    if r.get("bets"):
        print(f"Bets: {r['bets']}, won {r['win_rate']:.1%}, flat profit {r['profit']:+.2f}u, ROI {r['roi']:+.1%}")
    print()


if __name__ == "__main__":
    main()

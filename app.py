"""Tennis Edge: a local web app for the ATP prediction model.

Run:  .venv/bin/streamlit run app.py      (or double-click "Tennis Edge.command")
Uses the same analysis code as the CLI (src/predict.py), so results are identical.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from src import predict as P

st.set_page_config(page_title="Tennis Edge", page_icon="🎾", layout="wide")


@st.cache_resource(show_spinner="Loading model and player ratings…")
def load_all():
    state, lr, xg, elo = P.load()
    recent = elo[(elo.last_match >= state["data_end"] - pd.Timedelta(days=730)) & (elo.n >= 10)]
    recent = recent.sort_values("elo", ascending=False).reset_index(drop=True)
    return state, lr, xg, elo, recent


state, lr, xg, elo, players = load_all()
labels = [f"{r['name']}  ·  Elo {r.elo:.0f}" for _, r in players.iterrows()]
LEVEL_LABELS = {"Grand Slam": "G", "Masters 1000": "M", "ATP 250 / 500": "A", "ATP Finals": "F",
                "Davis Cup / team": "D", "Olympics": "O"}


def to_decimal(text: str, who: str) -> float:
    """Starts with + or - → American odds. Anything else → win % (e.g. 67 or 67%)."""
    t = text.strip().replace(" ", "")
    if not t:
        raise ValueError(f"enter the odds for {who}")
    if t[0] in "+-":
        try:
            return P.parse_odds(t)
        except ValueError:
            raise ValueError(f"'{text}' for {who} isn't valid American odds (e.g. -150 or +125)") from None
    try:
        pct = float(t.rstrip("%"))
    except ValueError:
        raise ValueError(f"'{text}' for {who} isn't a number. Use American odds (-150 / +125) "
                         f"or a win % (60)") from None
    if not 0 < pct < 100:
        raise ValueError(f"'{text}' for {who} isn't a valid win % (must be between 0 and 100). "
                         f"If it's American odds, add the + or - sign")
    return 100 / pct


st.title("🎾 Tennis Edge")
st.caption(f"ATP win probabilities vs the betting price · player data through "
           f"{state['data_end']:%d %b %Y} · this is a learning project, not betting advice")

tab_pred, tab_log, tab_rank = st.tabs(["Analyse a match", "Paper trades", "Ratings"])

# ---------------------------------------------------------------------------- analyse
with tab_pred:
    c1, c2 = st.columns(2)
    with c1:
        ia = st.selectbox("Player A", range(len(labels)), format_func=lambda i: labels[i], index=None,
                          placeholder="Type a name…")
    with c2:
        ib = st.selectbox("Player B", range(len(labels)), format_func=lambda i: labels[i], index=None,
                          placeholder="Type a name…")

    help_odds = "With a + or - sign it's read as American odds (-150, +125). Without a sign it's read as a win % (60 or 60%)."
    o1, o2 = st.columns(2)
    with o1:
        odds_a = st.text_input("Odds or win % for Player A", placeholder="-150  or  60", help=help_odds)
    with o2:
        odds_b = st.text_input("Odds or win % for Player B", placeholder="+125  or  44", help=help_odds)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        surface = st.selectbox("Surface", ["Hard", "Clay", "Grass"])
    with m2:
        level_label = st.selectbox("Tournament", list(LEVEL_LABELS), index=2)
        level = LEVEL_LABELS[level_label]
    with m3:
        rnd = st.selectbox("Round", ["R128", "R64", "R32", "R16", "QF", "SF", "F", "RR", "Q"], index=2)
    with m4:
        date = st.date_input("Match date", dt.date.today() + dt.timedelta(days=1))
    with st.expander("Advanced"):
        best_of = st.radio("Best of", [3, 5], index=1 if level == "G" else 0, horizontal=True)
        margin = st.slider("Edge required before it says BET", 0.02, 0.10, 0.04, 0.01, format="%.2f",
                           help="Model probability minus the price's implied probability. The backtest used 0.02–0.08.")

    if st.button("Analyse", type="primary", width="stretch"):
        try:
            if ia is None or ib is None:
                raise ValueError("pick both players")
            if ia == ib:
                raise ValueError("pick two different players")
            oa, ob = to_decimal(odds_a, "Player A"), to_decimal(odds_b, "Player B")
            a, b = players.iloc[ia], players.iloc[ib]
            st.session_state.res = P.analyse(state, lr, xg, a, b, surface, level, rnd, best_of,
                                             date.isoformat(), oa, ob, margin)
            st.session_state.logged = False
        except (ValueError, KeyError) as e:
            st.session_state.pop("res", None)
            st.error(f"Can't analyse: {e}")

    res = st.session_state.get("res")
    if res:
        st.divider()
        st.subheader(f"{res['a_name']} vs {res['b_name']}")
        st.caption(f"{res['surface']} · {level_label} · {res['round']} · best of {res['best_of']} · {res['date']}")
        if res["side"]:
            st.success(f"**BET {res['side']}: {res['pick']} @ {res['bet_odds']:.2f} ({P.american(res['bet_odds'])})**  \n"
                       f"Edge {max(res['edge_a'], res['edge_b']):+.1%} · expected value {res['ev']:+.1%} per unit · "
                       f"flat 1 unit or ¼-Kelly {res['kelly']:.1%} of bankroll")
        else:
            st.info(f"**NO BET.** Neither side beats the price by {res['margin']:.0%}.")

        an, bn = res["a_name"], res["b_name"]
        table = pd.DataFrame({
            an: [f"{res['odds_a']:.2f}  ({P.american(res['odds_a'])})", f"{res['implied_a']:.1%}",
                 f"{res['market_a']:.1%}", f"{res['p_lr']:.1%}", f"{res['p_xgb']:.1%}", f"{res['edge_a']:+.1%}"],
            bn: [f"{res['odds_b']:.2f}  ({P.american(res['odds_b'])})", f"{res['implied_b']:.1%}",
                 f"{1 - res['market_a']:.1%}", f"{1 - res['p_lr']:.1%}", f"{1 - res['p_xgb']:.1%}", f"{res['edge_b']:+.1%}"],
        }, index=["Odds", "Implied by the price", "Market (vig removed)", "Model (logistic regression)",
                  "Model (XGBoost)", "Edge = model − price"])
        st.table(table)
        st.caption(f"Bookmaker margin {res['book_margin']:.1%}. The decision uses the logistic regression model "
                   f"(the best on validation). Edge is measured against the price incl. margin, because that's what pays.")

        x = res["features"]
        why = pd.DataFrame({
            an: [f"{x.A_blend:.0f}", f"{x.A_serve:.1%}", f"{x.A_return:.1%}", f"{x.A_form10:.0%}",
                 f"{x.A_m7:.0f} / {x.A_sets7:.0f}", f"{x.A_days_since:.0f}", f"{x.A_age:.1f}"],
            bn: [f"{x.B_blend:.0f}", f"{x.B_serve:.1%}", f"{x.B_return:.1%}", f"{x.B_form10:.0%}",
                 f"{x.B_m7:.0f} / {x.B_sets7:.0f}", f"{x.B_days_since:.0f}", f"{x.B_age:.1f}"],
        }, index=["Elo (surface blend)", "Serve points won (12 mo)", "Return points won (12 mo)",
                  "Form, last 10 (smoothed)", "Matches / sets, last 7 days", "Days since last match", "Age"])
        with st.expander(f"Why? Key numbers · head-to-head {int(x.A_h2h_wins)}–{int(x.B_h2h_wins)}", expanded=True):
            st.table(why)
        for w in res["warnings"]:
            st.warning(w)

        if st.session_state.get("logged"):
            st.caption("✅ Saved to your paper-trading log. Set the result in the Paper trades tab after the match.")
        elif st.button("Save to paper-trading log"):
            P.log_prediction(res)
            st.session_state.logged = True
            st.rerun()

# ---------------------------------------------------------------------------- paper trades
with tab_log:
    if not P.LOG.exists():
        st.info("No predictions saved yet. Analyse a match and click **Save to paper-trading log**.")
    else:
        log = pd.read_csv(P.LOG, dtype={"result": str}).fillna({"result": ""})
        s = P.summarise_log(log)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Predictions saved", s["logged"])
        k2.metric("With a result", s["settled"])
        if s["settled"]:
            k3.metric("Log loss: model vs market", f"{s['ll_model']:.3f} vs {s['ll_market']:.3f}",
                      help="Lower is better. The model needs to beat the market here to have a real edge.")
        if s.get("bets"):
            k4.metric("Flagged bets: profit (flat 1u)", f"{s['profit']:+.2f}u",
                      f"ROI {s['roi']:+.1%} over {s['bets']} bets", delta_color="normal")
        st.caption("After each match, set **result** to A (Player A won) or B (Player B won), then click Save.")
        view = log[["match_date", "player_a", "player_b", "surface", "odds_a", "odds_b",
                    "p_model_a", "p_market_a", "decision", "result"]].copy()
        edited = st.data_editor(
            view, hide_index=True, width="stretch", disabled=[c for c in view.columns if c != "result"],
            column_config={
                "match_date": "Date", "player_a": "Player A", "player_b": "Player B", "surface": "Surface",
                "odds_a": st.column_config.NumberColumn("Odds A", format="%.2f"),
                "odds_b": st.column_config.NumberColumn("Odds B", format="%.2f"),
                "p_model_a": st.column_config.NumberColumn("Model P(A)", format="percent"),
                "p_market_a": st.column_config.NumberColumn("Market P(A)", format="percent"),
                "decision": "Decision",
                "result": st.column_config.SelectboxColumn("Result (who won)", options=["", "A", "B"]),
            })
        if st.button("Save results", type="primary"):
            log["result"] = edited["result"].values
            log.to_csv(P.LOG, index=False)
            st.success("Saved.")
            st.rerun()

# ---------------------------------------------------------------------------- ratings
with tab_rank:
    surf = st.radio("Surface", ["Overall", "Hard", "Clay", "Grass"], horizontal=True)
    col = "elo" if surf == "Overall" else f"elo_{surf.lower()}"
    active = players[players.last_match >= state["data_end"] - pd.Timedelta(days=365)]
    top = active.sort_values(col, ascending=False).head(30)
    st.dataframe(pd.DataFrame({"#": range(1, len(top) + 1), "Player": top["name"].values,
                               "Elo": top[col].round(0).astype(int).values,
                               "Matches": top["n"].values,
                               "Last match": pd.to_datetime(top.last_match).dt.strftime("%d %b %Y").values}),
                 hide_index=True, width="stretch")
    st.caption("Players with a match in the last 12 months of the data. Elo uses tour-level, Challenger and qualifying "
               "matches; only the gaps between ratings matter.")

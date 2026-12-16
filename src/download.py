"""Phase 1: download raw data.

Sources
-------
1. Jeff Sackmann's tennis_atp repo  -> data/raw/sackmann/atp_matches_YYYY.csv
   (match results + serve stats + rankings; one row per match)
2. tennis-data.co.uk ATP files       -> data/raw/tennis_data/YYYY.xls(x)
   (match results + bookmaker odds, incl. Pinnacle PSW/PSL and AvgW/AvgL)

Files that already exist are skipped unless --force is given, so the
script is safe to re-run. The current season is always re-downloaded
because it keeps growing.

Usage:  python -m src.download [--start 2010] [--end 2026] [--force]
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
# Jeff Sackmann's original repo (JeffSackmann/tennis_atp) is no longer public as of
# Nov 2026. A mirror keeps his full commit history; we pin to HIS last commit
# (6 May 2026) so we get exactly his files and nothing the mirror owner added.
SACKMANN_COMMIT = "2c40e40c0f3ac51cc11eabe6c7c25932234e83e0"
SACKMANN_URL = ("https://raw.githubusercontent.com/zvonimir-rezo/tennis_atp/"
                + SACKMANN_COMMIT + "/atp_matches_{y}.csv")
# Challenger + tour-qualifying matches (same pinned commit). Used ONLY to keep Elo
# ratings fresh for players who spend time below tour level; never predicted.
SACKMANN_CHALL_URL = SACKMANN_URL.replace("atp_matches_{y}", "atp_matches_qual_chall_{y}")
# tennis-data switched from .xls to .xlsx in 2013
TD_URL = "http://www.tennis-data.co.uk/{y}/{y}.{ext}"

# tennis-data.co.uk blocks our network (HTTP 403 even in a browser, Nov 2026).
# Fallback: a GitHub repo holding the original, unrenamed tennis-data files for
# 2010-2025 (2025 is a partial season). Pinned to a fixed commit. Phase 2 checks
# every row against Sackmann's results, which would expose edited data.
TD_MIRROR_COMMIT = "535a0918a3e61405425581450c59a3b11e18f7e6"
TD_MIRROR_URL = ("https://raw.githubusercontent.com/aurelien-gentile/atp-match-prediction/"
                 + TD_MIRROR_COMMIT + "/data/{y}.{ext}")

WARMUP_START = 2000

HEADERS = {"User-Agent": "tennis-prediction-learning-project/0.1"}


def fetch(url: str, dest: Path, force: bool) -> str:
    if dest.exists() and not force:
        return "cached"
    r = requests.get(url, headers=HEADERS, timeout=60)
    if r.status_code != 200 or len(r.content) < 1000 or r.content[:15].lower().startswith(b"<!doctype html"):
        return "cached (refresh blocked)" if dest.exists() else f"missing (HTTP {r.status_code})"
    dest.write_bytes(r.content)
    return f"ok ({len(r.content) / 1e6:.1f} MB)"


def main() -> None:
    this_year = dt.date.today().year
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2010)
    ap.add_argument("--end", type=int, default=this_year)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    (RAW / "sackmann").mkdir(parents=True, exist_ok=True)
    (RAW / "tennis_data").mkdir(parents=True, exist_ok=True)

    # Elo warm-up: Sackmann 2000-2009 lets ratings settle before 2010, the first year
    # we model. These years are used ONLY to warm up Elo, never for training.
    for y in range(WARMUP_START, args.start):
        s = fetch(SACKMANN_URL.format(y=y), RAW / "sackmann" / f"atp_matches_{y}.csv", args.force)
        print(f"{y}:  sackmann {s:<22} (Elo warm-up only)")

    (RAW / "sackmann_chall").mkdir(parents=True, exist_ok=True)
    for y in range(WARMUP_START, args.end + 1):
        c = fetch(SACKMANN_CHALL_URL.format(y=y), RAW / "sackmann_chall" / f"atp_matches_qual_chall_{y}.csv", args.force)
        print(f"{y}:  challenger/qualifying {c}")

    missing_td: list[str] = []
    for y in range(args.start, args.end + 1):
        force = args.force or y == this_year
        # Sackmann files are pinned to a fixed commit, so they never need re-fetching.
        s = fetch(SACKMANN_URL.format(y=y), RAW / "sackmann" / f"atp_matches_{y}.csv", args.force)
        ext = "xls" if y <= 2012 else "xlsx"
        dest = RAW / "tennis_data" / f"{y}.{ext}"
        t = fetch(TD_URL.format(y=y, ext=ext), dest, force)
        if not t.startswith(("ok", "cached")):
            m = fetch(TD_MIRROR_URL.format(y=y, ext=ext), dest, args.force)
            if m.startswith(("ok", "cached")):
                t = m + " [GitHub mirror]"
        print(f"{y}:  sackmann {s:<22} tennis-data {t}")
        if not t.startswith(("ok", "cached")):
            missing_td.append(f"{y}.{ext}")

    if missing_td:
        print(
            "\ntennis-data.co.uk blocks scripted downloads (Cloudflare bot check)."
            "\nDownload these in your browser from http://www.tennis-data.co.uk/alldata.php"
            "\n(ATP section, one file per year) and save them, unrenamed, into"
            f"\n  {RAW / 'tennis_data'}\n  -> " + ", ".join(missing_td)
            + "\nThen re-run this script to confirm they are all found."
        )


if __name__ == "__main__":
    main()

"""Player-name helpers shared by the matching step.

Two name formats meet here:
  Sackmann:              "Pablo Llamas Ruiz", "Chun Hsin Tseng", "Felix Auger Aliassime"
  tennis-data / Kaggle:  "Llamas Ruiz P.",    "Tseng C. H.",     "Auger-Aliassime F."

We reduce both to a key (surname without spaces, first initial), e.g. ("llamasruiz", "p").
A Sackmann full name doesn't say where the first name ends and the surname
starts, so we generate a key for every possible split. "Pablo Llamas Ruiz"
gives ("llamasruiz","p") and ("ruiz","p"). Only a match on both players and
the date decides which one is right.
"""
from __future__ import annotations

import re
import unicodedata

_INITIAL = re.compile(r"^([A-Za-z]{1,2}\.)+$")  # "P.", "Zh.", "J.P."


def norm(s: str) -> str:
    """ASCII, lower-case, hyphens/apostrophes -> spaces, single spaces."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[-'`.]", " ", s)
    s = re.sub(r"[^a-z ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def abbrev_key(name: str) -> tuple[str, str]:
    """'Llamas Ruiz P.' -> ('llamasruiz', 'p');  'Tseng C. H.' -> ('tseng', 'c')."""
    toks = str(name).strip().split()
    surname = [t for t in toks if not _INITIAL.match(t)]
    initials = [t for t in toks if _INITIAL.match(t)]
    first = initials[0][0].lower() if initials else ""
    # Some rows have no dot, e.g. "Ramos-Vinolas A" -> treat a trailing 1-letter token as initial
    if not initials and len(surname) > 1 and len(surname[-1]) == 1:
        first = surname[-1].lower()
        surname = surname[:-1]
    return _squash(" ".join(surname)), first


def _squash(s: str) -> str:
    """Key form of a surname: spaces removed, so 'O Connell' == 'Oconnell', 'Del Bonis' == 'Delbonis'."""
    return norm(s).replace(" ", "")


def full_name_keys(name: str) -> set[tuple[str, str]]:
    """'Pablo Llamas Ruiz' -> {('llamasruiz','p'), ('ruiz','p')}."""
    toks = norm(name).split()
    keys = set()
    for k in range(1, len(toks)):
        keys.add(("".join(toks[k:]), toks[0][0]))
    return keys


def surname_tokens(name: str, abbreviated: bool) -> set[str]:
    """Surname tokens (2+ letters, so 'Bu' counts) for the fuzzy fallback."""
    if abbreviated:
        toks = norm(" ".join(t for t in str(name).split() if not _INITIAL.match(t))).split()
    else:
        toks = norm(name).split()[1:]
    return {t for t in toks if len(t) >= 2}

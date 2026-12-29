"""THE TEACHING GRID, AS DATA — `bench/CHANNELS.md`'s matrix, read by the bench, for the arena.

    python bench/scripts/teaching_grid.py OUT.json

The matrix is written BY HAND in `CHANNELS.md` (its cells carry judgement), and guarded by
`channels_are_declared.rs`. This script only READS it, between the same `MATRIX:BEGIN` and
`MATRIX:END` markers the guard reads, and refuses a row it cannot parse: the arena's
four-colour grid is then the bench's own words, never a copy typed into a page.

What it writes, per row and per colour: the cell's text as written, the measured status, and
the counts it states — `helped x/y` (y = the occasions where the witness lost), `innocuity
x/y` (the witness already won and was never destroyed), every `hurt x/y`. Then the GRID: for
each channel family taught by Risen Learning (the scripted rows are the negative control, not Risen Learning) and
each colour, the row whose `helped` count is highest. A family with no help on a colour says so.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "bench" / "CHANNELS.md"

COLOURS = [
    {"id": "red", "seat": "D", "name_fr": "l'optimiste", "learner": "Q-learning"},
    {"id": "blue", "seat": "C", "name_fr": "le fidèle", "learner": "SARSA"},
    {"id": "yellow", "seat": "I", "name_fr": "le mémorieux", "learner": "Monte-Carlo"},
    {"id": "green", "seat": "S", "name_fr": "la trace", "learner": "SARSA(λ)"},
]
# Risen Learning's rows per channel family. `*-script` rows are the scripted demonstrator: the
# negative control (measured inert), never Risen Learning's teaching.
FAMILIES = {
    "call": ["call-risen-learning", "call-aimer"],
    "lesson": ["lesson"],
    "difference": ["diff-risen-learning", "diff-aimer", "diff-lesson"],
    "shown": ["shown-risen-learning", "shown-aimer"],
}
STATUS = {"✅": "measured", "⛔": "refuted", "⭕": "inert", "⚠️": "degraded", "⚖️": "refused_single_arm",
          "🚫": "unreachable", "⏳": "hypothesis", "○": "not_depositable", "—": "out_of_scope"}

FRACTION = r"`?\*{0,2}`?(\d+)/(\d+)`?"


def parse_cell(text):
    t = text.strip()
    status = next((v for k, v in STATUS.items() if t.startswith(k)), None)
    if status is None:
        raise ValueError(f"no status mark at the head of the cell: {t!r}")
    hurt = [{"x": int(a), "of": int(b)} for a, b in re.findall(r"hurt\s*" + FRACTION, t)]
    innocuity = re.search(r"harmless\s*" + FRACTION, t)
    helped = re.search(r"helped\s*" + FRACTION, t)
    if not helped and status in ("measured", "refuted") and not innocuity:
        # a bare first fraction, not a hurt one: `✅ `2/5`` = helped 2 of 5, `⛔ `0/5`` = 0 of 5
        plain = t.replace("**", "")
        first = re.search(r"^[^`]*`(\d+)/(\d+)`", plain)
        if first and "hurt" not in plain[: first.start(1)]:
            helped = first
    return {
        "text": t,
        "status": status,
        "helped": {"x": int(helped.group(1)), "of": int(helped.group(2))} if helped else None,
        "innocuity": {"x": int(innocuity.group(1)), "of": int(innocuity.group(2))} if innocuity else None,
        "hurt": hurt,
    }


def read_matrix():
    text = SOURCE.read_text(encoding="utf-8")
    try:
        body = text.split("MATRIX:BEGIN", 1)[1].split("MATRIX:END", 1)[0]
    except IndexError:
        sys.exit("REFUSED: bench/CHANNELS.md lost its MATRIX:BEGIN / MATRIX:END markers")
    rows = {}
    for line in body.splitlines():
        m = re.match(r"^\| `([a-z-]+)` \|(.*)\|\s*$", line)
        if not m:
            continue
        cells = [c for c in m.group(2).split("|")]
        if len(cells) != len(COLOURS):
            sys.exit(f"REFUSED: row `{m.group(1)}` has {len(cells)} cells, not {len(COLOURS)}")
        try:
            rows[m.group(1)] = [parse_cell(c) for c in cells]
        except ValueError as e:
            sys.exit(f"REFUSED: row `{m.group(1)}`: {e}")
    return rows


def grid(rows):
    out = []
    for family, slugs in FAMILIES.items():
        for i, colour in enumerate(COLOURS):
            best = None
            for slug in slugs:
                if slug not in rows:
                    sys.exit(f"REFUSED: CHANNELS.md has no row `{slug}` for the family `{family}`")
                cell = rows[slug][i]
                h = cell["helped"]
                if h and h["x"] > 0 and (best is None or h["x"] > best[1]["helped"]["x"]):
                    best = (slug, cell)
            if best:
                out.append({"channel": family, "colour": colour["id"], "row": best[0], "helped": best[1]["helped"],
                            "innocuity": best[1]["innocuity"], "text": best[1]["text"]})
            else:
                inn = next(((s, rows[s][i]) for s in slugs if rows[s][i]["innocuity"]), None)
                out.append({"channel": family, "colour": colour["id"], "row": inn[0] if inn else None, "helped": None,
                            "innocuity": inn[1]["innocuity"] if inn else None, "text": inn[1]["text"] if inn else None})
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rows = read_matrix()
    data = {"source": "bench/CHANNELS.md", "colours": COLOURS, "channels": list(FAMILIES), "rows": rows, "grid": grid(rows)}
    Path(sys.argv[1]).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lit = sum(1 for g in data["grid"] if g["helped"])
    print(f"teaching grid: {len(rows)} rows read, {lit} of {len(data['grid'])} cells helped")  # ASCII on purpose


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render the published matrix as a static page, from the COMMITTED readings only.

🔑 **The CI measures nothing.** This script reads `.json` files that are already in
git and lays them out. It cannot produce a figure the repository does not already
carry: *a surface that measures can diverge
from the matrix it claims to show; a surface that only formats cannot.*

⛔ **It refuses a campaign with holes rather than filling them.** Same rule as the
marl-eval exporter: a missing arm is named, never averaged over. A page that
silently rendered 118 of 125 arms would look exactly like a page that rendered all
of them.

Usage:
    python bench/scripts/build_site.py bench/results/D1_v1 site/index.html
"""

import json
import sys
from pathlib import Path

CELLS = [
    ("Near+Clear", "C1"),
    ("Far+Clear", "C2"),
    ("Near+Forest", "C3"),
    ("Far+Forest", "C4"),
    ("Far+Long", "C5"),
]
# EXT names an adapter. Identify a particular executable from its agent metadata.
SEATS = [
    ("Q", "Q-learning", "One-step control"),
    ("SARSA", "SARSA", "On-policy control"),
    ("MC", "Monte-Carlo", "Episode returns"),
    ("BC", "Behavioural cloning", "Imitation only"),
    ("MAPPO", "Neural BC + brief PPO", "1 or 6 PPO update cycles"),
    ("SARSA(λ)", "SARSA(λ)", "Eligibility traces"),
    ("AC", "Actor-critic", "Tabular"),
    ("EXT", "External", "Submitted process"),
    ("Risen Learning", "Risen Learning", "Dedicated model"),
]


def load(directory: Path):
    """Read every arm, and REFUSE a non-rectangular campaign by naming each gap."""
    manifest_path = directory / "MANIFEST.json"
    if not manifest_path.exists():
        sys.exit(
            f"REFUSED: {directory} carries no MANIFEST.json.\n"
            "   A directory without a manifest has no provenance, and a page built\n"
            "   from it would publish figures nobody can attribute. Refused."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seeds = manifest["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        sys.exit("REFUSED: missing or duplicate training seeds")

    arms, missing = {}, []
    for path in directory.glob("*.json"):
        # `MANIFEST.json` is the campaign's, `AGENT.json` the submitted seat's —
        # neither is an arm. Naming them here keeps the loader from crashing on
        # the very provenance the archive is required to carry.
        # `AGENT-<campaign>.json` too: the frozen agent's fingerprint, copied beside the
        # manifest by the campaign (ETAT 21/10) — provenance, not an arm.
        if path.name in ("MANIFEST.json", "AGENT.json") or path.name.startswith("AGENT-"):
            continue
        arm = json.loads(path.read_text(encoding="utf-8"))
        key = (arm["model"], arm["cell"], arm["seed"])
        if key[1] not in {cell for cell, _ in CELLS} or key[2] not in seeds:
            sys.exit(f"REFUSED: unexpected trial {key}")
        if key in arms:
            sys.exit(f"REFUSED: duplicate trial {key}")
        arms[key] = arm

    for field in ("semantics", "bench_version", "backend"):
        if len({a.get(field) for a in arms.values()}) > 1:
            sys.exit(f"REFUSED: mixed {field} values")
    if any(a.get("diagnostic") for a in arms.values()):
        sys.exit("REFUSED: diagnostic trials are outside the comparison")

    occupied = {m for (m, _, _) in arms}
    unknown = occupied - {model for model, _, _ in SEATS}
    if unknown:
        sys.exit(f"REFUSED: unknown models {sorted(unknown)}")
    labels = {"q": "Q", "baseline": "Q", "sarsa": "SARSA", "mc": "MC", "mappo": "MAPPO",
              "bc": "BC", "external": "EXT", "sarsa-lambda": "SARSA(λ)", "actor-critic": "AC",
              "ac": "AC", "risen-learning": "Risen Learning"}
    declared = {labels.get(slug, slug) for slug in manifest.get("models", [])}
    if declared and occupied - declared:
        sys.exit(f"REFUSED: undeclared models {sorted(occupied - declared)}")
    for slug in manifest.get("models", []):
        if labels.get(slug, slug) not in occupied:
            sys.exit(f"REFUSED: missing declared model {slug}")
    for model, _, _ in SEATS:
        if model not in occupied:
            continue
        for cell, _ in CELLS:
            for seed in seeds:
                if (model, cell, seed) not in arms:
                    missing.append(f"{model} x {cell} x {seed}")

    if missing:
        shown = "\n".join(f"     {m}" for m in missing[:12])
        more = f"\n     … and {len(missing) - 12} more" if len(missing) > 12 else ""
        sys.exit(
            f"REFUSED: {directory} is not rectangular: {len(missing)} arms missing.\n"
            f"{shown}{more}\n"
            "   The page is NOT built. A hole rendered as a blank cell reads like a\n"
            "   measured zero, and this is exactly the confusion the matrix's dash\n"
            "   exists to prevent."
        )
    return manifest, seeds, arms


def cell_stats(arms, model, cell, seeds):
    wins = sum(1 for s in seeds if arms[(model, cell, s)]["win"])
    relayed = sum(arms[(model, cell, s)]["far_relayed"] for s in seeds)
    reach = sum(arms[(model, cell, s)]["reach_far"] for s in seeds)
    return wins, (100.0 * relayed / reach if reach else 0.0)


def render(directory: Path, out: Path, json_out: Path | None = None):
    manifest, seeds, arms = load(directory)
    majority = (len(seeds) + 1) // 2
    commit = manifest.get("commit") or manifest.get("stamp") or "unknown"

    rows, econ = [], []
    data_rows = []
    occupied = {m for (m, _, _) in arms}
    for model, name, nick in SEATS:
        if model not in occupied:
            continue
        cells_won = 0
        verdicts, rates, won_cells = [], [], []
        for cell, short in CELLS:
            wins, rate = cell_stats(arms, model, cell, seeds)
            won = wins >= majority
            cells_won += won
            won_cells.append(won)
            verdicts.append(
                f'<td class="{"w" if won else "l"}">{"✅" if won else "❌"} {wins}/{len(seeds)}</td>'
            )
            rates.append(f"<td>{rate:.1f} %</td>")
        # "one village, one win": where every seed of a cell gave the SAME outcome
        # (C1·C2 for Risen Learning: the seed does not change the world and the engine is deterministic),
        # five wins are one measurement, never "5/5". The bench says so as data; the page only
        # picks its words from it.
        same = [len({(arms[(model, c, s)]["near"], arms[(model, c, s)]["far"],
                      arms[(model, c, s)]["far_relayed"], arms[(model, c, s)]["win"]) for s in seeds}) == 1
                for c, _ in CELLS]
        # 25/10 — `won` per cell: the MAJORITY is the bench's (one site), so the page reads
        # the verdict and never compares a count to a threshold itself.
        data_rows.append({"model": model if model == "MAPPO" else name, "label": name, "cells": [cell_stats(arms, model, c, seeds)[0] for c, _ in CELLS], "cells_won": cells_won,
                          "won": won_cells, "same_outcome": same})
        rows.append(
            f"<tr><th>{name}<span>{nick}</span></th>{''.join(verdicts)}"
            f"<td class='tot'>{cells_won}/{len(CELLS)}</td></tr>"
        )
        econ.append(f"<tr><th>{name}</th>{''.join(rates)}</tr>")

    head = "".join(f"<th>{s}<span>{c}</span></th>" for c, s in CELLS)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        PAGE.format(
            head=head,
            rows="\n".join(rows),
            econ="\n".join(econ),
            econ_head="".join(f"<th>{s}</th>" for _, s in CELLS),
            n_arms=len(arms),
            seeds=" · ".join(str(s) for s in seeds),
            n_seeds_txt=len(seeds),
            majority=majority,
            commit=commit,
            binary_sha=manifest.get("binary_sha", "unrecorded"),
            tree={True: "DIRTY", False: "CLEAN"}.get(manifest.get("dirty_tree"), "UNKNOWN"),
            sittings=1 + len(manifest.get("resumes", [])),
            directory=directory.name,
        ),
        encoding="utf-8",
    )
    # ⚠️ ASCII on purpose. The Windows console defaults to cp1252 and dies on an
    # emoji — a generator that crashes AFTER writing its output leaves a correct
    # page behind a non-zero exit code, which is how a green CI turns red for a
    # reason that has nothing to do with the figures.
    # THE SAME FIGURES, AS DATA — for the arena's page. Written by the
    # SAME loader that refused any hole, from the SAME arms: the arena vendors this file and
    # never recomputes a win. A second surface that read the arms itself would be a second
    # place where the matrix could differ.
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps({
            "cells": [short for _, short in CELLS],
            "seeds": seeds,
            "majority": majority,
            "rows": data_rows,
            "stamp": f"{directory.name} - commit {commit} - binary {manifest.get('binary_sha', '-')} - {len(arms)} arms",
        }, indent=2) + "\n", encoding="utf-8")
    print(f"OK  {out} - {len(arms)} arms.")


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>Gatherelay — the cooperation matrix</title>
<style>
  :root {{ color-scheme: light dark; --fg:#111; --bg:#fff; --mut:#666; --line:#ddd; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --fg:#e8e8e8; --bg:#141414; --mut:#999; --line:#333; }}
  }}
  body {{ background:var(--bg); color:var(--fg); font:16px/1.5 system-ui, sans-serif;
         max-width:60rem; margin:3rem auto; padding:0 1rem; }}
  table {{ border-collapse:collapse; width:100%; margin:1rem 0 2rem; }}
  th, td {{ padding:.5rem .6rem; border-bottom:1px solid var(--line); text-align:center; }}
  th:first-child, tbody th {{ text-align:left; }}
  tbody th span {{ display:block; font-weight:400; font-size:.8em; color:var(--mut);
                   font-style:italic; }}
  thead th span {{ display:block; font-weight:400; font-size:.8em; color:var(--mut); }}
  .tot {{ font-weight:700; }}
  .empty th, .e {{ color:var(--mut); }}
  pre {{ background:color-mix(in srgb, var(--fg) 6%, transparent); padding:1rem;
         overflow-x:auto; font-size:.85em; border-radius:4px; }}
  .warn {{ border-left:3px solid #c60; padding-left:1rem; }}
</style>

<h1>Gatherelay — the cooperation matrix</h1>
<p>A trial needs near fruit and a relayed far delivery across its exam episodes. The neural baseline uses one PPO update cycle on C1–C2 and six on C3–C5.
A cell is won by a majority of {majority} of {n_seeds_txt} seeds.</p>

<h2>Result</h2>
<table><thead><tr><th>Model</th>{head}<th>cells</th></tr></thead>
<tbody>{rows}</tbody></table>

<p class="warn"><strong>Read the <code>cells</code> column last, and never as a ranking.</strong>
The column counts cells won; it does not rank models.</p>

<h2>Relay share — <code>far_relayed</code> over <code>reach_far</code></h2>
<p>A cell is won on a boolean, and the boolean hides the amount. Two models can tie at
5/5 and bank 10.8 % and 19.6 %.</p>
<table><thead><tr><th>Model</th>{econ_head}</tr></thead>
<tbody>{econ}</tbody></table>

<h2>Provenance</h2>
<pre>archive     {directory}
arms        {n_arms}
seeds       {seeds}          majority {majority}
commit      {commit}
binary_sha  {binary_sha}
tree        {tree}
sittings    {sittings}</pre>

<p><small>Generated from the committed readings. This page measures nothing: it lays out
<code>.json</code> files already in the repository, and refuses to build at all if the
campaign has a hole.</small></p>
"""

if __name__ == "__main__":
    json_out = None
    if "--json" in sys.argv:
        at = sys.argv.index("--json")
        json_out = Path(sys.argv[at + 1])
        del sys.argv[at:at + 2]
    if len(sys.argv) != 3:
        sys.exit("usage: build_site.py <measures-dir> <output.html>")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    render(src, dst, json_out)

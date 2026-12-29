# Teaching channels and seats

This grid records exploratory teaching interventions outside D1. It includes unsuccessful
interventions. The labels describe the original observations, without a complete per-run
archive for independent verification. The [grid reader](scripts/teaching_grid.py) uses the marked rows.

## Seats

| Seat | How it credits | Occupant |
|---|---|---|
| 🔴 **D** | the maximum of one step | Q-learning |
| 🔵 **C** | the lived value of one step | SARSA |
| 🟡 **I** | the whole episode | Monte-Carlo |
| 🟢 **S** | a fading trace | SARSA(λ) |

## Cell states

| State | Meaning |
|---|---|
| `✅ x/y` | measured: helped x times out of y occasions, where the witness failed |
| `hurt x/y` | measured: destroyed a winning witness x times out of y occasions |
| `harmless x/y` | measured: the witness already won and was never destroyed |
| `⏳` | a hypothesis, never run |
| `○ x/y` | run, but too few seeds for a verdict |
| `◆` | the cell was predicted as this channel's own seat |
| `⛔` | measured and refuted |
| `—` | out of scope, or the channel was never set up for this seat |
| `⭕` | inert: the channel delivers and nothing moves |
| `⚠️` | degraded, not destroyed |
| `⚖️` | the single arm refuses: the channel needs a model of transmission |

Marks in the margins:

| Mark | What it points to |
|---|---|
| `¤` | read on the call's own campaign: C2, five seeds, the witness paired at the lived budget |
| `†` | measured on the channel with both ways lumped: the count does not separate `diff-aimer` from `diff-lesson`, and the same figure stands on both rows — not a per-slug measurement |

## Channels

- `witness` — the control: no channel.
- `lesson` — the lesson made of recorded demonstrations.
- `shown-*` — a demonstrator's gestures shown to the pupil.
- `call-*` — the pupil calls the teacher on a row it does not know.
- `diff-*` — the Difference: a mark handed at the pupil's differential.
- `diff-lesson` — the Difference, with the lesson as its source.
- `call-manager` — an algorithmic manager teaches, then leaves before the exam.

Three demonstrators: `-script` is the hand-written, stateless tutor (the negative control); `-risen-learning` is
Risen Learning; `-aimer` is the **archive demonstrator**: a teacher replaying sealed acts (`*.aimer`) recorded by a
trained community — it can fall silent where the scripted tutor always proposes.

## Matrix

<!-- MATRIX:BEGIN -->

| Channel | 🔴 D | 🔵 C | 🟡 I | 🟢 S |
|---|---|---|---|---|
| `witness` | — | — | — | — |
| `lesson` | ✅ `3/5` · **hurt `5/5`** ◆ | ⛔ `0/5` | ⛔ `0/4` · hurt `1/1` | ⛔ `0/2` · hurt `5/5` |
| `shown-script` | ⭕ `0/5` | ⭕ `0/5` | ⭕ `0/5` | ⭕ `0/5` |
| `shown-risen-learning` | ⛔ `0/1` | ⛔ `0/1` | ⛔ `0/1` · **hurt `4/4`** | ⛔ **hurt `1/1`** |
| `shown-aimer` | ⛔ **hurt `5/5`** | ⛔ `0/5` | ⛔ `0/6` · **hurt `4/4`** ◆ | ⛔ `0/2` · **hurt `3/3`** |
| `call-script` | ⭕ `0/5` | ⭕ `0/5` | ⭕ `0/5` | ⭕ `0/5` |
| `call-risen-learning` | ✅ **`helped 1/1`** | ✅ **`helped 1/1`** | ⚠️ degraded, not destroyed | ✅ **harmless `1/1`** ◆ |
| `call-aimer` | ✅ harmless `5/5` ¤ | ✅ `2/5` ¤ | ✅ **`3/4`** · hurt `1/1` ¤ | ✅ **`helped 3/10`** · ⛔ **hurt `3/5`** at low budget · ⛔ hurt `1/5` at the published budget |
| `call-manager` | ⏳ | ⏳ | ⏳ | ⏳ ⏩ |
| `diff-script` | — | — | — | — |
| `diff-risen-learning` | ⚖️ | ⚖️ | ⚖️ | ⚖️ |
| `diff-aimer` | ✅ `1/3` † | ✅ `2/8` † ◆ | ✅ `2/6` † | ✅ **`helped 1/8`** · ⛔ **`hurt 2/7`** at low budget |
| `diff-lesson` | ✅ `1/3` † | ✅ `2/8` † | ✅ `2/6` † | ⛔ `π = 3.01e-11` |

<!-- MATRIX:END -->

## Channels no command reaches

<!-- UNREACHABLE:BEGIN -->

| Channel | Reason |
|---|---|
| `diff-script` | declared, but no command-line word reaches it |

<!-- UNREACHABLE:END -->

## What this matrix does not claim

It reports what was measured under this protocol. It says nothing about these channels outside this world.

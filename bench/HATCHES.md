# Hatches

Every `GATHER_*` switch the bench reads. `tests/hatches_are_declared.rs` compares this list with the code in both
directions. A switch that changes a figure belongs in a run's provenance.

## A - MEASUREMENT: these change a figure

| Variable | default | what it changes |
|---|---|---|
| `GATHER_DIFF_ASK_ALWAYS` | off | ask at EVERY decision, no longer only on a blank row |
| `GATHER_DIFF_DOSE` | off | Experimental differential dose. Earlier trials reduced successful transfers. |
| `GATHER_AC_ACTOR` | *(unset)* = softmax | Use greedy selection instead of softmax for actor-critic. The update still assumes softmax. |
| `GATHER_DIFF_EPISODE_GATE` | off | Reassess the gate each episode instead of each block. |
| `GATHER_DIFF_GATE_OPEN` | off | Start with the assistance gate open. |
| `GATHER_DIFF_NO_GAP_X` | off | Allow assistance even after successful harvesting. |
| `GATHER_CALL_NO_GAP_X` | off | Disable the call gate after successful far delivery. |
| `GATHER_DIFF_REGARD` | off | Bias action selection on previously unseen rows. |
| `GATHER_DIFF_SPACE` | off | Experimental proximity representation. |
| `GATHER_E1_CYCLES` | — | E1: the leapfrog's cycles |
| `GATHER_E1_EPOCHS_PER_SAMPLE` | — | E1: the BC epochs per sample |
| `GATHER_E1_PLAN` | scripted | `observable` changes the fixed-map departure timing in the neural demonstration. See [the ambiguity](../docs/RESEARCH.md#two-ticks-at-camp). |
| `GATHER_E1_TRACE` | — | E1: the trace |
| `GATHER_EXAM` | — | the exam's regime |
| `GATHER_GIT_HASH` | — | the commit's fingerprint, injected at build time |
| `GATHER_KEY_MODE` | — | the decision key |
| `GATHER_Q0` | `1.0` | Initial value for unseen state–action pairs. See the sensitivity note in the benchmark. |
| `GATHER_Q_KIND` | `baseline` | Select Watkins Q(λ) with `qlambda` in the Q arm. |
| `GATHER_Q_LAMBDA` | `0.5` | Trace decay for Watkins Q(λ). |
| `GATHER_SARSA_LAMBDA` | `0.9` | Trace decay for SARSA(λ). |
| `GATHER_REGARD_COURBE` | off | the Regard's curve |
| `GATHER_REL_KEYS` | per cell | relative against absolute keys |
| `GATHER_REWARD_MODE` | `extrinsic` | Reward selection for experimental teaching paths. |
| `GATHER_RISEN_EPISODES` | `100` | RL episodes after the demonstration |
| `GATHER_SEAL_EXAM` | off | seal the exam |
| `GATHER_SEEDS_DISTINCT` | off | Change how seeds initialise the random stream. |
| `GATHER_TAB_DEMOS` | — | the number of demonstrations |
| `GATHER_TAB_EPISODES` | — | Override the practice budget for tabular learners. |
| `GATHER_TAB_EPS` | — | the tabular learners' epsilon |
| `GATHER_TIE_BREAK` | `first` | the exam's tie-break (`first` returns `legal[0]`) |
| `GATHER_TRONCATURE` | off | the truncation |
| `GATHER_UNGOVERNED_FIRST` | off | Suppress assistance during the initial ungoverned phase. |
| `RISEN_LEARNING_REWARD_MODE` | `extrinsic` | engine alias of `GATHER_REWARD_MODE` |

## Infrastructure and diagnostics

| Variable | default | what it changes |
|---|---|---|
| `GATHER_RISEN_LEARNING_AGENT` | unset | Command for the external Risen Learning adapter. |
| `GATHER_BACKEND` | off | the compute back-end |
| `GATHER_LOG_LAYOUT` | off | layout log |
| `GATHER_PLAYTHROUGHS_RECORD` | off | playthrough recording |
| `GATHER_TIMING` | off | the bench's timers |
| `GATHER_DIAGNOSE_SILICON` | off | Enable hardware diagnostics. Exclude diagnostic readings from comparisons. |
| `GATHER_DUMP_BC_WEIGHTS` | off (a directory) | Write cloned actor weights to a directory. |

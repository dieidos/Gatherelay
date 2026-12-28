# Arena evidence and conflicts of interest

[Open benchmark](BENCHMARK.md#results) · [Archive history](REPRODUCIBILITY.md#archive-history)

**Disclosure.** The Gatherelay maintainers also develop Risen Learning. Its learner is private.
The [public SDK](https://github.com/dieidos/Risen-Learning) provides a shared Blackboard and
does not include that learner. The following measurements stay outside the open D1 comparison.

## The README film

The [animation](../README.md) shows steps 13–31 of the [recorded SARSA exam](https://risen-learning.com/d1/films/sarsa_C1_11.exam0.json)
on C1, seed 11, episode 0. The player interpolates positions between recorded steps.
The number on each dropped basket comes from the film’s `fruits` field. The first basket
delivers 77 fruit. The local C1 demo follows the scripted tutor and shows the full episode.

## Which results to cite

Use the [five-method D1 archive](BENCHMARK.md#campaign-d1) for the 125 trials.
The live arena may still show an earlier four-method comparison. Its private learner
and language-model demonstrations are outside D1.

## Earlier attempts

The private operator log records a C1 seed-11 integration attempt on 2026-08-15 with
zero far fruit. The adapter sent the next observation as both ends of a transition.
After correction, the log reports 7,700 far fruit. These are integration diagnostics.

The first external campaign stopped after 22 trials. C2 seeds 97, 123 and 777 were missing,
and the frozen binary was lost. The later 25-trial campaign used a different binary.
The two sets were kept separate. The earlier attempts are documented here from the log,
without independently inspectable public trial files.

## External campaign

The [manifest](../bench/results/risen_learning_v2/MANIFEST.json) records build `6a3ddd5`,
four concurrent trials, model `external` and cells C1–C5. The [agent metadata](../bench/results/risen_learning_v2/AGENT.json)
identifies the executable. The label `EXT` alone identifies the adapter, not its occupant.

All 25 archived trials passed. Reported relay shares relative to the horizon-free reference
were **100%, 48%, 29%, 17% and 15%** in C1–C5 order. These descriptive results cannot be
independently reproduced from the public code. Concurrency also precludes isolated timing claims.

For context, D1’s tabular clone recorded 43.6%, 40.6% and 31.5% on C3–C5,
and SARSA recorded 74.4% on C2. These exceed the corresponding external shares,
but the campaigns used different protocols and cannot establish superiority.

The measured source routes the external adapter through the tabular defaults. In cell order these
are 60/20, 300/20, 60/20, 300/100 and 300/100 demonstrations/practice episodes. The dedicated
internal learner branch had different settings. The records do not establish which environment
overrides were active. We therefore withdraw the earlier claims of C1R/C2R conditions and
3, 50 or 200 demonstrations for this archive.

The fixed-map records repeat the same totals across seeds. They do not establish five
independent tests of layout robustness. The [metering manifest](../bench/results/risen_learning_metering/C1-C4_300_2026-11-11/MANIFEST.json)
records a modified working tree and names only C1. It cannot certify provenance across four cells.
Some historical text fields display encoding damage. The archived bytes are preserved.

## Language-model games

C1R and C2R restrict camp visibility and randomise conflict resolution on otherwise fixed maps.
The arena describes games on C1R, C2R, C3 and C4 with written rules, demonstrations and a
limited call budget. Its three-game series and 300-tick horizon differ from a D1 exam.
The local [prediction grid](../bench/targets/arena_llm.tsv) contains declared gaps.
Historical attempts include refusals, losses, changes to the response parser and reruns
after an early stopping rule changed. The game replays and signed scorecards are absent here.
We omit win counts and cost comparisons. The archive cannot establish matched conditions
between the language models and the private learner.

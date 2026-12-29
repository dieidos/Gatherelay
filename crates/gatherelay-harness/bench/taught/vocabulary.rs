//! The words the taught arm speaks — the domain, the three assists, who
//! demonstrates, when the lesson arrives, and what a refusal says. Nothing here runs anything.

use super::*;
use gatherelay::policies::{MarkAxis, SpeedForm};

pub fn teacher_seed(exam_seed: u64) -> u64 {
    exam_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(31)
        ^ 0x5EA1_ED5E_A1ED_5EA1
}

/// The rows of one sealed episode — the shape a `TRCE` chunk holds.
pub type LessonRows = Vec<(Vec<f32>, usize, f32)>;

/// - [`Domain::Cosine`] — `best_likeness ≥ floor` (`internal_span`). The
///   historical canon, and its measure: a CONSTANT gate (F8) on C2 and C4.
/// - [`Domain::Presence`] — `excess ≤ spread`: PROXIMITY, magnitude included —
///   the corpus thesis applied to the student's key.
#[derive(Debug, Clone)]
pub enum Domain {
    Cosine {
        moments: Vec<Vec<f32>>,
        floor: f32,
    },
    Presence {
        moments: Vec<Vec<f32>>,
        spread: f32,
        rate: f32,
    },
    Couple {
        moments: Vec<Vec<f32>>,
        spread: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Assist {
    /// No help at all — the witness of the triptych.
    None,
    /// A sealed trajectory, replayed and credited by the student's own rule.
    Lesson,
    Shown(Demonstrator),
    /// The direction of every other mode, inverted. `Lesson` PUSHES rows into
    /// buckets the student never visits (measured C2/11: 1,092 rows credited,
    /// 112 decisions reached out of 92,825 — 0.1%). Here nothing is pushed: the
    /// sealed acts become a `context → gesture` map in the STUDENT's own
    /// coordinates, and it is the student that consults it, on the sole
    /// condition that its own row be BLANK (`Credit::knows`). The lesson lands
    /// in the bucket being queried, by construction.
    ///
    /// The demonstrations stay the witness's (`who` falls back to `Scripted`):
    /// arm and control differ by ONE term — the map.
    ///
    /// The dose is not the teacher's to choose: it is the number of calls, which
    /// decays as the student's table fills. *The teacher steps aside on its own,
    /// and `IqlTeam::calls` publishes the proof.*
    Appel(Demonstrator),
    /// Same ask as [`Assist::Appel`] (the student's row is blank, the source of
    /// the gesture is the parameter), but what comes back is no longer EXECUTED:
    /// the elder's gesture is COMPARED to the student's own intent and written on
    /// its row as a zero-sum difference `a ≻ b` (`Credit::nudge`), within the
    /// quotas, tranches and manner share of the supplied model (see
    /// §4.5); silence at accord; and the student decides alone afterwards.
    ///
    /// Why a fourth mode and not a flag on the call: the call and the Difference
    /// differ by what the pupil DOES with the elder's gesture, and that is the
    /// whole thesis under test — measured side by side, they must be two arms.
    /// This is the `−` sign of the model: the manner Q and SARSA are taught by.
    Diff(Demonstrator),
    /// The same zero-sum comparisons, poured from the elder's sealed situations
    /// at the opening of each tranche (never as one block), on the pupil's own
    /// keys, `a` = the elder's gesture against `b` = the pupil's intent there.
    /// It replaces the lesson-in-rows for the "more directive" manner: same
    /// direction (given, not asked), but the unit is a difference — F1 (the
    /// volume destroys) has nothing to bite on. Every poured key is marked as
    /// the lesson's hand (`unearned`), so the film shows it the same way.
    DiffLesson,
    /// A channel of its own, not a fourth demonstrator: a demonstrator would also
    /// make `shown-manager` and `diff-manager` speakable, two channels nobody
    /// measured. *A word that names a measurement nobody took is a promise.*
    Manager,
}

/// Who shows the gesture. **Not a knob — the one term the shown arm and its
/// witness differ by.**
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Demonstrator {
    /// The hand-written `RelayTutor` this bench has always used. It is STATELESS
    /// by construction, and says so: *"it can't distinguish 'I just dropped'
    /// from 'I just arrived at a basket'"* (`demo.rs:307`). That limitation is
    /// also its cleanliness — it cannot learn from what it shows.
    Scripted,
    RisenLearning,
    /// *"We are not building a cooperator but a TEACHER of cooperation — a tutor
    Aimer,
}

impl Assist {
    /// A filename-safe slug for the replay suffix — distinguishes taught arms
    /// from native arms in the replay directory.
    pub(crate) fn slug(self) -> &'static str {
        match self {
            Assist::None => "witness",
            Assist::Lesson => "lesson",
            Assist::Shown(Demonstrator::Scripted) => "shown-script",
            Assist::Shown(Demonstrator::RisenLearning) => "shown-risen-learning",
            Assist::Shown(Demonstrator::Aimer) => "shown-aimer",
            Assist::Appel(Demonstrator::Scripted) => "call-script",
            Assist::Appel(Demonstrator::RisenLearning) => "call-risen-learning",
            Assist::Appel(Demonstrator::Aimer) => "call-aimer",
            Assist::Diff(Demonstrator::Scripted) => "diff-script",
            Assist::Diff(Demonstrator::RisenLearning) => "diff-risen-learning",
            Assist::Diff(Demonstrator::Aimer) => "diff-aimer",
            Assist::DiffLesson => "diff-lesson",
            Assist::Manager => "call-manager",
        }
    }

    pub fn is_difference(self) -> bool {
        matches!(self, Assist::Diff(_) | Assist::DiffLesson)
    }
}

/// Not a knob: the trichotomy the founding Note puts on its axis, applied at
/// the one place on this bench where it has a measurable consequence. The two
/// names are kept in French because they name that Note, not a mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Regime {
    /// No lesson: the control.
    None,
    /// `lessons < episodes` — the lesson COVERS part of the budget, the student
    /// lives the rest. `inherited_decisions` is a lower bound here, never a
    /// measurement.
    Couvrir,
    /// `lessons == episodes` — the lesson FILLS the budget, the student lives
    /// nothing of its own. **The only regime where `inherited_decisions` is
    /// exact.**
    Remplir,
}

/// What the arm did, beside what it scored. **Every field exists to stop a
/// number from being read as something it is not.**
#[derive(Debug, Clone)]
pub(crate) struct TaughtReport {
    pub(crate) assist: Assist,
    pub(crate) team: Vec<LearnerKind>,
    /// Lessons offered.
    pub(crate) lessons: usize,
    pub(crate) rows_replayed: usize,
    pub(crate) domains_received: usize,
    /// `domains_received` says the channel operated; this says whether it
    /// operates **differently depending on the state**. `0/n` and `n/n` are the
    /// SAME fact — a constant gate lengthens the key without separating
    /// anything — and neither of them is "zero membership".
    pub(crate) membership: (Vec<usize>, usize),
    /// Decisions taken **over the WHOLE ARM** on keys the lesson wrote and the
    /// student never met itself. Zero is a RESULT — the lesson did not carry
    /// that far.
    pub(crate) inherited_decisions: usize,
    /// Same denominator as [`Self::inherited_decisions`], same scope (the whole
    /// arm), and it exists because reading the lesson's counter on a called arm
    /// reports zero: the call pushes no row, so it writes no unearned key. *Two
    /// channels, two provenances — one counter answered for both and said "nothing
    /// was taught" about the one measured 5/5 seeds.*
    pub(crate) consulted_decisions: usize,
    pub(crate) decisions: usize,
    /// Environment episodes actually run — `episodes - lessons` when taught.
    pub(crate) episodes_lived: usize,
    pub(crate) shown_gestures: usize,
    /// *A guard covering one direction lets the other through.*
    pub(crate) archive_situations: usize,
    pub(crate) shown_silences: usize,
    /// **The Regard as diagnostic** — `(governed, total)` at the end of the
    /// probe. `(0, 0)` if `WhenStuck` did not run. Read with
    /// [`Self::probe_episodes`] and [`Self::probe_stuck`]: the three together
    /// tell whether the Regard decided, the probe fell back, or neither fired.
    pub(crate) regard_probe: (u64, u64),
    /// Whether the probe found the student STUCK (`true`) or has-skill
    /// (`false`) — the VERDICT of the probe. The control is stuck too (it
    /// rebuilds without the lesson).
    pub(crate) probe_stuck: bool,
    pub(crate) probe_far: u32,
    /// Episodes consumed by the probe. Zero if `WhenStuck` did not run.
    /// Travels with [`Self::regard_probe`] so the cost of the diagnostic is
    /// visible beside its verdict.
    pub(crate) probe_episodes: usize,
    /// Emitted = decisions taken on a blank row with the map in hand; answered =
    /// the teacher had sealed that context and its gesture was legal. `(0, 0)`
    /// outside `Assist::Appel`. Emitted without answered = the teacher fell
    /// silent — a fact, not a breakdown. Read BEFORE any delta, like
    /// `rows_replayed`.
    pub(crate) calls: (usize, usize),
    pub(crate) governance: Vec<(usize, usize)>,
    pub(crate) call_tranches_shut: Option<usize>,
    pub(crate) difference: Option<gatherelay::policies::DifferenceCounters>,
}

impl TaughtReport {
    /// The lesson's regime against the budget — see [`Regime`].
    pub(crate) fn regime(&self) -> Regime {
        if self.lessons == 0 {
            Regime::None
        } else if self.episodes_lived == 0 {
            Regime::Remplir
        } else {
            Regime::Couvrir
        }
    }

    pub(crate) fn line(&self) -> String {
        // They were carried by the struct and read by nobody — the compiler said
        // so, and that is exactly the defect the archive tutor exists in order
        // not to commit: *an instrument that prints and that no one reads is
        // indistinguishable from an absent instrument.*
        //
        // Silence appears only where it means something: only the archive tutor
        // can fall silent, the others always propose. Writing "0 silences" under
        // a scripted tutor would suggest a magnitude where there is no choice.
        let shown = match self.assist {
            Assist::Shown(Demonstrator::Aimer) => {
                let steps = self.shown_gestures + self.shown_silences;
                let rate = if steps == 0 {
                    f32::NAN
                } else {
                    100.0 * self.shown_silences as f32 / steps as f32
                };
                format!(
                    " · archive {} situations · {} gestures shown · {} MUTE ({rate:.1}%)",
                    self.archive_situations, self.shown_gestures, self.shown_silences
                )
            }
            Assist::Shown(_) => format!(" · {} gestures shown", self.shown_gestures),
            _ => String::new(),
        };
        let regime = match self.regime() {
            Regime::None => "",
            Regime::Couvrir => " · regime COUVRIR (counter is a LOWER BOUND)",
            Regime::Remplir => " · regime REMPLIR (counter EXACT)",
        };
        // `inherited_decisions` increments in `decide` AND in `greedy`
        // (`policies/taught.rs`, `note_provenance` carries both call sites), and
        // **nothing resets it** between training and exam: the `Taught<C>`
        // wrapper is placed BEFORE the arm runs. The counter therefore covers
        // THE WHOLE ARM, and it was published as an exam figure.
        let part = if self.decisions > 0 {
            format!(
                " ({:.1}% of {} decisions)",
                100.0 * self.inherited_decisions as f32 / self.decisions as f32,
                self.decisions
            )
        } else {
            String::new()
        };
        let membership = if self.domains_received > 0 {
            let (inside, n) = &self.membership;
            let gates: Vec<String> = inside
                .iter()
                .map(|d| {
                    if *n == 0 {
                        format!("{d}/0")
                    } else if *d == 0 || d == n {
                        format!("{d}/{n} CONSTANT")
                    } else {
                        format!("{d}/{n}")
                    }
                })
                .collect();
            format!(
                " · {} memberships received [inside {}]",
                self.domains_received,
                gates.join(" ")
            )
        } else {
            String::new()
        };
        // The Regard as diagnostic — printed only when it ran (probe_episodes > 0).
        // The Regard path prints (governed/total); the behavioral fallback
        // prints the probe's far. Either way, the verdict and the cost
        // (episodes consumed) travel together.
        let diagnostic = if self.probe_episodes > 0 {
            let (governed, total) = self.regard_probe;
            if total > 0 {
                if self.probe_stuck {
                    format!(
                        " · diagnostic: Regard {governed}/{total} → stuck, lesson posed \
                         · probe {} ep",
                        self.probe_episodes
                    )
                } else {
                    format!(
                        " · diagnostic: Regard {governed}/{total} → governs, lesson skipped \
                         (anti-echo) · probe {} ep",
                        self.probe_episodes
                    )
                }
            } else if self.probe_stuck {
                format!(
                    " · diagnostic: Regard n/a, probe far={} → stuck, lesson posed \
                     · probe {} ep",
                    self.probe_far, self.probe_episodes
                )
            } else {
                format!(
                    " · diagnostic: Regard n/a, probe far={} → has skill, lesson skipped \
                     · probe {} ep",
                    self.probe_far, self.probe_episodes
                )
            }
        } else {
            String::new()
        };
        let call = if matches!(self.assist, Assist::Appel(_) | Assist::Manager) {
            let (emitted, answered) = self.calls;
            let stood = if self.decisions > 0 {
                format!(
                    " · {} decisions stood on an answered key ({:.1}% of {})",
                    self.consulted_decisions,
                    100.0 * self.consulted_decisions as f32 / self.decisions as f32,
                    self.decisions
                )
            } else {
                String::new()
            };
            let governance = if self.governance.is_empty() {
                String::new()
            } else {
                let series: Vec<String> = self
                    .governance
                    .chunks(5)
                    .map(|c| {
                        let (a, d) = c
                            .iter()
                            .fold((0usize, 0usize), |(a, d), &(x, y)| (a + x, d + y));
                        if d > 0 {
                            format!("{:.0}%", 100.0 * a as f32 / d as f32)
                        } else {
                            "–".to_string()
                        }
                    })
                    .collect();
                format!(" · governance/5ep {}", series.join(" "))
            };
            let door = match self.call_tranches_shut {
                Some(shut) => format!(" · D1 door shut {shut}/7 tranches"),
                None => " · D1 door NOT armed (GATHER_CALL_NO_GAP_X)".to_string(),
            };
            format!(" · calls {answered}/{emitted} answered{door}{stood}{governance}")
        } else {
            String::new()
        };
        let difference = match &self.difference {
            Some(d) => {
                let series: Vec<String> = self
                    .governance
                    .chunks(5)
                    .map(|c| {
                        let (a, n) = c
                            .iter()
                            .fold((0usize, 0usize), |(a, n), &(x, y)| (a + x, n + y));
                        if n > 0 {
                            format!("{:.1}%", 100.0 * a as f32 / n as f32)
                        } else {
                            "–".to_string()
                        }
                    })
                    .collect();
                let followed = if d.answered > 0 {
                    format!(
                        " · followed {}/{} ({:.0}%)",
                        d.followed,
                        d.answered,
                        100.0 * d.followed as f32 / d.answered as f32
                    )
                } else {
                    String::new()
                };
                format!(
                    " · difference: asked {} · silences {} · disagreements {} · handed {} on request + {} poured{} · declined {} (quota) {} (tranche) {} (reaping){}{}{} · pairs {}/{} · per tranche {:?} · per action ↑{:?} ↓{:?} · Σδ = {:.4}{}",
                    d.asked,
                    d.silences,
                    d.disagreements,
                    d.answered,
                    d.poured,
                    if d.in_region > 0 {
                        format!(" ({} also on a region of the regard)", d.in_region)
                    } else {
                        String::new()
                    },
                    d.declined_quota,
                    d.declined_tranche,
                    d.declined_reaping,
                    if d.rows_in_region > 0 {
                        format!(" · {} rows reached on regions", d.rows_in_region)
                    } else {
                        String::new()
                    },
                    if d.silent_flat > 0 {
                        format!(" · {} silenced by a flat row", d.silent_flat)
                    } else {
                        String::new()
                    },
                    followed,
                    d.pairs_covered,
                    d.pairs_total,
                    d.per_tranche,
                    d.per_action_up,
                    d.per_action_down,
                    d.sum_delta,
                    if series.is_empty() {
                        String::new()
                    } else {
                        format!(" · handed/decisions per 5ep {}", series.join(" "))
                    }
                )
            }
            None => String::new(),
        };
        let duo = if self.team.windows(2).any(|w| w[0] != w[1]) {
            let names: Vec<String> = self
                .team
                .iter()
                .take(2)
                .map(|k| format!("{k:?}").to_lowercase())
                .collect();
            format!("duo {} · ", names.join("+"))
        } else {
            String::new()
        };
        format!(
            "[taught] {duo}assist={:?} · {} lessons · {} rows credited{membership} · {} episodes \
             lived{regime} · {} inherited decisions over the whole arm{part}{shown}{diagnostic}{call}{difference}",
            self.assist,
            self.lessons,
            self.rows_replayed,
            self.episodes_lived,
            self.inherited_decisions
        )
    }
}

/// A model of transmission says HOW MUCH is handed, WHEN, TO WHOM and BY WHICH
/// manner. Its numbers belong to whoever authored it; this repository holds the
/// SHAPE that receives them, and the mechanism that obeys it.
pub type PlanRow = ((usize, bool), (usize, bool));

#[derive(Clone, PartialEq)]
pub struct TeachingModel {
    /// How many comparisons ONE pupil receives when taught alone.
    pub total_alone: usize,
    /// The tranche shape, in order. The last entry is the silence; nothing is
    /// handed there.
    pub tranches: Vec<u8>,
    /// `(dominant, other)` — the ratio a manner takes when it is the pupil's
    /// own. Used as-is for the on-request manner, swapped for the poured one.
    pub dominant_ratio: (u8, u8),
    /// The routing plan: rows of `((party, poured), (party, poured))`. Empty
    /// outside a routed regime.
    pub rows: Vec<PlanRow>,
    /// *Equality lives in the TOTAL, inequality in the exchange*: each party
    /// receives the same total across the whole plan, and yet **no exchange is
    /// uniform** — it ranks. The debt carries the equality; these weights carry
    /// the inequality, and they decide **only at equal debt**.
    pub row_weights: Vec<Vec<u32>>,
    /// One entry per party — **its own REGIME**, not merely its seat.
    pub parties: Vec<PartyRegime>,
}

/// *Equal for the individual* (the model's Laisser-faire policy) does not mean
/// "the same regime for all": it means **each in its own**. That is what fifteen
/// seeds measured, colour by colour — one learns at twenty episodes, the other
/// three at a hundred; one receives on request, the other three poured. A single
/// regime is not neutral: it does not let each of them learn — it shows one and
/// crushes the other three.
///
/// # Why the regime stops being a scalar
///
/// All nineteen regimes of this campaign were applied **to the four seats at
/// once**, and their verdict read as a total. The per-colour verdict says what
/// that total was hiding:
///
/// ```text
///   v3 alone   R aid 0/0   B 0/4   V 0/3   J 3/3      total 3/10
///   v3 + path  R aid 0/0   B 0/4   V 0/3   J 2/3      total 2/10
/// ```
///
/// Every movement is on the **Yellow**; `path` only costs it one aid, **because
/// it aims at the same colour as `v3`**. And the Red reads `aid 0/0`: its witness
/// wins all five times, so **the question never arose** — that is not "protected
/// by D1", it is "never asked".
///
/// # What each field decides, and WHO decides
///
/// `None` everywhere = the common regime, bit for bit. **The default carries the
/// canon.**
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mechanisms {
    pub economy: Option<(usize, usize)>,
    pub speed: Option<SpeedForm>,
    pub dose_on_spread: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Merit {
    Lived,
    Known,
    Either,
}

#[derive(Clone, Copy, PartialEq)]
pub struct PartyRegime {
    /// The model seated there — `None`: the party is not seated, and its rows
    /// are counted `absent`.
    pub model: Option<super::super::Model>,
    /// Its manner, `(on request, poured)`.
    pub ratio: (u8, u8),
    pub episodes: Option<usize>,
    /// A single number makes a colour live one regime; the Green needs two.
    /// Short early (tranches 1-3) it REAPS, and reaping is what earns the right
    /// to give; long late (tranches 4-7) it FAILS, and failing is what D1
    /// requires before anyone may teach it. *One window can make a colour a
    /// giver or a receiver — never both, and the bar asks for both.*
    pub episodes_late: Option<usize>,
    /// Its exploration. `None`: the bench's. An optimistic table and a network
    /// do not explore at the same price.
    pub epsilon: Option<f32>,
    pub gives: bool,
    pub max_received: Option<usize>,
    pub merit: Option<Merit>,
    pub capacity: Option<MarkAxis>,
    /// `None`: the colour is not seated, or the plan does not say.
    pub redistributes: Option<bool>,
    pub mechanisms: Mechanisms,
}

impl PartyRegime {
    /// A party that is not seated — what the plan expects of an absent colour,
    /// said explicitly rather than through a lone `None`.
    pub fn empty() -> Self {
        Self {
            model: None,
            ratio: (1, 1),
            episodes: None,
            episodes_late: None,
            epsilon: None,
            gives: true,
            max_received: None,
            merit: None,
            capacity: None,
            redistributes: None,
            mechanisms: Mechanisms::default(),
        }
    }
}

impl TeachingModel {
    /// How many marks the plan gives party `p` — its share of the rows.
    pub fn marks_of(&self, p: usize) -> usize {
        self.rows
            .iter()
            .map(|((a, _), (b, _))| usize::from(*a == p) + usize::from(*b == p))
            .sum()
    }
    /// The rows of tranche `t` — the slice the calendar opens.
    pub fn tranche(&self, t: usize) -> &[PlanRow] {
        let start: usize = self.tranches.iter().take(t).map(|&n| n as usize).sum();
        let end =
            (start + self.tranches.get(t).copied().unwrap_or(0) as usize).min(self.rows.len());
        &self.rows[start.min(self.rows.len())..end]
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Refusal {
    /// More lessons than the training budget: the lesson would replace ALL of
    /// the student's own experience, and the arm would stop being comparable.
    BudgetExhausted {
        lessons: usize,
        episodes: usize,
    },
    /// `Assist::Lesson` with nothing to teach. Running it would silently
    /// produce the control arm under the taught arm's name.
    NothingToTeach,
    NoModelWithoutTheEngine,
    /// `plug.rs` promises this refusal in prose — *« a taught arm reporting
    /// zero **refuses to be called taught** instead of quietly becoming its own
    /// control »* — and nothing enforced it. The default `rows_replayed() -> 0`
    /// even makes "never replayed" and "replayed without counting" the same
    /// number, under a doc-comment reading *« Zero is a RESULT, not an
    /// absence »*. Twelve lines above, `greedy` refuses a default for exactly
    /// this reason. **The doctrine was applied in one direction and broken in
    /// the other, inside one file.**
    ///
    /// This is the guard that would have caught all four of the campaign's
    /// zeros — including the 44-against-22 key, where the student learned a
    /// perfect table it would never open. *A delta read against a lesson that
    /// never arrived does not measure teaching: it measures its absence, under
    /// teaching's name.*
    LessonDidNotLand {
        lessons: usize,
    },
    /// `Taught::domains` was declared, read at every decision, and **filled by
    /// nobody in either repository**: the loop ran zero times at every
    /// measurement never made. Two published verdicts rest on that zero —
    /// *"`--disposition` is an inert flag"* and *"threshold membership is dead:
    /// `best_likeness ≥ floor` adds NO key"*.
    ///
    /// *A predicate that is never evaluated does not return false: it returns
    /// nothing, and that nothing was read as a false.* This guard exists so the
    /// case can no longer read as a measurement.
    MembershipDidNotLand {
        domains: usize,
    },
    // *A stale `allow` is a guard switched off: it excuses the compiler from
    // telling the truth at exactly the place where it was told to keep quiet.*
    // This one dated from before `the_arms` raised those two refusals.
    NoVillageToTeachFrom,
    NoTeacherWithoutTheEngine,
    /// Distinct from [`Self::NoTeacherWithoutTheEngine`], which is about the
    /// elder TEACHER of `Assist::Shown(RisenLearning)`. Here it is the STUDENT that
    /// cannot be built. Two absences of the same object in two different roles
    /// are two different findings, and one message for both would hide which.
    ///
    /// It refuses instead of panicking because `IqlTeam::new_mixed` builds its
    /// learners immediately: an `External` kind reaching it aborts the process
    /// with a message about a seat, which tells a caller nothing about the arm
    /// they asked for.
    NoFactoryForExternalSeat,
    NoManagerToCall,
    PartnerNotTabular,
    LessonRowsDominate {
        rows: usize,
        livable: usize,
    },
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LessonRowsDominate { rows, livable } => write!(
                f,
                "{rows} rows pushed against at most {livable} transitions the pupil                  could live: the lesson does not cover the table, it REPLACES it"
            ),
            Self::BudgetExhausted { lessons, episodes } => write!(
                f,
                "{lessons} lessons against a budget of {episodes} episodes: the lesson \
                 would replace all of the student's own experience"
            ),
            Self::NoModelWithoutTheEngine => write!(
                f,
                "this channel needs a model of transmission (a dose, a calendar, the                  manner ratios) and none was supplied — the numbers live outside                  this repository, and a default would be the model written again"
            ),
            Self::NothingToTeach => write!(
                f,
                "assist=lesson without a single row to teach — the arm would be its \
                 own control under another name"
            ),
            Self::LessonDidNotLand { lessons } => write!(
                f,
                "{lessons} lesson(s) replayed and ZERO rows landed — the lesson was \
                 offered and did not arrive. A delta read here would measure the \
                 absence of teaching under teaching's name"
            ),
            Self::MembershipDidNotLand { domains } => write!(
                f,
                "{domains} membership(s) offered and ZERO received — the predicate \
                 will be evaluated on no state. A figure read here would say \
                 \"membership brings nothing\" where it never ran at all"
            ),
            Self::NoVillageToTeachFrom => write!(
                f,
                "assist=shown without --village: the teacher is built from a village, \
                 and there is none. It is not a lesson that is missing, it is the \
                 TEACHER"
            ),
            Self::NoTeacherWithoutTheEngine => write!(
                f,
                "assist=shown requires the engine, and this build does not carry it"
            ),
            Self::NoFactoryForExternalSeat => write!(
                f,
                "an external STUDENT seat was requested with no factory: this \
                 repository does not contain the learner, it offers the socket. Pass \
                 an `ExternalFactory` to `run_taught_with`"
            ),
            Self::NoManagerToCall => write!(
                f,
                "assist=call-manager without a manager: bring your process with \
                 --agent \"<command>\" — without it the arm is its own witness"
            ),
            Self::PartnerNotTabular => write!(
                f,
                "a duo's partner is a colour with a table (q, mc, sarsa, qlambda,                  sarsa-lambda): an external seat has its own door, --agent"
            ),
        }
    }
}

/// One arm of the triptych, described in one place.
///
/// Grouped rather than passed loose: the arm gains a knob at every mode the
/// bench learns (`--assist`, the levels sweep, the seed grid), and a signature
/// that grows one parameter at a time is how a caller ends up passing `seed`
/// where `levels` was meant.
#[derive(Clone, Copy)]
pub(crate) struct Run {
    pub(crate) cell: Cell,
    pub(crate) kind: LearnerKind,
    pub(crate) partner: Option<LearnerKind>,
    pub(crate) seed: u64,
    pub(crate) assist: Assist,
    /// Quantization resolution — a PARAMETER, never a literal in the update.
    pub(crate) levels: u8,
    /// The taught arm keys on QUANTIZED features; every other arm keeps the
    /// learner's native `LocalObservation` key. That is one variable too many,
    /// and it is exactly the confound control n°4 exists to cancel — *"the
    /// witness is keyed like the taught arm, NEVER the native matrix row."*
    pub(crate) key_control: bool,
    /// Training budget in episodes. The lesson eats into it, one for one.
    pub(crate) episodes: usize,
    pub(crate) epsilon: f32,
    pub(crate) trace: bool,
    pub(crate) replay_order: ReplayOrder,
    /// 🆕 **WHEN the lesson is posed** — see [`LessonWhen`].
    pub(crate) lesson_when: LessonWhen,
    /// `with_optimistic_init` places, in EVERY never-visited pair, a value
    /// nothing earned. That is a stock — hoarding itself — and it is what makes
    /// Q explore. *Optimism is Q's money.*
    ///
    /// The free good was **threshold membership**. It was measured, and it adds
    /// **NO key** at `levels ≥ 8`: the flat key saturates from 8 on
    /// (`1992 · 6712 · 7909 · 7909 · 7909 · 7909` for `2 · 4 · 8 · 16 · 32 ·
    /// 127`), and appending membership returns the same 7,909.
    ///
    /// `Taught::domains`, the field *"appending membership"* fills, **had no
    /// producer in either repository**: declared, set to `Vec::new()`, read at
    /// every decision, filled by nobody. The loop in `key()` ran **zero times**,
    /// and `best_likeness` — its only caller on this side — was never evaluated
    /// once.
    ///
    /// The campaign settles it in the direction of the later date. Once the
    /// channel actually carried a domain, the gate's behaviour depends entirely
    /// on WHICH measure it carries:
    ///
    /// ```text
    /// cosine     the historical canon — a CONSTANT gate on C2 and C4 (F8)
    /// presence   saturated — spread 1.000 on 34/34
    /// couple     inside 76-99%, floors 0.709-0.878   ⟵ VARIABLE with the state
    /// ```
    pub(crate) zero_start: bool,
    pub(crate) record_replay: bool,
    /// The model this arm runs — needed for the replay filename (`save_replay`
    /// takes a `Model`, and `Run` only carries `kind: LearnerKind`). Redundant
    /// with `kind` but necessary at the save boundary.
    pub(crate) model: crate::bench::Model,
}

/// 🆕 **WHEN the lesson is posed in the student's life.**
///
/// Not a scheduling detail: the demonstrations credit the SAME table as the
/// lesson, and there are **fourteen times more of them** (36,000 gestures
/// against 2,556 rows, measured on C1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LessonWhen {
    /// The historical order — before the demonstrations AND before the lived
    /// episodes.
    #[default]
    BeforeDemos,
    /// After the demonstrations, ADJACENT to the lived episodes — the position
    /// this file's own doctrine calls for: *"the lesson replaces a LIVED
    /// episode"*.
    AfterDemos,
    /// **The Regard as diagnostic — the Regard first, behavior as fallback,
    /// with NO chosen constant.**
    ///
    /// After the demonstrations, an ADAPTIVE PROBE runs WITHOUT the lesson.
    /// The cap is DERIVED from `config.far_tree.0` — the geometry of the
    /// task, the same quantity that derives `max_fatigue` (`mod.rs:452`).
    /// No naked constant on the decision path.
    ///
    /// After EACH probe episode, the diagnostic ladder fires (early stopping
    /// — Cakmak & Thomaz 2012: event-driven intervention is more efficient
    /// than fixed-schedule):
    ///
    /// 2. If `total == 0` (tabular — no Regard): behavioral fallback. If
    ///    `banked_far > 0` → STOP. Skip the lesson (the student has skill).
    ///    If `banked_far == 0` → continue the probe.
    ///
    /// 3. If the probe is exhausted (cap episodes, no signal): the student
    ///    is stuck. Pose the lesson with `ReplayOrder::Backward`.
    WhenStuck,
}

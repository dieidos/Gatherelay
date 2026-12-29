//! *centralised*: one call writes a TEAM PLAN from the rules alone, then it is frozen;
//! *decentralised*: each gatherer is its own context — the rules, the frozen plan, ITS
//! OWN local view and ITS OWN recent plans. Nothing of one seat ever reaches the other.
//!
//! This is a HARNESS, not a rule of the world: the world, a plan's stop, every refusal
//! and the score stay `Game`'s. It lives here, beside `play`, so that the
//! arena page (through `gatherelay-wasm`) and the player's own machine (through
//! `gatherelay-py`) run the same harness and not two copies of it — the same prompts to
//! the byte, the same asks, the same notes, the same budget. The JavaScript and Python
//! sides only carry a prompt to the player's model and its text back.
//!
//! A seat answers a PLAN of 1 to [`PLAN_MAX`] of its own actions. How often it is asked
//! is declared in [`Settings::seat_by`]:
//!
//! - [`SeatBy::Series`] — asked on every series;
//! - [`SeatBy::Smart`] — asked again only when its own plan ran out, a note is due, or
//!   what it sees changed ([`sig`]). The world stops a plan at the first event, and the
//!   unplayed tail was ALREADY chosen by the model: replaying it is no new decision.
//!
//! # Probity
//!
//! An answer that is not a plan is asked for ONCE more; then the seat refuses. A plan the
//! world refuses at tick 0 is asked for once more. A spent call budget stops the episode
//! where it stands — or, on the economy track ([`Settings::replay_when_spent`]), the seat
//! replays its LAST decision, counted ([`Stats::spent_replays`]) and never asking again. The
//! harness never plays an action nobody chose.
//!
//! # Shape
//!
//! [`Duo`] is a state machine with no I/O: it says what it [`Need`]s (the two views, the
//! model's answers to some prompts, a joker, the world's outcome of two plans) and is fed
//! the answer. The page drives it asynchronously; [`play_local`] drives it against a
//! local `Game` with a synchronous model.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{Event, Game, PLAN_MAX, PlanOutcome, Refusal, SEATS, SeatView};
use crate::agent_protocol::{ACTION_NAMES, WireBasket};

/// A duo seat's default call budget — a full smart episode fits under it.
pub const SEAT_CALLS: u32 = 150;
/// A declared call budget never exceeds one ask per tick of the longest episode.
pub const SEAT_CALLS_MAX: u32 = 1000;
/// The most of its own past plans a seat is shown again.
pub const MEMORY_MAX: usize = 12;
/// The most jokers a game may declare.
pub const JOKERS_MAX: u32 = 100;
/// The most series an episode plays — a guard, never reached by a world that ends.
const SERIES_MAX: usize = 1000;

/// The harness rules — `bench/fixtures/arena_rules.json`, the ONE site of the words. Read whole by
/// the adapters and handed over; the keys this harness does not use are ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct Rules {
    pub seat: String,
    pub plan: String,
    pub team_plan: String,
    pub plan_cap: String,
    pub lesson: String,
    pub joker: String,
    /// The tools seat's vocabulary — how to answer when `seat_by` is `tools`.
    #[serde(default)]
    pub tools: String,
    #[serde(default)]
    pub bare: String,
    /// The header of a lesson made of recorded demonstrations (`Settings::demos`), in place
    /// of the human coach's header.
    #[serde(default)]
    pub demos: String,
    /// The world's laws without a hint of strategy (`Settings::laws`): what happens, never
    /// what to do — how to answer is said apart (`laws_plan` or `tools`).
    #[serde(default)]
    pub laws: String,
    #[serde(default)]
    pub laws_plan: String,
    /// The team plan's request under the laws: who goes where, never the relay.
    #[serde(default)]
    pub team_plan_laws: String,
    #[serde(default)]
    pub own_plan: String,
}

/// How a duo seat decides — harness, declared, attested in the scorecard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeatBy {
    Series,
    #[default]
    Smart,
    /// The model answers INTENTIONS the harness carries out tick by tick (`tools`).
    Tools,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamPlan {
    /// One team plan, written once, read by both seats — a channel before the game.
    #[default]
    Shared,
    /// Each seat writes its own, alone ([`own_plan_prompt`]); neither ever reads the other's.
    PerSeat,
    /// No plan at all.
    None,
}

fn is_shared(t: &TeamPlan) -> bool {
    *t == TeamPlan::Shared
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub plan_max: usize,
    pub memory: usize,
    pub lesson: bool,
    pub jokers: u32,
    pub seat_by: SeatBy,
    pub seat_calls: u32,
    pub bare: bool,
    /// The lesson is recorded demonstrations, said under [`Rules::demos`].
    pub demos: bool,
    /// The world's laws without a hint of strategy ([`Rules::laws`]) in place of the rules,
    /// and a team plan asked without naming the relay ([`Rules::team_plan_laws`]). On a bare
    /// seat it is the softening that gives the actions their names back (the reward stays).
    pub laws: bool,
    /// The episode stops once the verdict is won: near banked, and far banked relayed.
    pub stop_at_verdict: bool,
    pub replay_when_spent: bool,
    #[serde(skip_serializing_if = "is_shared")]
    pub team_plan: TeamPlan,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tutor_seat: Option<usize>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            plan_max: PLAN_MAX,
            memory: MEMORY_MAX,
            lesson: false,
            jokers: 0,
            seat_by: SeatBy::Smart,
            seat_calls: SEAT_CALLS,
            bare: false,
            demos: false,
            laws: false,
            stop_at_verdict: false,
            replay_when_spent: false,
            team_plan: TeamPlan::Shared,
            tutor_seat: None,
        }
    }
}

impl Settings {
    /// The declared bounds, or the reason they are not met.
    pub fn check(&self) -> Result<(), String> {
        if !(1..=PLAN_MAX).contains(&self.plan_max) {
            return Err(format!(
                "plan_max must be 1..{PLAN_MAX}, not {}",
                self.plan_max
            ));
        }
        if self.memory > MEMORY_MAX {
            return Err(format!(
                "memory must be 0..{MEMORY_MAX}, not {}",
                self.memory
            ));
        }
        if self.jokers > JOKERS_MAX {
            return Err(format!(
                "jokers must be 0..{JOKERS_MAX}, not {}",
                self.jokers
            ));
        }
        if self.bare && self.seat_by == SeatBy::Tools {
            return Err("bare conditions decide by actions, never by tools".into());
        }
        if self.demos && !self.lesson {
            return Err("demos are a lesson: declare the lesson".into());
        }
        if !(1..=SEAT_CALLS_MAX).contains(&self.seat_calls) {
            return Err(format!(
                "seat_calls must be 1..{SEAT_CALLS_MAX}, not {}",
                self.seat_calls
            ));
        }
        if let Some(t) = self.tutor_seat {
            if t >= SEATS {
                return Err(format!("tutor_seat must be 0..{}, not {t}", SEATS - 1));
            }
            if self.team_plan == TeamPlan::Shared {
                return Err(
                    "a tutor seat writes no plan: team_plan must be per_seat or none".into(),
                );
            }
        }
        Ok(())
    }
}

/// The stable prefix a context receives: the rules text, the declared cap, lesson and
/// jokers said once, plainly, then the frozen team plan — the same for both seats, so a
/// provider caches it once.
pub fn system(
    rules: &Rules,
    s: &Settings,
    lesson_text: &str,
    text: &str,
    team_plan: &str,
) -> String {
    let mut out = text.to_string();
    if s.plan_max < PLAN_MAX {
        out += &format!(
            "\n\n{}",
            rules.plan_cap.replace("{n}", &s.plan_max.to_string())
        );
    }
    if s.lesson && !lesson_text.is_empty() {
        let head = if s.demos { &rules.demos } else { &rules.lesson };
        out += &format!("\n\n{head}{lesson_text}");
    }
    if s.jokers > 0 {
        out += &format!("\n\n{}", rules.joker.replace("{n}", &s.jokers.to_string()));
    }
    if !team_plan.is_empty() {
        let head = if s.team_plan == TeamPlan::PerSeat {
            "YOUR PLAN (frozen before the game; the other gatherer never read it)"
        } else {
            "TEAM PLAN (frozen before the game)"
        };
        out += &format!("\n\n{head}:\n{team_plan}");
    }
    out
}

/// What a context is told of the world: the bare rules (nothing), the laws without a
/// hint, or the full rules.
fn world_text<'a>(rules: &'a Rules, s: &Settings) -> &'a String {
    if s.laws {
        &rules.laws
    } else if s.bare {
        &rules.bare
    } else {
        &rules.seat
    }
}

/// A seat's whole rules text: what it is told of the world, then how to answer — except
/// the bare rules, which say both.
fn seat_text(rules: &Rules, s: &Settings) -> String {
    if s.bare && !s.laws {
        return rules.bare.clone();
    }
    let answer = if s.seat_by == SeatBy::Tools {
        &rules.tools
    } else if s.laws {
        &rules.laws_plan
    } else {
        &rules.plan
    };
    format!("{}\n\n{answer}", world_text(rules, s))
}

/// One prompt for the player's model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prompt {
    pub system: String,
    pub user: String,
}

/// The team plan's prompt — written from the rules alone, before the game.
pub fn team_plan_prompt(rules: &Rules, s: &Settings, lesson_text: &str) -> Prompt {
    Prompt {
        system: system(rules, s, lesson_text, world_text(rules, s), ""),
        user: if s.laws {
            rules.team_plan_laws.clone()
        } else {
            rules.team_plan.clone()
        },
    }
}

pub fn own_plan_prompt(rules: &Rules, s: &Settings, lesson_text: &str, seat: usize) -> Prompt {
    Prompt {
        system: system(rules, s, lesson_text, world_text(rules, s), ""),
        user: rules.own_plan.replace("{seat}", &seat.to_string()),
    }
}

/// The notes a seat may receive.
pub const NOTE_NO_PLAN: &str = "Your last answer contained no JSON array of action names.";
pub const NOTE_NO_NUMBERS: &str = "Your last answer contained no JSON array of action numbers.";
pub fn note_refused(r: &Refusal) -> String {
    format!("The world refused your first action: {}", json(r))
}
pub fn note_joker(r: &Value) -> String {
    format!("Your joker was refused: {}", json(r))
}

fn json<T: Serialize + ?Sized>(v: &T) -> String {
    serde_json::to_string(v).expect("the harness's types always serialise")
}

pub fn straight_quotes(text: &str) -> std::borrow::Cow<'_, str> {
    const CURLY: [char; 2] = ['\u{201C}', '\u{201D}'];
    if text.contains(CURLY) {
        text.replace(CURLY, "\"").into()
    } else {
        text.into()
    }
}

/// The last non-empty JSON array of strings in the answer — the plan, its first `cap`
/// steps. Anything else is no plan. (The arrays are the bracketed runs holding no other
/// bracket, scanned left to right.)
pub fn parse_plan(text: &str, cap: usize) -> Option<Vec<String>> {
    let text = &*straight_quotes(text);
    let b = text.as_bytes();
    let (mut i, mut last) = (0, None);
    while i < b.len() {
        if b[i] == b'[' {
            match b[i + 1..].iter().position(|&c| c == b'[' || c == b']') {
                Some(k) if b[i + 1 + k] == b']' => {
                    last = Some((i, i + 1 + k));
                    i += k + 2;
                    continue;
                }
                Some(k) => {
                    i += k + 1;
                    continue;
                }
                None => break,
            }
        }
        i += 1;
    }
    let (a, z) = last?;
    let plan: Vec<String> = serde_json::from_str(&text[a..=z]).ok()?;
    (!plan.is_empty()).then(|| plan.into_iter().take(cap).collect())
}

/// A bare seat's plan: the last non-empty JSON array of action NUMBERS, mapped to their
/// names — a number the world does not know stays a name it refuses (`#n`) — or `["joker"]`.
pub fn parse_numbered(text: &str, cap: usize) -> Option<Vec<String>> {
    let text = &*straight_quotes(text);
    if parse_plan(text, cap).is_some_and(|p| p == ["joker"]) {
        return Some(vec!["joker".into()]);
    }
    let b = text.as_bytes();
    let (mut i, mut last) = (0, None);
    while i < b.len() {
        if b[i] == b'[' {
            let Some(k) = b[i + 1..].iter().position(|&c| c == b'[' || c == b']') else {
                break;
            };
            if b[i + 1 + k] == b']' {
                if let Ok(v) = serde_json::from_str::<Vec<usize>>(&text[i..=i + 1 + k]) {
                    if !v.is_empty() {
                        last = Some(v);
                    }
                }
            }
            i += k + 1;
            continue;
        }
        i += 1;
    }
    Some(
        last?
            .into_iter()
            .take(cap)
            .map(|n| {
                ACTION_NAMES
                    .get(n)
                    .map_or(format!("#{n}"), |a| (*a).to_string())
            })
            .collect(),
    )
}

/// An action's number in [`ACTION_NAMES`], as a bare seat reads it.
fn number_of(name: &str) -> String {
    ACTION_NAMES
        .iter()
        .position(|a| *a == name)
        .map_or_else(|| name.to_string(), |i| i.to_string())
}

/// What a seat sees that is worth a new decision: what it carries, how many baskets,
/// teammates and markers are in sight, which trees bear, and what is legal — never its
/// own moves.
pub fn sig(v: &SeatView) -> String {
    #[derive(Serialize)]
    struct Sig<'a> {
        c: &'a Option<WireBasket>,
        b: usize,
        t: usize,
        m: usize,
        r: Vec<u8>,
        l: &'a [String],
    }
    let o = &v.obs;
    json(&Sig {
        c: &o.carrying,
        b: o.baskets.len(),
        t: o.teammates.len(),
        m: o.markers.len(),
        r: o.trees.iter().map(|t| t.remaining).collect(),
        l: &v.legal,
    })
}

/// What one seat answers to a view.
#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    /// A plan, decided without a call (the dry seat, or a smart seat's own tail).
    Plan(Vec<String>),
    /// The model must be asked: the user turn (the system prefix is [`Seat::system`]).
    Ask(String),
    /// The call budget is spent.
    Spent,
}

/// ONE seat's context — its prefix, its own memory, its own tail. Never shared.
#[derive(Debug, Clone)]
pub struct Seat {
    seat: usize,
    system: String,
    memory: usize,
    plan_max: usize,
    smart: bool,
    dry: bool,
    budget: u32,
    asks: u32,
    tail_replays: u32,
    replay_when_spent: bool,
    spent_replays: u32,
    last_answer: Vec<String>,
    last_intents: Vec<tools::Intent>,
    recent: Vec<String>,
    tail: Vec<String>,
    last_step: i64,
    last_sig: String,
    pending: Option<(u16, String, Box<SeatView>)>,
    // the tools seat
    tools: bool,
    queue: Vec<tools::Intent>,
    mem: tools::Memory,
    last_plan: Vec<String>,
    last_baskets: Option<usize>,
    last_trees: Option<Vec<u8>>,
    retry: String,
    // the bare seat
    bare: bool,
    numbered: bool,
    reward: u32,
}

impl Seat {
    pub fn new(
        rules: &Rules,
        s: &Settings,
        lesson_text: &str,
        team_plan: &str,
        seat: usize,
        dry: bool,
    ) -> Self {
        Seat {
            seat,
            system: system(rules, s, lesson_text, &seat_text(rules, s), team_plan),
            memory: s.memory,
            plan_max: s.plan_max,
            smart: s.seat_by == SeatBy::Smart,
            dry,
            budget: s.seat_calls,
            asks: 0,
            tail_replays: 0,
            replay_when_spent: s.replay_when_spent,
            spent_replays: 0,
            last_answer: Vec::new(),
            last_intents: Vec::new(),
            recent: Vec::new(),
            tail: Vec::new(),
            last_step: -1,
            last_sig: String::new(),
            pending: None,
            tools: s.seat_by == SeatBy::Tools,
            queue: Vec::new(),
            mem: tools::Memory::default(),
            last_plan: Vec::new(),
            last_baskets: None,
            last_trees: None,
            retry: NOTE_NO_PLAN.to_string(),
            bare: s.bare || s.laws,
            numbered: s.bare && !s.laws,
            reward: 0,
        }
    }

    /// The team's fruit banked since this seat was last asked — the only reward the world
    /// pays, said to a bare seat at its next ask.
    pub fn credit(&mut self, fruit: u32) {
        self.reward += fruit;
    }

    /// The stable prefix of every call this seat makes.
    pub fn system(&self) -> &str {
        &self.system
    }

    pub fn asks(&self) -> u32 {
        self.asks
    }

    pub fn spent(&self) -> bool {
        !self.dry && self.asks >= self.budget
    }

    /// The note for a second chance after an answer that gave no plan.
    pub fn retry_note(&self) -> &str {
        &self.retry
    }

    /// The seat's answer to its view: a plan it already holds, or the user turn to ask.
    pub fn decide(&mut self, view: &SeatView, note: Option<&str>) -> Decision {
        if self.dry {
            return Decision::Plan(vec![view.legal[0].clone()]);
        }
        let mut note = note.map(str::to_string);
        if self.tools {
            match self.tools_carry_on(view, note.is_some()) {
                Ok(plan) => return Decision::Plan(plan),
                Err(why) => note = note.or(why),
            }
        }
        let note = note.as_deref();
        if self.smart && note.is_none() {
            let skip = (i64::from(view.step) - self.last_step).max(0) as usize;
            let rest: Vec<String> = self.tail.iter().skip(skip).cloned().collect();
            if !rest.is_empty() && sig(view) == self.last_sig {
                self.tail_replays += 1;
                self.tail = rest.clone();
                self.last_step = i64::from(view.step);
                return Decision::Plan(rest);
            }
        }
        if self.spent() {
            return match self.replay_last(view) {
                Some(plan) => Decision::Plan(plan),
                None => Decision::Spent,
            };
        }
        #[derive(Serialize)]
        struct UserTurn<'a> {
            you_are: String,
            step: u16,
            obs: &'a crate::agent_protocol::WireObs,
            legal: &'a [String],
            #[serde(skip_serializing_if = "Option::is_none")]
            reward: Option<u32>,
            recent: &'a [String],
            #[serde(skip_serializing_if = "Option::is_none")]
            note: Option<&'a str>,
        }
        let from = self.recent.len().saturating_sub(self.memory);
        let numbered: Vec<String> = view.legal.iter().map(|a| number_of(a)).collect();
        let user = json(&UserTurn {
            you_are: format!("gatherer_{}", self.seat),
            step: view.step,
            obs: &view.obs,
            legal: if self.numbered {
                &numbered
            } else {
                &view.legal
            },
            reward: self.bare.then_some(self.reward),
            recent: &self.recent[from..],
            note,
        });
        self.reward = 0;
        self.pending = Some((view.step, sig(view), Box::new(view.clone())));
        Decision::Ask(user)
    }

    /// The model's text for the last [`Decision::Ask`]: the plan it holds, or `None`.
    pub fn answer(&mut self, text: &str) -> Option<Vec<String>> {
        let (step, sig, view) = self.pending.take()?;
        self.asks += 1;
        if self.tools {
            return self.tools_answer(text, &view);
        }
        self.retry = if self.numbered {
            NOTE_NO_NUMBERS
        } else {
            NOTE_NO_PLAN
        }
        .to_string();
        let plan = if self.numbered {
            parse_numbered(text, self.plan_max)?
        } else {
            parse_plan(text, self.plan_max)?
        };
        let said: Vec<String> = if self.numbered {
            plan.iter().map(|a| number_of(a)).collect()
        } else {
            plan.clone()
        };
        self.recent.push(format!(
            "{step} at cell {}: {}",
            view.obs.cell,
            said.join(",")
        ));
        if self.smart {
            self.tail = plan.clone();
            self.last_step = i64::from(step);
            self.last_sig = sig;
        }
        self.last_answer = plan.clone();
        Some(plan)
    }

    /// The economy track's answer once the budget is spent: the seat's LAST decision again —
    /// its last plan, or its last list of steps walked anew from here — counted. `None` (the
    /// episode stops) when the track is off, nothing was ever decided, or the replay moves
    /// nothing. No model is asked: the budget stays spent.
    fn replay_last(&mut self, v: &SeatView) -> Option<Vec<String>> {
        if !self.replay_when_spent {
            return None;
        }
        let plan = if self.tools {
            if self.last_intents.is_empty() {
                return None;
            }
            self.queue = self.last_intents.clone();
            self.mem.see(v);
            match self.tools_next(v) {
                Ok(Some(moves)) if !moves.is_empty() => moves,
                _ => return None,
            }
        } else {
            let mut plan = self.last_answer.clone();
            plan.truncate(self.plan_max);
            if plan.is_empty() {
                return None;
            }
            if self.smart {
                self.tail = plan.clone();
                self.last_step = i64::from(v.step);
                self.last_sig = sig(v);
            }
            plan
        };
        self.spent_replays += 1;
        Some(plan)
    }
}

impl Seat {
    /// The tools seat between two asks: account for what the world played of the last
    /// moves, then carry the head step on — `Ok(moves)`, or `Err(note)` when the model must
    /// be asked (its list is done, a step is impossible, or the baskets in its sight changed).
    fn tools_carry_on(&mut self, v: &SeatView, noted: bool) -> Result<Vec<String>, Option<String>> {
        let since = (i64::from(v.step) - self.last_step).max(0) as usize;
        let ran = since.min(self.last_plan.len());
        let played: Vec<String> = self.last_plan.drain(..).take(ran).collect();
        if let Some(head) = self.queue.first_mut() {
            for m in &played {
                head.moved(m);
            }
            head.ticked(ran as u32);
        }
        self.mem.see(v);
        // the seat's own drop or pick-up is no news to it: told so, it would take its own
        // basket for its teammate's, and be asked again every tick
        let own_basket = played.iter().any(|m| m == "drop" || m == "pick_up");
        let baskets = v.obs.baskets.len();
        let changed = !own_basket && self.last_baskets.is_some_and(|b| b != baskets);
        self.last_baskets = Some(baskets);
        let trees: Vec<u8> = v.obs.trees.iter().map(|t| t.remaining).collect();
        let own = played.iter().any(|m| m == "harvest" || m == "drop");
        let was = self.last_trees.replace(trees.clone()).filter(|_| !own);
        let bears = was
            .as_ref()
            .and_then(|w| (0..trees.len()).find(|&i| trees[i] > w[i]));
        let bare = was
            .as_ref()
            .and_then(|w| (0..trees.len()).find(|&i| trees[i] < w[i]));
        if noted {
            return Err(None);
        }
        let watching = self.queue.iter().any(tools::Intent::watches_baskets);
        let note = match (bears, bare) {
            (Some(i), _) => Some(format!("Tree {i} bears again.")),
            (None, Some(i)) if !watching => Some(format!("Tree {i} was harvested.")),
            _ => None,
        };
        if let Some(note) = note.filter(|_| !self.queue.is_empty()) {
            self.queue.clear();
            return Err(Some(note));
        }
        // a list that already plans for a basket (it waits for one, or takes one) holds the
        // model's own answer to a basket arriving: only a list blind to baskets is interrupted
        if changed && !self.queue.is_empty() && !watching {
            self.queue.clear();
            return Err(Some("The baskets in your sight changed.".into()));
        }
        match self.tools_next(v) {
            Ok(Some(m)) => Ok(m),
            Ok(None) => Err(None),
            Err(note) => Err(Some(note)),
        }
    }

    /// The head step's moves for this series, popping the steps already done. `Ok(None)`:
    /// the list is done. `Err(note)`: a step is impossible, and the list is dropped.
    fn tools_next(&mut self, v: &SeatView) -> Result<Option<Vec<String>>, String> {
        while let Some(head) = self.queue.first_mut() {
            match tools::step(head, v, &self.mem) {
                tools::Step::Done => {
                    self.queue.remove(0);
                }
                tools::Step::Fail(why) => {
                    let n = format!("{} could not be done: {why}.", head.name());
                    self.queue.clear();
                    return Err(n);
                }
                tools::Step::Moves(m) => return Ok(Some(self.emit(m, v))),
                tools::Step::Last(m) => {
                    self.queue.remove(0);
                    return Ok(Some(self.emit(m, v)));
                }
            }
        }
        Ok(None)
    }

    fn emit(&mut self, mut m: Vec<String>, v: &SeatView) -> Vec<String> {
        m.truncate(self.plan_max);
        self.last_plan = m.clone();
        self.last_step = i64::from(v.step);
        m
    }

    fn tools_answer(&mut self, text: &str, v: &SeatView) -> Option<Vec<String>> {
        self.retry = NOTE_NO_PLAN.to_string();
        let Some(q) = tools::parse(&straight_quotes(text), self.plan_max) else {
            self.retry =
                "Your last answer held no JSON array of steps this vocabulary knows.".into();
            return None;
        };
        let names: Vec<String> = q.iter().map(tools::Intent::name).collect();
        self.recent.push(format!(
            "{} at cell {}: {}",
            v.step,
            v.obs.cell,
            names.join(", ")
        ));
        self.last_intents = q.clone();
        self.queue = q;
        self.mem.see(v);
        self.last_baskets = Some(v.obs.baskets.len());
        self.last_trees = Some(v.obs.trees.iter().map(|t| t.remaining).collect());
        match self.tools_next(v) {
            Ok(Some(m)) => Some(m),
            Ok(None) => {
                self.retry =
                    "Your list was already done before it began: say what to do next.".into();
                None
            }
            Err(note) => {
                self.retry = note;
                None
            }
        }
    }
}

/// How an episode ended, as far as the harness is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    Done,
    Stopped,
    Refused,
}

/// One prompt to put to the model, for one seat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ask {
    pub seat: usize,
    pub system: String,
    pub user: String,
}

/// What the harness needs next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "need", rename_all = "snake_case")]
pub enum Need {
    /// Both seats' views, each its OWN.
    Views,
    /// The model's text for each prompt, in order. Independent: they may be asked at once.
    Asks { asks: Vec<Ask> },
    /// The public tutor's gesture for one seat, or the refusal (the caller counts jokers).
    Joker { seat: usize },
    /// The world's outcome of these two plans.
    Play { plans: [Vec<String>; SEATS] },
    /// The episode is over for the harness.
    End { end: End },
}

/// What the harness is fed.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "give", rename_all = "snake_case")]
pub enum Input {
    Start,
    Views {
        views: Box<[SeatView; SEATS]>,
    },
    Answers {
        answers: Vec<String>,
    },
    /// `{"action": "…"}`, or the refusal as data.
    Joker {
        result: Value,
    },
    Outcome {
        outcome: PlanOutcome,
    },
}

/// The next step, and the harness's log lines since the last one.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Next {
    #[serde(flatten)]
    pub need: Need,
    pub log: Vec<String>,
}

/// The harness's own counters — declared, never mixed into the world's score.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stats {
    pub asks: u32,
    pub asks_per_seat: [u32; SEATS],
    pub tail_replays: u32,
    /// The economy track: the decisions replayed once the budget was spent. Absent (0) off it,
    /// so a record of any other track is unchanged to the byte.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub spent_replays: u32,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

#[derive(Debug, Clone)]
enum Phase {
    Start,
    Views,
    First(Vec<usize>),
    Retry(usize),
    Joker(usize),
    JokerAsk(usize),
    Play { second: bool },
    RefusedAsk(usize),
    Ended(End),
}

/// THE DUO — two seats, their views, their plans, the world's answers.
#[derive(Debug, Clone)]
pub struct Duo {
    seats: [Seat; SEATS],
    phase: Phase,
    views: Option<[SeatView; SEATS]>,
    plans: [Option<Vec<String>>; SEATS],
    series: usize,
    log: Vec<String>,
    stop_at_verdict: bool,
    near_banked: bool,
    far_relayed: bool,
    tutor_seat: Option<usize>,
}

fn kind(e: &Event) -> &'static str {
    match e {
        Event::Harvest => "harvest",
        Event::Drop => "drop",
        Event::PickUp => "pick_up",
        Event::Relay => "relay",
        Event::BankedNear { .. } => "banked_near",
        Event::BankedFar { .. } => "banked_far",
        Event::Ended { .. } => "ended",
    }
}

impl Duo {
    /// `dry`: no model — each seat plays its first legal action (the bench's `llm-dry`).
    pub fn new(
        rules: &Rules,
        s: &Settings,
        lesson_text: &str,
        team_plan: &str,
        dry: bool,
    ) -> Result<Self, String> {
        if s.team_plan == TeamPlan::PerSeat {
            return Err(
                "team_plan per_seat: each seat holds its own plan (Duo::with_plans)".into(),
            );
        }
        Self::with_plans(rules, s, lesson_text, [team_plan, team_plan], dry)
    }

    pub fn with_plans(
        rules: &Rules,
        s: &Settings,
        lesson_text: &str,
        plans: [&str; SEATS],
        dry: bool,
    ) -> Result<Self, String> {
        s.check()?;
        if s.team_plan == TeamPlan::None && plans.iter().any(|p| !p.is_empty()) {
            return Err("team_plan none: no plan is read before the game".into());
        }
        Ok(Duo {
            seats: [0, 1].map(|i| Seat::new(rules, s, lesson_text, plans[i], i, dry)),
            tutor_seat: s.tutor_seat,
            phase: Phase::Start,
            views: None,
            plans: [None, None],
            series: 0,
            log: Vec::new(),
            stop_at_verdict: s.stop_at_verdict,
            near_banked: false,
            far_relayed: false,
        })
    }

    pub fn stats(&self) -> Stats {
        let a = [self.seats[0].asks, self.seats[1].asks];
        Stats {
            asks: a[0] + a[1],
            asks_per_seat: a,
            tail_replays: self.seats[0].tail_replays + self.seats[1].tail_replays,
            spent_replays: self.seats[0].spent_replays + self.seats[1].spent_replays,
        }
    }

    /// Feed what was needed; get what is needed next. A wrong input for the moment is an
    /// error, never a guess.
    pub fn next(&mut self, input: Input) -> Result<Next, String> {
        let need = match (self.phase.clone(), input) {
            (Phase::Start, Input::Start) => self.ask_views(),
            (Phase::Views, Input::Views { views }) => self.on_views(*views),
            (Phase::First(seats), Input::Answers { answers }) if answers.len() == seats.len() => {
                for (s, text) in seats.into_iter().zip(answers) {
                    self.plans[s] = self.seats[s].answer(&text);
                }
                self.check_plans(0)
            }
            (Phase::Retry(s), Input::Answers { answers }) if answers.len() == 1 => {
                self.plans[s] = self.seats[s].answer(&answers[0]);
                match &self.plans[s] {
                    None if self.seats[s].spent() => self.stop_spent(s),
                    None if self.seats[s].tools => self.refuse(format!(
                        "gatherer_{s}: no executable plan after retry ({})",
                        self.seats[s].retry_note()
                    )),
                    None => self.refuse(format!("gatherer_{s}: no plan twice — the seat refuses")),
                    Some(_) => self.check_plans(s + 1),
                }
            }
            (Phase::Joker(s), Input::Joker { result }) => {
                match result.get("action").and_then(Value::as_str) {
                    None if self.tutor_seat == Some(s) => self.refuse(format!(
                        "gatherer_{s}: the tutor gave no gesture ({})",
                        note_joker(&result)
                    )),
                    Some(a) => {
                        let who = if self.tutor_seat == Some(s) {
                            "tutor"
                        } else {
                            "joker"
                        };
                        self.log.push(format!("gatherer_{s}: {who} → {a}"));
                        self.plans[s] = Some(vec![a.to_string()]);
                        self.jokers(s + 1)
                    }
                    None => self.ask_again(s, &note_joker(&result), Phase::JokerAsk(s)),
                }
            }
            (Phase::JokerAsk(s), Input::Answers { answers }) if answers.len() == 1 => {
                let p = self.seats[s].answer(&answers[0]);
                match p {
                    None if self.seats[s].spent() => self.stop_spent(s),
                    Some(p) if p != ["joker"] => {
                        self.plans[s] = Some(p);
                        self.jokers(s + 1)
                    }
                    _ => self.refuse(format!("gatherer_{s}: joker refused — the seat refuses")),
                }
            }
            (Phase::Play { second }, Input::Outcome { outcome }) => {
                self.on_outcome(outcome, second)
            }
            (Phase::RefusedAsk(s), Input::Answers { answers }) if answers.len() == 1 => {
                match self.seats[s].answer(&answers[0]) {
                    None if self.seats[s].spent() => self.stop_spent(s),
                    None => self.end(End::Refused),
                    Some(p) => {
                        self.plans[s] = Some(p);
                        self.play(true)
                    }
                }
            }
            (Phase::Ended(end), _) => Need::End { end },
            (phase, input) => {
                return Err(format!("the duo did not expect {input:?} while {phase:?}"));
            }
        };
        Ok(Next {
            need,
            log: std::mem::take(&mut self.log),
        })
    }

    fn ask_views(&mut self) -> Need {
        self.phase = Phase::Views;
        Need::Views
    }

    fn end(&mut self, end: End) -> Need {
        self.phase = Phase::Ended(end);
        Need::End { end }
    }

    fn refuse(&mut self, line: String) -> Need {
        self.log.push(line);
        self.end(End::Refused)
    }

    fn stop_spent(&mut self, s: usize) -> Need {
        self.log.push(format!(
            "gatherer_{s}: call budget ({}) spent — the episode stops",
            self.seats[s].budget
        ));
        self.end(End::Stopped)
    }

    fn view(&self, s: usize) -> &SeatView {
        &self.views.as_ref().expect("views precede every decision")[s]
    }

    fn on_views(&mut self, views: [SeatView; SEATS]) -> Need {
        if views[0].done {
            return self.end(End::Done);
        }
        self.views = Some(views);
        self.plans = [None, None];
        let mut asks = Vec::new();
        let mut seats = Vec::new();
        for s in 0..SEATS {
            if self.tutor_seat == Some(s) {
                // the bench's tutor holds this seat: one gesture, asked of the world, never of the model
                self.plans[s] = Some(vec!["joker".to_string()]);
                continue;
            }
            let v = self.view(s).clone();
            match self.seats[s].decide(&v, None) {
                Decision::Plan(p) => self.plans[s] = Some(p),
                Decision::Ask(user) => {
                    asks.push(Ask {
                        seat: s,
                        system: self.seats[s].system.clone(),
                        user,
                    });
                    seats.push(s);
                }
                Decision::Spent => {}
            }
        }
        if asks.is_empty() {
            return self.check_plans(0);
        }
        self.phase = Phase::First(seats);
        Need::Asks { asks }
    }

    /// Put one note to seat `s`, then wait in `then`.
    fn ask_again(&mut self, s: usize, note: &str, then: Phase) -> Need {
        let v = self.view(s).clone();
        match self.seats[s].decide(&v, Some(note)) {
            Decision::Ask(user) => {
                self.phase = then;
                Need::Asks {
                    asks: vec![Ask {
                        seat: s,
                        system: self.seats[s].system.clone(),
                        user,
                    }],
                }
            }
            Decision::Spent => self.stop_spent(s),
            Decision::Plan(p) => {
                // the dry seat (it never fails, so it never gets here), or the economy track's
                // replay of the seat's last decision once its budget is spent
                self.plans[s] = Some(p);
                self.jokers(s + 1)
            }
        }
    }

    /// A seat with no plan is asked once more; then it refuses.
    fn check_plans(&mut self, from: usize) -> Need {
        for s in from..SEATS {
            if self.plans[s].is_none() {
                if self.seats[s].spent() {
                    // the economy track: the budget ran out on an answer that held no plan —
                    // the seat's last decision is replayed, or the episode stops
                    let v = self.view(s).clone();
                    match self.seats[s].replay_last(&v) {
                        Some(plan) => {
                            self.plans[s] = Some(plan);
                            continue;
                        }
                        None => return self.stop_spent(s),
                    }
                }
                let note = self.seats[s].retry_note().to_string();
                return self.ask_again(s, &note, Phase::Retry(s));
            }
        }
        self.jokers(0)
    }

    /// 🃏 `["joker"]`: the seat asks the public tutor for ONE step.
    fn jokers(&mut self, from: usize) -> Need {
        for s in from..SEATS {
            if self.plans[s].as_deref() == Some(&["joker".to_string()][..]) {
                self.phase = Phase::Joker(s);
                return Need::Joker { seat: s };
            }
        }
        self.play(false)
    }

    fn play(&mut self, second: bool) -> Need {
        self.phase = Phase::Play { second };
        let p = |s: usize| {
            self.plans[s]
                .clone()
                .expect("every seat holds a plan before the world plays")
        };
        Need::Play {
            plans: [p(0), p(1)],
        }
    }

    fn on_outcome(&mut self, out: PlanOutcome, second: bool) -> Need {
        if out.ticks == 0 {
            if let Some(r) = &out.refusal {
                if second {
                    return self.refuse("refused twice — the seat refuses".into());
                }
                if let Some(s) = refused_seat(r) {
                    if self.tutor_seat == Some(s) {
                        // the tutor is never asked: its gesture refused is the harness's fault, said
                        return self.refuse(format!(
                            "gatherer_{s}: the tutor's gesture was refused ({})",
                            refusal_name(r)
                        ));
                    }
                    self.log.push(format!(
                        "gatherer_{s}: refused by the world ({}) plan={} — asked once more",
                        refusal_name(r),
                        json(self.plans[s].as_ref().expect("played"))
                    ));
                    return self.ask_again(s, &note_refused(r), Phase::RefusedAsk(s));
                }
            }
        }
        let step = self.view(0).step;
        let kinds: Vec<&str> = out.events.iter().map(kind).collect();
        self.log
            .push(format!("tick {step}→+{} {}", out.ticks, kinds.join(" ")));
        for e in &out.events {
            let fruit = match e {
                Event::BankedNear { fruit } => {
                    self.near_banked = true;
                    *fruit
                }
                Event::BankedFar { fruit, relayed } => {
                    self.far_relayed |= *relayed > 0;
                    *fruit
                }
                _ => 0,
            };
            for seat in &mut self.seats {
                seat.credit(fruit);
            }
        }
        self.series += 1;
        if out.done || self.series >= SERIES_MAX {
            return self.end(End::Done);
        }
        if self.stop_at_verdict && self.near_banked && self.far_relayed {
            self.log.push("verdict won — the declared stop".into());
            return self.end(End::Done);
        }
        self.ask_views()
    }
}

fn refusal_name(r: &Refusal) -> &'static str {
    match r {
        Refusal::Over => "over",
        Refusal::UnknownAction { .. } => "unknown_action",
        Refusal::Illegal { .. } => "illegal",
        Refusal::PlanLength { .. } => "plan_length",
        Refusal::NoSuchSeat { .. } => "no_such_seat",
    }
}

fn refused_seat(r: &Refusal) -> Option<usize> {
    match r {
        Refusal::UnknownAction { seat, .. }
        | Refusal::Illegal { seat, .. }
        | Refusal::NoSuchSeat { seat } => Some(*seat),
        Refusal::Over | Refusal::PlanLength { .. } => None,
    }
}

/// What [`play_local`] reports, beside the world's own score and replay.
#[derive(Debug, Clone, Serialize)]
pub struct LocalEnd {
    pub end: End,
    pub stats: Stats,
    /// `[tick, seat]` per joker given — the scorecard's count.
    pub jokers_given: Vec<[u32; 2]>,
}

/// The duo against a LOCAL game, with a synchronous model: `ask(seat, system, user)` is
/// the player's model (`None` for a seat = the dry seat), `record(plans, outcome)` sees
/// every series the world played, `log` every harness line. The player's own machine
/// (`gatherelay play`) runs exactly this.
// The adapter's whole contract — the game, the declared harness, the model and two sinks —
// is these arguments; a struct would only rename them.
#[allow(clippy::too_many_arguments)]
pub fn play_local(
    game: &mut Game,
    rules: &Rules,
    s: &Settings,
    lesson_text: &str,
    team_plan: &str,
    dry: bool,
    mut ask: impl FnMut(&Ask) -> Result<String, String>,
    record: impl FnMut(&[Vec<String>; SEATS], &PlanOutcome),
    log: impl FnMut(&str),
) -> Result<LocalEnd, String> {
    let duo = Duo::new(rules, s, lesson_text, team_plan, dry)?;
    let one_by_one = |asks: &[Ask]| asks.iter().map(&mut ask).collect();
    drive_local(game, s, duo, one_by_one, record, log)
}

/// [`play_local`] whose model answers every seat of one decision together, as the page does:
/// `ask_all` returns one answer per ask, in the order of the asks.
#[allow(clippy::too_many_arguments)]
pub fn play_local_together(
    game: &mut Game,
    rules: &Rules,
    s: &Settings,
    lesson_text: &str,
    team_plan: &str,
    dry: bool,
    ask_all: impl FnMut(&[Ask]) -> Result<Vec<String>, String>,
    record: impl FnMut(&[Vec<String>; SEATS], &PlanOutcome),
    log: impl FnMut(&str),
) -> Result<LocalEnd, String> {
    let duo = Duo::new(rules, s, lesson_text, team_plan, dry)?;
    drive_local(game, s, duo, ask_all, record, log)
}

#[allow(clippy::too_many_arguments)]
pub fn play_local_with_plans(
    game: &mut Game,
    rules: &Rules,
    s: &Settings,
    lesson_text: &str,
    plans: [&str; SEATS],
    dry: bool,
    mut ask: impl FnMut(&Ask) -> Result<String, String>,
    record: impl FnMut(&[Vec<String>; SEATS], &PlanOutcome),
    log: impl FnMut(&str),
) -> Result<LocalEnd, String> {
    let duo = Duo::with_plans(rules, s, lesson_text, plans, dry)?;
    let one_by_one = |asks: &[Ask]| asks.iter().map(&mut ask).collect();
    drive_local(game, s, duo, one_by_one, record, log)
}

/// [`play_local_with_plans`], each decision's seats answered together.
#[allow(clippy::too_many_arguments)]
pub fn play_local_with_plans_together(
    game: &mut Game,
    rules: &Rules,
    s: &Settings,
    lesson_text: &str,
    plans: [&str; SEATS],
    dry: bool,
    ask_all: impl FnMut(&[Ask]) -> Result<Vec<String>, String>,
    record: impl FnMut(&[Vec<String>; SEATS], &PlanOutcome),
    log: impl FnMut(&str),
) -> Result<LocalEnd, String> {
    let duo = Duo::with_plans(rules, s, lesson_text, plans, dry)?;
    drive_local(game, s, duo, ask_all, record, log)
}

fn drive_local(
    game: &mut Game,
    s: &Settings,
    mut duo: Duo,
    mut ask_all: impl FnMut(&[Ask]) -> Result<Vec<String>, String>,
    mut record: impl FnMut(&[Vec<String>; SEATS], &PlanOutcome),
    mut log: impl FnMut(&str),
) -> Result<LocalEnd, String> {
    let mut jokers_given = Vec::new();
    let mut input = Input::Start;
    loop {
        let next = duo.next(input)?;
        for l in &next.log {
            log(l);
        }
        input = match next.need {
            Need::Views => Input::Views {
                views: Box::new([0, 1].map(|i| game.observe(i).expect("seats 0 and 1 exist"))),
            },
            Need::Asks { asks } => Input::Answers {
                answers: ask_all(&asks)?,
            },
            Need::Joker { seat } if s.tutor_seat == Some(seat) => Input::Joker {
                // the tutor's seat: its gestures are no jokers, and no budget counts them
                result: match game.joker(seat) {
                    Ok(a) => serde_json::json!({ "action": a }),
                    Err(r) => serde_json::to_value(&r).expect("a refusal serialises"),
                },
            },
            Need::Joker { seat } => Input::Joker {
                result: if jokers_given.len() as u32 >= s.jokers {
                    serde_json::json!({"refused": "jokers_spent", "used": jokers_given.len(), "budget": s.jokers})
                } else {
                    match game.joker(seat) {
                        Ok(a) => {
                            let step = u32::from(game.observe(seat).expect("seat exists").step);
                            jokers_given.push([step, seat as u32]);
                            serde_json::json!({ "action": a })
                        }
                        Err(r) => serde_json::to_value(&r).expect("a refusal serialises"),
                    }
                },
            },
            Need::Play { plans } => {
                let out = game.run_plans([&plans[0], &plans[1]]);
                record(&plans, &out);
                Input::Outcome { outcome: out }
            }
            Need::End { end } => {
                return Ok(LocalEnd {
                    end,
                    stats: duo.stats(),
                    jokers_given,
                });
            }
        };
    }
}

mod tools;

#[cfg(test)]
mod tests;

use serde_json::Value;

use crate::play::SeatView;

/// Where a `go` walks to — always something the seat picked in its OWN view.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Target {
    /// The i-th tree of the seat's `trees` list. The list is sorted by offset, and both trees
    /// move together in the view, so the index names the same tree all episode long.
    Tree(usize),
    Camp,
    /// Beside the nearest teammate in sight.
    Teammate,
    /// The nearest basket in sight.
    Basket,
    /// A cell relative to the seat when the step began — kept up to date by its own moves.
    Rel(i32, i32),
}

/// What a `wait` holds for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Until {
    BasketHere,
    BasketSeen,
    TeammateNear,
    Ticks,
}

/// One step of a tools answer.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Intent {
    /// An action name, played once (the world judges it).
    Act(String),
    Go(Target),
    Harvest {
        tree: usize,
        done: bool,
    },
    /// The basket expected at this offset — kept up to date by the seat's own moves.
    PickUp {
        dx: i32,
        dy: i32,
        done: bool,
    },
    Bank {
        done: bool,
    },
    Wait {
        until: Until,
        left: u32,
        max: u32,
        anchor: Option<u16>,
        off: bool,
    },
}

/// The longest a `wait` may hold.
pub(super) const WAIT_MAX: u32 = 50;

impl Intent {
    /// The step as the model wrote it — for its own memory and for a failure's note.
    pub(super) fn name(&self) -> String {
        match self {
            Intent::Act(a) => a.clone(),
            Intent::Go(Target::Tree(i)) => format!("go tree {i}"),
            Intent::Go(Target::Camp) => "go camp".into(),
            Intent::Go(Target::Teammate) => "go teammate".into(),
            Intent::Go(Target::Basket) => "go basket".into(),
            Intent::Go(Target::Rel(dx, dy)) => format!("go [{dx},{dy}]"),
            Intent::Harvest { tree, .. } => format!("harvest {tree}"),
            Intent::PickUp { dx, dy, .. } => format!("pick_up [{dx},{dy}]"),
            Intent::Bank { .. } => "bank".into(),
            Intent::Wait { until, max, .. } => format!("wait {until:?} max {max}"),
        }
    }

    /// The seat walked one step `m` while this was the head: offsets follow it.
    pub(super) fn moved(&mut self, m: &str) {
        let (mx, my) = delta(m);
        match self {
            Intent::Go(Target::Rel(dx, dy)) | Intent::PickUp { dx, dy, .. } => {
                *dx -= mx;
                *dy -= my;
            }
            _ => {}
        }
    }

    /// Ticks passed while this was the head.
    pub(super) fn ticked(&mut self, n: u32) {
        if let Intent::Wait { left, .. } = self {
            *left = left.saturating_sub(n);
        }
    }

    /// Does this step already look at the baskets? Then a basket appearing is its own business,
    /// not a reason to interrupt it.
    pub(super) fn watches_baskets(&self) -> bool {
        matches!(
            self,
            Intent::Go(Target::Basket)
                | Intent::PickUp { .. }
                | Intent::Wait {
                    until: Until::BasketHere | Until::BasketSeen,
                    ..
                }
        )
    }
}

fn delta(m: &str) -> (i32, i32) {
    match m {
        "up" => (0, -1),
        "down" => (0, 1),
        "left" => (-1, 0),
        "right" => (1, 0),
        _ => (0, 0),
    }
}

fn opposite(m: &str) -> &'static str {
    match m {
        "up" => "down",
        "down" => "up",
        "left" => "right",
        _ => "left",
    }
}

/// The moves from here to `(dx, dy)`: across first, then along — always legal.
fn toward(dx: i32, dy: i32) -> Vec<String> {
    let mut m = Vec::new();
    let h = if dx > 0 { "right" } else { "left" };
    let v = if dy > 0 { "down" } else { "up" };
    m.extend(std::iter::repeat_n(
        h.to_string(),
        dx.unsigned_abs() as usize,
    ));
    m.extend(std::iter::repeat_n(
        v.to_string(),
        dy.unsigned_abs() as usize,
    ));
    m
}

/// The last top-level JSON array in the answer, whatever it holds.
pub(super) fn last_json_array(text: &str) -> Option<Vec<Value>> {
    let mut found = None;
    let mut i = 0;
    while let Some(k) = text[i..].find('[') {
        let at = i + k;
        let mut it = serde_json::Deserializer::from_str(&text[at..]).into_iter::<Value>();
        match it.next() {
            Some(Ok(Value::Array(a))) => {
                found = Some(a);
                i = at + it.byte_offset();
            }
            _ => i = at + 1,
        }
    }
    found
}

fn pair(v: &Value) -> Option<(i32, i32)> {
    let a = v.as_array()?;
    if a.len() != 2 {
        return None;
    }
    Some((
        i32::try_from(a[0].as_i64()?).ok()?,
        i32::try_from(a[1].as_i64()?).ok()?,
    ))
}

fn index(v: &Value) -> Option<usize> {
    usize::try_from(v.as_u64()?).ok()
}

/// The model's answer as steps, or `None` — any step this vocabulary does not know fails the
/// whole answer (the seat is asked once more), never silently dropped.
pub(super) fn parse(text: &str, cap: usize) -> Option<Vec<Intent>> {
    let raw = last_json_array(text)?;
    if raw.is_empty() || raw.len() > cap {
        return None;
    }
    raw.iter().map(one).collect()
}

fn one(v: &Value) -> Option<Intent> {
    if let Some(s) = v.as_str() {
        return Some(match s {
            "bank" => Intent::Bank { done: false },
            "wait" => Intent::Wait {
                until: Until::Ticks,
                left: 1,
                max: 1,
                anchor: None,
                off: false,
            },
            a => Intent::Act(a.to_string()),
        });
    }
    let o = v.as_object()?;
    if let Some(g) = o.get("go") {
        let t = match g {
            Value::String(s) if s == "camp" => Target::Camp,
            Value::String(s) if s == "teammate" => Target::Teammate,
            Value::String(s) if s == "basket" => Target::Basket,
            Value::Object(t) => Target::Tree(index(t.get("tree")?)?),
            other => {
                let (dx, dy) = pair(other)?;
                Target::Rel(dx, dy)
            }
        };
        return Some(Intent::Go(t));
    }
    if let Some(t) = o.get("harvest") {
        return Some(Intent::Harvest {
            tree: index(t)?,
            done: false,
        });
    }
    if let Some(p) = o.get("pick_up") {
        let (dx, dy) = pair(p)?;
        return Some(Intent::PickUp {
            dx,
            dy,
            done: false,
        });
    }
    if let Some(w) = o.get("wait") {
        let max = match o.get("max") {
            Some(m) => u32::try_from(m.as_u64()?).ok()?,
            None => 20,
        }
        .clamp(1, WAIT_MAX);
        let (until, max) = match w {
            Value::String(s) if s == "basket_here" => (Until::BasketHere, max),
            Value::String(s) if s == "basket_seen" => (Until::BasketSeen, max),
            Value::String(s) if s == "teammate_near" => (Until::TeammateNear, max),
            n => (
                Until::Ticks,
                u32::try_from(n.as_u64()?).ok()?.clamp(1, WAIT_MAX),
            ),
        };
        return Some(Intent::Wait {
            until,
            left: max,
            max,
            anchor: None,
            off: false,
        });
    }
    None
}

/// What the head step does on this view.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Step {
    /// Already true: the next step.
    Done,
    /// Impossible: the reason, for the model.
    Fail(String),
    /// These moves this series; the step stays at the head.
    Moves(Vec<String>),
    /// These moves, and the step is over once they are played.
    Last(Vec<String>),
}

/// What the seat remembers of the world beyond its view — only what it saw itself.
#[derive(Debug, Clone, Default)]
pub(super) struct Memory {
    /// The camp's cell, once the seat stood on it: under `InVisionOnly`, the camp reads
    /// `(0,0)` and `0` both on it and out of sight.
    pub(super) camp_cell: Option<u16>,
    pub(super) last_camp_dist: Option<u16>,
    pub(super) last_cell: Option<u16>,
}

impl Memory {
    pub(super) fn see(&mut self, v: &SeatView) {
        let o = &v.obs;
        if self.last_cell.is_none() && o.camp_dist == 0 {
            self.camp_cell = Some(o.cell); // the episode starts on the camp
        }
        if self.last_camp_dist == Some(1) && o.camp_dist == 0 && self.last_cell != Some(o.cell) {
            self.camp_cell = Some(o.cell); // one step onto it
        }
        self.last_camp_dist = Some(o.camp_dist);
        self.last_cell = Some(o.cell);
    }

    fn on_camp(&self, v: &SeatView) -> Option<bool> {
        if v.obs.camp_dist > 0 {
            Some(false)
        } else if self.camp_cell == Some(v.obs.cell) {
            Some(true)
        } else {
            None
        }
    }
}

fn dist(dx: i32, dy: i32) -> i32 {
    dx.abs() + dy.abs()
}

/// The head step against the live view.
pub(super) fn step(i: &mut Intent, v: &SeatView, mem: &Memory) -> Step {
    let o = &v.obs;
    let carrying = o.carrying.is_some();
    let legal = |a: &str| v.legal.iter().any(|l| l == a);
    match i {
        Intent::Act(a) => {
            if legal(a) {
                Step::Last(vec![a.clone()])
            } else {
                Step::Fail(format!(
                    "{a} is not legal here (legal: {})",
                    v.legal.join(", ")
                ))
            }
        }
        Intent::Go(Target::Tree(t)) => match o.trees.get(*t) {
            None => Step::Fail(format!("you have no tree {t} (you see {})", o.trees.len())),
            Some(tr) if tr.dx == 0 && tr.dy == 0 => Step::Done,
            Some(tr) => Step::Moves(toward(i32::from(tr.dx), i32::from(tr.dy))),
        },
        Intent::Go(Target::Camp) => match mem.on_camp(v) {
            Some(true) => Step::Done,
            Some(false) => Step::Moves(toward(i32::from(o.camp.dx), i32::from(o.camp.dy))),
            None => Step::Fail("the camp is out of your sight".into()),
        },
        Intent::Go(Target::Teammate) => {
            match o
                .teammates
                .iter()
                .map(|t| (i32::from(t.dx), i32::from(t.dy)))
                .min_by_key(|&(x, y)| dist(x, y))
            {
                None => Step::Fail("no teammate in your sight".into()),
                Some((x, y)) if dist(x, y) <= 1 => Step::Done,
                Some((x, y)) => {
                    let mut m = toward(x, y);
                    m.pop(); // beside it
                    Step::Moves(m)
                }
            }
        }
        Intent::Go(Target::Basket) => {
            match o
                .baskets
                .iter()
                .map(|b| (i32::from(b.dx), i32::from(b.dy)))
                .min_by_key(|&(x, y)| dist(x, y))
            {
                None => Step::Fail("no basket in your sight".into()),
                Some((0, 0)) => Step::Done,
                Some((x, y)) => Step::Moves(toward(x, y)),
            }
        }
        Intent::Go(Target::Rel(dx, dy)) => {
            if *dx == 0 && *dy == 0 {
                Step::Done
            } else {
                Step::Moves(toward(*dx, *dy))
            }
        }
        Intent::Harvest { tree, done } => {
            if carrying {
                return if *done {
                    Step::Done
                } else {
                    Step::Fail("your hands are full".into())
                };
            }
            match o.trees.get(*tree) {
                None => Step::Fail(format!(
                    "you have no tree {tree} (you see {})",
                    o.trees.len()
                )),
                Some(tr) if tr.dx == 0 && tr.dy == 0 => {
                    if legal("harvest") {
                        *done = true;
                        Step::Moves(vec!["harvest".into()])
                    } else {
                        Step::Fail(format!("tree {tree} gives you nothing to harvest now"))
                    }
                }
                Some(tr) => Step::Moves(toward(i32::from(tr.dx), i32::from(tr.dy))),
            }
        }
        Intent::PickUp { dx, dy, done } => {
            if carrying {
                return if *done {
                    Step::Done
                } else {
                    Step::Fail("your hands are full".into())
                };
            }
            // the basket meant: the one in sight nearest to where it was expected
            let near = o
                .baskets
                .iter()
                .map(|b| (i32::from(b.dx), i32::from(b.dy)))
                .filter(|&(x, y)| dist(x - *dx, y - *dy) <= 1)
                .min_by_key(|&(x, y)| dist(x - *dx, y - *dy));
            match near {
                None => Step::Fail(format!("no basket at [{dx},{dy}] any more")),
                Some((0, 0)) => {
                    (*dx, *dy) = (0, 0);
                    if legal("pick_up") {
                        *done = true;
                        Step::Moves(vec!["pick_up".into()])
                    } else {
                        Step::Fail("pick_up is not legal here".into())
                    }
                }
                Some((x, y)) => {
                    (*dx, *dy) = (x, y);
                    Step::Moves(toward(x, y))
                }
            }
        }
        Intent::Bank { done } => {
            if !carrying {
                return if *done {
                    Step::Done
                } else {
                    Step::Fail("you carry nothing".into())
                };
            }
            match mem.on_camp(v) {
                Some(true) if legal("drop") => {
                    *done = true;
                    Step::Moves(vec!["drop".into()])
                }
                Some(true) => Step::Fail("you cannot deposit here".into()),
                Some(false) => Step::Moves(toward(i32::from(o.camp.dx), i32::from(o.camp.dy))),
                None => Step::Fail("the camp is out of your sight".into()),
            }
        }
        Intent::Wait {
            until,
            left,
            max,
            anchor,
            off,
        } => {
            let home = *anchor.get_or_insert(o.cell);
            let away = o.cell != home;
            // what is checked is checked FROM the anchor: one step off, the anchor is behind
            let (ax, ay) = if away { delta(opposite("up")) } else { (0, 0) };
            let met = match until {
                Until::BasketHere => o
                    .baskets
                    .iter()
                    .any(|b| (i32::from(b.dx), i32::from(b.dy)) == (ax, ay)),
                Until::BasketSeen => !o.baskets.is_empty(),
                Until::TeammateNear => o
                    .teammates
                    .iter()
                    .any(|t| dist(i32::from(t.dx) - ax, i32::from(t.dy) - ay) <= 1),
                Until::Ticks => false,
            };
            if met {
                // met while one step off: step back home, and the wait is over — two seats
                // holding out of phase would otherwise never be home together
                return if away {
                    Step::Last(vec![opposite("up").into()])
                } else {
                    Step::Done
                };
            }
            if *left == 0 {
                return if *until == Until::Ticks && !away {
                    Step::Done
                } else if away {
                    Step::Moves(vec![opposite("up").into()])
                } else {
                    Step::Fail(format!("you waited {max} ticks and it did not happen"))
                };
            }
            // the world has no no-op: hold by one step off and back (a wall makes it a true hold)
            if away {
                Step::Moves(vec![opposite("up").into()])
            } else {
                *off = true;
                Step::Moves(vec!["up".into()])
            }
        }
    }
}

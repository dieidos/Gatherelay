//! `assets/replay_player.html` is 700 lines of markup and JavaScript that no
//! compiler reads, shipped by `include_str!` and by a runtime read. Every claim
//! it makes about itself — that a label has a translation, that a toggle knows
//! the file names the bench writes — held only as long as someone remembered.

const PLAYER: &str = include_str!("../assets/replay_player.html");

/// Every `key` in `attr="key"` occurrence of `attr`, in order.
fn keys_used(attr: &str) -> Vec<String> {
    let needle = format!("{attr}=\"");
    PLAYER
        .match_indices(&needle)
        .filter_map(|(at, _)| {
            let rest = &PLAYER[at + needle.len()..];
            rest.find('"').map(|end| rest[..end].to_string())
        })
        .collect()
}

/// Every literal key handed to `tr('…')` from the script.
fn keys_from_script() -> Vec<String> {
    let mut out = Vec::new();
    for quote in ['\'', '"'] {
        let needle = format!("tr({quote}");
        for (at, _) in PLAYER.match_indices(&needle) {
            let rest = &PLAYER[at + needle.len()..];
            if let Some(end) = rest.find(quote) {
                let key = &rest[..end];
                // A key is an identifier; anything else is a false positive.
                if !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    out.push(key.to_string());
                }
            }
        }
    }
    out
}

fn paint_tempo() -> &'static str {
    let at = PLAYER
        .find("function paintTempo(")
        .expect("`paintTempo` is gone");
    let end = PLAYER[at..]
        .find("\n  }\n")
        .map(|o| at + o)
        .unwrap_or(PLAYER.len());
    &PLAYER[at..end]
}

fn table(lang: &str) -> &'static str {
    let start = PLAYER
        .find(&format!("{lang}:{{"))
        .unwrap_or_else(|| panic!("the player has no I18N.{lang} table at all"));
    let rest = &PLAYER[start..];
    let end = rest
        .find("\n    }")
        .unwrap_or_else(|| panic!("could not find the end of the I18N.{lang} table"));
    &rest[..end]
}

/// Does `body` define `key` — as a WHOLE key, not as the tail of another?
fn defines(body: &str, key: &str) -> bool {
    // `key:` / `key :` bare, or `'key':` quoted (`'call-risen-learning':[…]`).
    for form in [format!("{key}:"), format!("{key} :")] {
        for (at, _) in body.match_indices(&form) {
            let before = body[..at].chars().next_back();
            // A bare key must not continue an identifier to its left.
            if !before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                return true;
            }
        }
    }
    body.contains(&format!("'{key}':")) || body.contains(&format!("\"{key}\":"))
}

#[test]
fn every_i18n_key_the_markup_asks_for_is_translated_in_both_languages() {
    let fr = table("fr");
    let en = table("en");
    let mut missing: Vec<String> = Vec::new();

    let asked: Vec<(String, String)> = keys_used("data-i18n")
        .into_iter()
        .map(|k| (k, "data-i18n".to_string()))
        .chain(
            keys_used("data-i18n-title")
                .into_iter()
                .map(|k| (k, "data-i18n-title".to_string())),
        )
        .chain(
            keys_from_script()
                .into_iter()
                .map(|k| (k, "tr(..) in the script".to_string())),
        )
        .collect();

    for (key, where_from) in asked {
        if !defines(fr, &key) {
            missing.push(format!("fr: {key} (asked for by {where_from})"));
        }
        if !defines(en, &key) {
            missing.push(format!("en: {key} (asked for by {where_from})"));
        }
    }

    assert!(
        missing.is_empty(),
        "the player asks for translations it does not have — `tr()` returns the \
         KEY on a miss and `applyLang` writes it into the element, so each of these \
         renders as its own raw identifier, in both languages:\n  {}",
        missing.join("\n  ")
    );
}

/// The markup asks for at least a few keys — otherwise the test above passes by
/// finding nothing, which is the failure mode of every "for each X" guard.
#[test]
fn the_guard_above_actually_looked_at_something() {
    let asked = keys_used("data-i18n").len()
        + keys_used("data-i18n-title").len()
        + keys_from_script().len();
    assert!(
        keys_from_script().len() >= 2,
        "no `tr('…')` key found in the script — the widened guard is reading \
         nothing, which is the state it was widened to leave behind"
    );
    assert!(
        asked >= 10,
        "only {asked} i18n keys found in the markup — the completeness guard is \
         reading nothing, and a guard that reads nothing is green forever"
    );
}

/// Combos are padded with `null` to the widest label, and `null` matches anything.
/// A native combo `[sarsa, small, classic, null]` therefore matched the selection
/// `[sarsa, small, classic, call-aimer]`, and `findIndex` returned it FIRST: the
/// taught replay could not be selected at all — clicking its axis value re-showed
/// the native one, HUD, aura and verdict included. Found by driving the page, not
/// by reading it.
///
/// The rule was `!exact && !anywhere`: a value that existed ANYWHERE stayed
/// clickable, and the click kept it while moving the OTHER axes to the nearest
/// replay. On screen, picking the elder's row and then the fog jumped back to the
/// first model — *the buttons looked wired to each other.* A button is now live
/// if and only if the replay it names exists.
#[test]
fn a_button_with_no_replay_behind_it_is_disabled() {
    // Anchored on the exact expression, not on the first `b.disabled=` in the file:
    // that one belongs to the empty-bundle branch, and the guard passed on it while
    // saying something about the other.
    assert!(
        PLAYER.contains("b.disabled=idx<0"),
        "an axis button is enabled on something other than the existence of ITS \
         replay. The grid is sparse — the elder does not run every cell — and a \
         value with no replay behind it must grey out, never carry the reader \
         somewhere else"
    );
    assert!(
        !PLAYER.contains("!exact&&!anywhere"),
        "the old rule is back: a value that exists ANYWHERE stays clickable, and \
         the click moves the other axes"
    );
    // And the CLICK HANDLER refuses rather than repairing. Scoped to the handler:
    // `rebuildAll` legitimately falls back to the nearest combo — toggling changes
    // the whole bundle, so SOMETHING must end up selected — and a guard written
    // against the whole file would call that legitimate fallback a defect.
    let at = PLAYER
        .find("b.onclick=")
        .expect("the axis buttons no longer have a click handler");
    let handler = &PLAYER[at..at + 400];
    assert!(
        handler.contains("if(idx<0)return;"),
        "the axis click handler no longer refuses an absent replay. It used to \
         keep the clicked value and move the OTHER axes to the nearest one, which \
         is what made the buttons look wired to each other"
    );
}

#[test]
fn the_selection_prefers_an_exact_combo_over_a_padded_one() {
    let at = PLAYER
        .find("function comboIndex(")
        .expect("the player no longer has a comboIndex — the selection moved");
    let body = &PLAYER[at..at + 400];
    assert!(
        body.contains("const exact="),
        "`comboIndex` returns the first WILDCARD match again. A padded axis then \
         outranks the value it stands in for, and every taught replay becomes \
         unselectable while its native twin answers in its place"
    );
}

/// `record_greedy_iql` writes `consulted` on every agent of every frame it
/// records, so a `consulted===false` branch fires on every gatherer of every
/// native replay — while MAPPO, recorded by the other recorder, carries no field
/// and draws nothing. *The distinction reads as a result and is an artefact of
/// which recorder ran.*
#[test]
fn the_aura_never_draws_on_a_false_provenance() {
    let code: String = PLAYER
        .lines()
        .map(|l| match l.trim_start().starts_with("//") {
            true => "",
            false => l,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !code.contains("consulted===false") && !code.contains("consulted === false"),
        "the player draws something on `consulted===false`. Every tabular replay \
         carries that field on every agent of every frame, so the mark would appear \
         on every native arm — a ring that says 'the master stayed silent' where no \
         master was ever asked"
    );
}

/// `consulted` is a set that is added to and never subtracted from: a rain fired
/// on it would fall at every re-pass over a key the elder once touched. The
/// `answered` field is true on the SINGLE tick of the reply — computed on the Rust
/// side from a rising edge of the call counter.
#[test]
fn the_gold_rain_reads_the_event_and_not_the_state() {
    let at = PLAYER
        .find("if(i!==rainedAt){")
        .expect("the rain emitter is gone");
    let end = PLAYER[at..]
        .find("fireworks.push({")
        .map(|o| at + o + 400)
        .unwrap_or(PLAYER.len())
        .min(PLAYER.len());
    let body = &PLAYER[at..end];
    assert!(
        body.contains("ag[k].answered!==true"),
        "the rain does not read `answered`. On `consulted` it would fall at \
         every re-pass over a formerly answered key — a state read as an instant"
    );
    assert!(
        body.contains("ag[k].taught!==true"),
        "the rain does not read `taught`: the lesson decides with no grain falling"
    );
    assert!(!body.contains("consulted"), "guard failed");
}

#[test]
fn the_gold_rain_falls_from_above() {
    let at = PLAYER
        .find("if(i!==rainedAt){")
        .expect("the emitter is gone");
    let end = PLAYER[at..]
        .find("fireworks.push({")
        .map(|o| at + o + 400)
        .unwrap_or(PLAYER.len())
        .min(PLAYER.len());
    let body = &PLAYER[at..end];
    let vy = body
        .split("vy:")
        .nth(1)
        .expect("the rain emitter has no vertical velocity left");
    assert!(
        !vy.trim_start().starts_with('-'),
        "the rain no longer falls: `vy` must be POSITIVE at birth. The camp's bursts          rise (`vy: … -1.5`); this one comes down, and that is the narrative          choice — the deus ex machina, the hand that descends"
    );
    assert!(
        body.contains("y:ay-cell*"),
        "the rain is no longer born above the gatherer"
    );
}

#[test]
fn rewinding_also_rewinds_what_triggers_the_particles() {
    let at = PLAYER
        .find("'gr-restart').onclick")
        .expect("the ↻ button is gone");
    let body = &PLAYER[at..at + 200];
    for needle in ["prevBanked=", "rainedAt=-1"] {
        assert!(
            body.contains(needle),
            "`↻` does not reset `{needle}`: after one click, not a single \
             particle falls in the whole replay"
        );
    }
}

#[test]
fn the_particles_are_integrated_in_seconds() {
    assert!(
        PLAYER.contains("p.x+=p.vx*dtp;"),
        "the particle integrator is back to px-per-frame"
    );
    assert!(
        PLAYER.contains("dtp=Math.min(3,"),
        "the step is no longer bounded: a tab brought back to the foreground \
         yields a `dt` of one second, which would teleport the whole burst"
    );
}

#[test]
fn folding_hides_the_axes_and_never_the_stats() {
    assert!(
        PLAYER.contains("#gr-panel.folded #gr-switches{display:none}"),
        "the wheel no longer hides the axes"
    );
    assert!(
        !PLAYER.contains("#gr-panel.folded #gr-result"),
        "a rule hides the result bar when the panel is folded"
    );
    // The bar is a SIBLING of the panel, not its child.
    let panel = PLAYER.find("<div id=\"gr-panel\"").expect("panneau absent");
    let switches = PLAYER
        .find("<div id=\"gr-switches\">")
        .expect("axes absents");
    let result = PLAYER
        .find("<div id=\"gr-result\">")
        .expect("bande absente");
    let closes = PLAYER[switches..]
        .find("</div>")
        .map(|o| switches + o)
        .unwrap();
    assert!(
        panel < switches && closes < result,
        "`#gr-result` is still INSIDE `#gr-panel` — folding would carry it off with the axes"
    );
}

#[test]
fn the_stats_bar_reads_the_arms_exam_when_the_film_carries_one() {
    let at = PLAYER
        .find("function showResult(")
        .expect("`showResult` is gone");
    let end = PLAYER[at..]
        .find(
            "
  }
",
        )
        .map(|o| at + o)
        .unwrap_or(PLAYER.len());
    let body = &PLAYER[at..end];
    assert!(
        body.contains("hdr.exam") && body.contains("ex.far_relayed"),
        "the banner no longer reads the exam verdict the header carries: it \
         would describe the filmed episode, which on a tutoring film is a training run"
    );
    assert!(
        !body.contains("relays:RESULTS[i].relays"),
        "the banner still borrows `relays`/`steps` from the film while announcing          the exam: one line, two sources"
    );
    assert!(
        body.contains("gr-scope-lab") && body.contains("tr('at_exam')"),
        "the banner no longer NAMES what it describes — and the bottom bar uses          the same words for something else"
    );
}

#[test]
fn the_manner_that_works_comes_first() {
    let at = PLAYER.find("const RANK={").expect("`RANK` a disparu");
    let body = &PLAYER[at..PLAYER[at..].find("};").map(|o| at + o).unwrap()];
    let call = body
        .find("'call-aimer':")
        .expect("`call-aimer` has no rank left — its order falls back to the filename's");
    let lesson = body.find("lesson:").expect("`lesson` has no rank left");
    assert!(call < lesson, "the manner that WORKS no longer comes first");
}

/// The rain says *where* and *when* an instant falls; the eye does not total.
/// Yet it is the total that carries the point: clustered at the start and then
/// nothing (the master withdraws), or continuous end to end (she never stops
/// being lost). One mark per frame, **no threshold** — it is the data, one pixel
/// per image.
#[test]
fn the_tempo_ribbon_is_built_from_the_data_and_hidden_without_it() {
    assert!(
        PLAYER.contains("paintTempo();"),
        "the ribbon is no longer built when a replay loads"
    );
    let body = paint_tempo();
    assert!(
        body.contains("a.answered===true"),
        "the ribbon no longer reads the `answered` event"
    );
    assert!(body.contains("a.taught===true"), "guard failed");
    assert!(
        body.contains("if(!porte)") && body.contains("display='none'"),
        "the ribbon no longer hides on a replay without the field: an empty ribbon \
         would read as « she was never helped » where the truth is « nobody \
         was watching »"
    );
    // The progress bar fills the whole bar in lavender (2a259ea); the ribbon must stay
    // ON TOP of it, or the played part of the game would lose its ribbon.
    let rule = |sel: &str| {
        let at = PLAYER.find(sel).expect("rule absent");
        &PLAYER[at..at + PLAYER[at..].find('}').unwrap()]
    };
    assert!(
        rule("#gr-tempo{").contains("z-index:1") && !rule("#gr-prog{").contains("z-index"),
        "the progress bar covers the ribbon: the ribbon lost its place above it"
    );
}

#[test]
fn the_button_greys_where_no_manner_helps_and_nothing_is_destroyed() {
    let at = PLAYER
        .find("function taughtExistsFor(")
        .expect("`taughtExistsFor` a disparu");
    let body = &PLAYER[at..at + 1400];
    assert!(
        body.contains("aideDe(e)"),
        "the button no longer lights on `aide`: an aid measured on fewer seeds          than a majority would vanish instead of being shown as what it is"
    );
    assert!(
        PLAYER.contains("estRetenu(e)"),
        "nothing reads `retenu` any more — it is what decides which film the          button OPENS, and without it the toggle would show an arbitrary manner"
    );
    assert!(
        body.contains("sel.slice(0, 3)") && body.contains("slice(0, 3).join(' · ') === ici"),
        "the greying is decided on PART of the selection: it lies about the rest"
    );
    // The criterion lives in Rust, never rewritten in JavaScript.
    assert!(
        !PLAYER.contains("far_relayed - ") && !PLAYER.contains("aide - temoin"),
        "the retained criterion is rewritten in the player: a rule written          twice drifts twice"
    );
    // And nothing is destroyed: the two bundles are built by PAIRING,
    // never by discarding a file.
    for needle in ["const bundleEteint", "const bundleAllume"] {
        assert!(
            PLAYER.contains(needle),
            "`{needle}` is gone — the witness/retained pairing is what replaces              a filter, and a filter on the result is what this guard forbids"
        );
    }
}

/// The exam SUMS its fifty episodes; the film shows only one. Without that
/// number the banner announces `7700` above an image that harvests `154` — and
/// 154 × 50 is exactly 7700. *Nothing was false: the denominator was missing*,
/// and that is the rule this bench applies everywhere else — a figure without
/// its denominator is not published.
#[test]
fn the_exam_figures_travel_with_their_episode_count() {
    let at = PLAYER
        .find("gr-scope-lab')")
        .expect("the banner's label is gone");
    let body = &PLAYER[at..at + 400];
    assert!(
        body.contains("ex.episodes"),
        "the banner announces a sum without saying over how many episodes: the reader \
         compares a total of fifty with the image of one, and reads a contradiction there"
    );
}

/// `#gr-tempo` carries `display:none` in CSS; lighting it with `style.display=''`
/// removes the inline style and lets the rule take over again — the ribbon was
/// condemned to stay invisible, even on an arm with 599 grains. *Found by driving
/// the page, never by reading it.*
#[test]
fn the_tempo_ribbon_is_actually_shown_not_merely_un_hidden() {
    let body = paint_tempo();
    assert!(
        body.contains("c.style.display='block'"),
        "the ribbon is lit again with an empty value: the stylesheet carries \
         `display:none` and takes over — it will never show"
    );
}

/// Found by driving the page after the recomputation, never by a reading.
#[test]
fn only_named_axes_are_drawn() {
    assert!(
        PLAYER.contains("I18N[LANG].dim_names.length)"),
        "the number of rows is no longer bounded by the NAMED axes: a filename \
         segment would become a row labelled « AXE 4 » again"
    );
    assert!(
        !PLAYER.contains("'AXE '+(d+1)") && !PLAYER.contains("'AXE ' + (d + 1)"),
        "the fallback label is back: it gives a name to a row nobody \
         asked for"
    );
}

#[test]
fn lighting_the_button_changes_the_manner_and_never_the_gatherer() {
    let at = PLAYER
        .find("if (showTaught) {")
        .expect("the jump-on-lighting block is gone");
    let (selection, _) = PLAYER[at..]
        .split_once("nd = newNd;")
        .expect("missing end of selection block");
    let body: String = selection
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let body = body.as_str();
    assert!(
        body.contains("c[0] === sel[0]")
            && body.contains("c[1] === sel[1]")
            && body.contains("c[2] === sel[2]"),
        "the jump on lighting is not restricted to the selection: it may jump \
         to ANOTHER gatherer, and the comparison shown changes two terms"
    );
    assert!(
        !body.contains("combos.find(decide)"),
        "the jump still sweeps the whole gallery instead of the sole candidates \
         of the selected gatherer and world"
    );
    assert!(
        body.contains("candidats.find(decide)") && body.contains("candidats.reduce("),
        "the `marksOf` fallback still sweeps the whole gallery: it would bring back \
         another gatherer through the back door"
    );
}

#[test]
fn the_player_keeps_to_what_a_reader_needs() {
    for gone in [
        "gr-seed",
        "gr-leg-answered",
        "leg_gold_note",
        "porteuses",
        "carrier\"",
    ] {
        assert!(!PLAYER.contains(gone), "`{gone}` is back in the player");
    }
    let at = PLAYER
        .find("function applyLang(")
        .expect("`applyLang` is gone");
    assert!(
        PLAYER[at..at + 1400].contains("paintTempo();"),
        "`applyLang` does not repaint the ribbon"
    );
}

#[test]
fn the_four_colours_are_the_four_models() {
    let at = PLAYER
        .find("const COLOUR_OF_MODEL={")
        .expect("the colour table is gone from the player");
    let end = PLAYER[at..]
        .find("};")
        .map(|o| at + o)
        .unwrap_or(PLAYER.len());
    let table = &PLAYER[at..end];
    let green = "#3CB371";
    for (model, hue) in [
        ("baseline", "#E5533C"),
        ("sarsa", "#3C7BE5"),
        ("ac", green),
        ("mc", "#E5C43C"),
    ] {
        assert!(
            table.contains(&format!("{model}:'{hue}'")),
            "{model} does not carry its colour {hue} — the table reads: {table}"
        );
    }
    assert!(
        table.contains("mappo:'#8A8F98'"),
        "MAPPO does not carry the neutral grey. It stays in the gallery — that is          what makes the gap between the species visible — but it is not one of the          four taught colours. The table reads: {table}"
    );
    assert!(
        !table.contains(&format!("mappo:'{green}'")),
        "the green was handed back to MAPPO. It is not one of the four: the four          channels that reach it are all corrections, and the objective takes them          back. Giving it the colour again re-opens a claim the treatise closed"
    );
    assert!(
        !table.contains("rire:"),
        "the elder was given a colour: she is not one of the four, she holds the amalgam"
    );
    assert!(
        PLAYER.contains("COLOUR_OF_MODEL[v]"),
        "the table exists but no button reads it"
    );
}

/// feeds it frames from `gatherelay::play` while a game is played. Three promises are
/// guarded here: the embedding API exists, a live film HOLDS its last frame instead of
/// looping back to zero, and a film that carries its verdict is drawn with THAT verdict
/// — computed by `play::verdict`, never rewritten in JavaScript.
#[test]
fn the_arena_drives_the_player_and_the_player_decides_nothing() {
    for needle in [
        "window.GatherelayPlayer=",
        "load(entries)",
        "push(label, frame, header)",
        "follow(on)",
        "live(on, over)",
        "seek(tick)",
        "onTick(cb)",
    ] {
        assert!(PLAYER.contains(needle), "the embedding API lost `{needle}`");
    }
    assert!(
        PLAYER.contains("if(FOLLOW){t=N-1;}"),
        "a live film loops back to tick 0 instead of holding the present"
    );
    assert!(
        PLAYER.contains("else if(LIVE){t=N-1;}"),
        "a film played from zero during its game loops back to tick 0 instead of waiting for the next frame"
    );
    // A stamped loss must override even a winning legacy score.
    let compact: String = PLAYER.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(compact.contains(concat!(
        "constcarried=hdr&&typeofhdr.verdict==='boolean'?hdr.verdict:null;",
        "constwon=carried!==null?carried:(r.near>0&&r.relayed>0);"
    )));
    let gallery = compact
        .split_once("constgagne=c=>{")
        .expect("missing gallery verdict")
        .1
        .split_once("};")
        .unwrap()
        .0;
    let (_, legacy) = gallery
        .split_once("if(h&&typeofh.verdict==='boolean')returnh.verdict;")
        .expect("gallery must honour the stamped verdict");
    assert!(legacy.contains("returnr.near>0&&r.relayed>0;"));
    assert_eq!(compact.matches("r.near>0&&r.relayed>0").count(), 2);
}

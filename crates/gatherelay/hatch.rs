/// Read a boolean hatch, and refuse what it does not understand.
///
/// Nothing = off · `1`/`on`/`true`/`yes` = on · `0`/`off`/`false`/`no` = off ·
/// **anything else exits `2`**. A typo stays a typo; it does not become a result.
#[must_use]
pub fn flag(name: &str) -> bool {
    match std::env::var(name).as_deref() {
        Err(_) | Ok("") | Ok("0") | Ok("off") | Ok("false") | Ok("no") => false,
        Ok("1") | Ok("on") | Ok("true") | Ok("yes") => true,
        Ok(other) => {
            eprintln!(
                "{name}='{other}' is not a switch, use 1|on|true|yes or 0|off|false|no \
                 (a silent fallback would run the witness under the name of the test)"
            );
            std::process::exit(2);
        }
    }
}

/// Read a hatch that carries **words**, and refuse anything outside its vocabulary.
///
/// Nothing / `0`/`off`/`false`/`no` = the empty string, meaning off · a word from
/// `allowed` = that word · **anything else exits `2`**, naming the vocabulary.
///
/// When `1` is part of the vocabulary, `on`/`true`/`yes` are accepted as its synonyms
/// — so a switch that later grows a word keeps the spelling its readers already use.
#[must_use]
pub fn value(name: &str, allowed: &[&str]) -> String {
    let Ok(brut) = std::env::var(name) else {
        return String::new();
    };
    let v = brut.trim();
    if matches!(v, "" | "0" | "off" | "false" | "no") {
        return String::new();
    }
    if allowed.contains(&"1") && matches!(v, "on" | "true" | "yes") {
        return "1".to_string();
    }
    if let Some(mot) = allowed.iter().find(|m| m.eq_ignore_ascii_case(v)) {
        return (*mot).to_string();
    }
    eprintln!(
        "{name}='{v}' is not in this hatch's vocabulary, use {} (or 0|off to disable)          — a silent fallback would run the witness under the name of the test",
        allowed.join("|")
    );
    std::process::exit(2);
}

/// Read a hatch that carries a **number**, and refuse what does not parse.
///
/// Nothing = `default` · a parsable value = that value · **anything else exits `2`**.
#[must_use]
pub fn number<T: std::str::FromStr>(name: &str, default: T) -> T {
    let Ok(brut) = std::env::var(name) else {
        return default;
    };
    let v = brut.trim();
    if v.is_empty() {
        return default;
    }
    match v.parse() {
        Ok(n) => n,
        Err(_) => {
            eprintln!(
                "{name}='{v}' is not a number — falling back to the default would run                  the campaign at a budget nobody asked for, and print plausible figures"
            );
            std::process::exit(2);
        }
    }
}

/// Read a hatch that carries an **optional number** — absent and unreadable stay
/// distinct.
///
/// Nothing (or empty) = `None` · a parsable value = `Some(n)` · **anything else
/// exits `2`**.
#[must_use]
pub fn number_opt<T: std::str::FromStr>(name: &str) -> Option<T> {
    let brut = std::env::var(name).ok()?;
    let v = brut.trim();
    if v.is_empty() {
        return None;
    }
    match v.parse() {
        Ok(n) => Some(n),
        Err(_) => {
            eprintln!(
                "{name}='{v}' is not a number — an absent hatch and an unreadable one                  must not become the same thing"
            );
            std::process::exit(2);
        }
    }
}

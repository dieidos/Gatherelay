//! **Deux graines distinctes doivent donner deux flux distincts.**

use gatherelay::rng::Rng;

const NEIGHBOURS: [(u64, u64); 6] = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (122, 123)];

fn stream(r: Rng, n: usize) -> Vec<u32> {
    let mut r = r;
    (0..n).map(|_| r.next_u32()).collect()
}

fn distinct(seed: u64, n: usize) -> Vec<u32> {
    stream(Rng::seeded_distinct(seed), n)
}

fn collapsing(seed: u64, n: usize) -> Vec<u32> {
    stream(Rng::seeded_collapsing(seed), n)
}

#[test]
fn two_distinct_seeds_give_two_distinct_streams() {
    for (a, b) in NEIGHBOURS {
        assert_ne!(distinct(a, 8), distinct(b, 8), "guard failed: {a} {b}");
    }
    assert_ne!(distinct(0, 4), vec![0; 4], "guard failed");
    assert_ne!(collapsing(0, 4), vec![0; 4], "guard failed");
}

#[test]
fn the_defect_is_still_the_default_and_it_is_written_down() {
    for (a, b) in NEIGHBOURS {
        assert_eq!(collapsing(a, 4), collapsing(b, 4), "guard failed: {a} {b}");
    }
}

/// # Why they exist
///
/// The DECLARED tier of the variable geometry assigns
/// a mechanism to a colour — `economy=v3` to the Yellow, say. That assignment is
/// **derived from what was measured on 11 · 42 · 97 · 123 · 777**.
#[test]
fn the_held_out_seeds_have_never_served() {
    const HELD_OUT: [u64; 5] = [13, 29, 58, 199, 512];

    let campaign = gatherelay_harness::cooperation::campaign_seeds();

    let extended = gatherelay_harness::cooperation::extended_seeds();
    for g in HELD_OUT {
        assert!(
            !extended.contains(&g),
            "seed {g} is held out AND in the EXTENDED profile — a reserve that a \
             second profile may quietly consume is not a reserve. The fifteen must be \
             taken outside `HELD_OUT`."
        );
        assert!(
            !campaign.contains(&g),
            "seed {g} is held out AND in the campaign — an assignment verified on              the seed that inspired it is a parameter fitted to its answer, not a              measurement"
        );
    }
    // …and the five are distinct from each other: five readings of one seed do
    // not make five seeds.
    let mut v = HELD_OUT.to_vec();
    v.sort_unstable();
    v.dedup();
    assert_eq!(
        v.len(),
        HELD_OUT.len(),
        "two held-out seeds are the same one"
    );
    assert_eq!(&extended[..campaign.len()], &campaign[..], "guard failed");

    // The FILMED seed is the campaign's first; since the five are disjoint from
    // the campaign, it is disjoint from them too. We check it anyway: *a
    // consequence one deduces is not a consequence one measures.*
    assert!(
        !HELD_OUT.contains(campaign.first().unwrap_or(&11)),
        "the filmed seed is held out: a replay would show a reading the campaign          does not carry"
    );
}

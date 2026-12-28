use gatherelay_harness::cooperation::{
    Cell, Model, film_exam_episode, film_the_first_exam_episode,
    film_the_first_winning_exam_episode, run_arm_with, take_the_exam_film,
};

#[test]
fn the_exam_film_changes_nothing_the_exam_says() {
    filmed_equals_plain("q", Model::Q);
}

/// The other exam body (`exam_mappo_with`). `#[ignore]`: a MAPPO arm in a debug build
/// takes many minutes. Run it in release:
/// `cargo test -p gatherelay-harness --test exam_film --release -- --ignored`.
#[test]
#[ignore]
fn the_mappo_exam_film_changes_nothing_either() {
    filmed_equals_plain("mappo", Model::Mappo);
}

fn filmed_equals_plain(name: &str, model: Model) {
    {
        let plain = run_arm_with(model, Cell::C1NearClear, 11, None);
        assert!(take_the_exam_film().is_none(), "nobody asked for a film");
        film_the_first_exam_episode();
        let filmed = run_arm_with(model, Cell::C1NearClear, 11, None);
        assert_eq!(
            plain, filmed,
            "{}: filming the exam changed the arm's reading",
            name
        );
        let film = take_the_exam_film().expect("the exam was asked to film");
        assert!(film.len() > 2, "a header, a first frame, and ticks");
        assert!(
            film[0].get("max_steps").is_some(),
            "the film opens on the world's header"
        );
        assert!(
            take_the_exam_film().is_none(),
            "the take switches the film off"
        );
    }
}

#[test]
fn the_film_is_one_exam_episode_not_fifty() {
    film_the_first_exam_episode();
    let reading: serde_json::Value =
        serde_json::from_str(&run_arm_with(Model::Q, Cell::C1NearClear, 11, None)).unwrap();
    let film = take_the_exam_film().expect("filmed");
    let banked = |k: &str| film.last().unwrap()["banked"][k].as_u64().unwrap();
    let near = reading["near"].as_u64().unwrap();
    assert!(
        banked("near") <= near,
        "one episode cannot bank more than the fifty"
    );
    if near > 0 {
        assert!(
            banked("near") < near,
            "the film banks the exam's SUM: it is not one episode"
        );
    }
}

#[test]
fn another_episode_can_be_filmed() {
    let plain = run_arm_with(Model::Q, Cell::C1NearClear, 11, None);
    film_exam_episode(1);
    let filmed = run_arm_with(Model::Q, Cell::C1NearClear, 11, None);
    assert_eq!(plain, filmed, "filming episode 1 changed the arm's reading");
    let film = take_the_exam_film().expect("episode 1 was asked to film");
    assert_eq!(
        film[0]["exam_ep"].as_u64(),
        Some(1),
        "the header must name the filmed episode"
    );
    assert!(
        film[0].get("max_steps").is_some(),
        "the film opens on the world's header"
    );
}

#[test]
fn the_first_winning_episode_is_the_first_that_wins() {
    film_the_first_winning_exam_episode();
    run_arm_with(Model::Q, Cell::C1NearClear, 97, None);
    let film = take_the_exam_film().expect("q C1 97 wins exam episodes");
    let b = &film.last().unwrap()["banked"];
    assert!(
        b["near"].as_u64().unwrap() > 0 && b["far_relayed"].as_u64().unwrap() > 0,
        "the kept take must win by the exam's own criterion"
    );
    assert_eq!(film[0]["exam_ep"].as_u64(), Some(0));
}

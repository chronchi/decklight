use decklight_rooms::{
    CardMeta, CardMetadata, Deck, KnownBanlists, ProblemCounts, SHIPPED_LISTS, parse_lflist,
};
use serde::Deserialize;

#[test]
fn printed_codes_keep_their_own_limits_across_alias_families() {
    let deck = Deck {
        main: vec![100, 909],
        extra: vec![103],
        side: vec![900, 105],
    };
    let meta = CardMetadata::from([
        (103, CardMeta { alias: 100, ..CardMeta::default() }),
        (105, CardMeta { alias: 100, ..CardMeta::default() }),
        (900, CardMeta { alias: 100, ..CardMeta::default() }),
    ]);
    let list = parse_lflist("!Example\n$whitelist\n100 2\n103 0\n909 1\n").unwrap().remove(0);
    assert_eq!(list.limit(100, &meta), Some(2));
    assert_eq!(list.limit(103, &meta), Some(0)); // Explicit printed override.
    assert_eq!(list.limit(105, &meta), Some(2)); // Artwork fallback.
    assert_eq!(list.limit(900, &meta), None); // Distant alias.
    assert_eq!(list.limit(909, &meta), Some(1)); // No card record, direct list entry.
    let problems = list.problems(&deck, &meta);
    assert_eq!(problems.iter().map(|p| (p.code, p.copies, p.limit)).collect::<Vec<_>>(),
        vec![(100, 4, Some(3)), (103, 4, Some(3)), (900, 4, Some(3)), (105, 4, Some(3))]);
    assert_eq!(list.violation(&deck, &meta), problems.first().copied());

    let deck = Deck { main: vec![909], extra: vec![103, 105], side: vec![900, 921] };
    let problems = list.problems(&deck, &meta);
    assert_eq!(problems.iter().map(|p| (p.code, p.copies, p.limit)).collect::<Vec<_>>(),
        vec![(103, 3, Some(0)), (105, 3, Some(2)), (900, 3, None), (921, 1, None)]);
}

#[derive(Deserialize)]
struct SnakeEye {
    main: Vec<u32>,
    extra: Vec<u32>,
    side: Vec<u32>,
    cards: Vec<(u32, u32, String)>,
}

// Printed piles from web/mock/deckbuilder.json and names/aliases from BabelCDB cards.cdb.
#[test]
fn my_snake_eye_has_expected_shipped_list_counts() {
    let fixture: SnakeEye = serde_json::from_str(include_str!("my-snake-eye.json")).unwrap();
    let deck = Deck { main: fixture.main, extra: fixture.extra, side: fixture.side };
    let meta = fixture.cards.into_iter().map(|(code, alias, name)| {
        (code, CardMeta { alias, name: Some(name), ..CardMeta::default() })
    }).collect::<CardMetadata>();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../config/app/lflists");
    let lists = KnownBanlists::new(SHIPPED_LISTS.iter().map(|&(id, file)| {
        let mut list = parse_lflist(&std::fs::read_to_string(dir.join(file)).unwrap()).unwrap().remove(0);
        list.id = Some(id);
        list
    }).collect());
    for (id, over) in [("tcg", 6), ("ocg", 7), ("traditional", 2), ("world", 9), ("goat", 39)] {
        let list = lists.by_id(id).unwrap();
        assert_eq!(lists.get(list.hash).unwrap().id, Some(id));
        let counts = ProblemCounts::new(&list.problems(&deck, &meta), &meta);
        assert_eq!(counts.over, over, "{id}");
        if id == "goat" {
            assert_eq!((counts.absent, counts.forbidden), (38, 1));
        }
    }
    assert!(lists.problems(0, false, &deck, &meta).unwrap().is_empty());
}

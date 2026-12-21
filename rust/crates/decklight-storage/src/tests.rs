use std::fs;

use crate::{journal, policy::*};

#[test]
fn storage_format_and_selection() {
    journal::tests::preserves_head_and_literal_rows_and_payload_surroundings();
    journal::tests::rejects_duplicate_payload_keys_and_wrong_or_missing_references();
    journal::tests::compares_all_bytes_and_validates_both_gzip_ends();

    let root = std::env::temp_dir().join(format!("decklight-storage-{}", std::process::id()));
    create_dir(&root.join("nested")).unwrap();
    let marker = Marker::new("session", Settlement::Recovered, vec!["first".into()]).unwrap();
    let path = root.join("session.settled");
    marker.publish(&path, &root.join("new")).unwrap();
    assert_eq!(Marker::read(&path, "session").unwrap().unwrap().ids, ["first"]);
    assert!(Marker::read(&path, "elsewhere").is_err());
    assert!(marker.publish(&path, &root.join("new")).is_err());
    fs::write(&path, b"{}").unwrap();
    assert!(Marker::read(&path, "session").is_err());
    assert!(record_path(&root, "../escape").is_err());

    let file = root.join("nested/game");
    fs::write(&file, b"123").unwrap();
    let before = FilePin::read(&file).unwrap();
    let measured = inventory([("nested", root.join("nested").as_path()), ("root", root.as_path())]);
    assert_eq!(measured["nested"].bytes, 3);
    assert_eq!(measured["root"].bytes, 2);
    assert_eq!(FilePin::read(&file).unwrap(), before);
    fs::write(&file, b"456").unwrap();
    assert_ne!(FilePin::read(&file).unwrap(), before);

    let candidate = |id: &str, when, starred| Candidate {
        id: id.into(), when, starred, bytes: 3, protected: false, log: None,
    };
    let a = candidate("a", Some(2), false);
    let b = candidate("b", Some(2), false);
    let star = candidate("star", Some(1), true);
    let unknown = candidate("unknown", None, false);
    assert!(!star.eligible(None));
    assert!(candidate("star", Some(1), false).eligible(None));
    assert!(!unknown.eligible(Some(9)));
    assert!(!a.eligible(Some(2)));
    assert_eq!(oldest([b.clone(), star, a.clone(), unknown]).iter().map(|g| g.id.as_str()).collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(cap_candidates([b.clone(), a.clone()], &Default::default(), 3)[0].id, "a");
    let linked = Candidate { log: Some("slim".into()), ..a };
    let logs = [("slim".into(), BudgetLog { bytes: 5, removable: true })].into();
    let choices = cap_candidates([linked, b], &logs, 3);
    assert_eq!(choices.iter().map(|item| item.id.as_str()).collect::<Vec<_>>(), ["a"]);

    assert!(Binding::new(3, None).current(3, 4));
    assert!(!Binding::new(3, None).current(4, 4));
    assert!(!Binding::new(3, Some(3)).current(3, 4));

    let mut previews = Reviews::new(3);
    assert_eq!(previews.insert("large".into(), 4, (), false), Err(ReviewError::Oversized));
    previews.insert("a".into(), 2, (), false).unwrap();
    assert_eq!(previews.insert("b".into(), 2, (), false), Err(ReviewError::Full));
    assert_eq!(previews.take("a"), Some(()));
    previews.insert("b".into(), 2, (), false).unwrap();

    assert!(TrashEvidence::default().eligible("local", true));
    let disputed = TrashEvidence { unknown: false, disputed: ["linked".into()].into() };
    assert!(!disputed.eligible("linked", true));
    assert!(!disputed.eligible("local", false));
    fs::remove_dir_all(root).unwrap();
}

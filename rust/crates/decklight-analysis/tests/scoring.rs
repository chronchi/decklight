use std::path::{Path, PathBuf};

use decklight_analysis::{record, scoring, table};
use serde_json::{Value, json};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn bot_fixture() -> Value {
    record::load_value(&root().join("tests/fixtures/records2/engine-Branded-BlueEyes-9003.json.gz"))
        .expect("random bot-vs-bot fixture")
}

fn metric(raw: Value, id: &str, seat: Option<i64>) -> Value {
    let rec = scoring::validate_record(raw).unwrap();
    scoring::report(&rec, &"0".repeat(64), Some(id), seat)["metrics"][0].clone()
}

#[test]
fn cpp_replay_matches_independent_python_substeps() {
    let rec = scoring::validate_record(bot_fixture()).unwrap();
    let ctx = table::Ctx::load(&root()).unwrap();
    let evidence = scoring::replay_substeps(&rec, &ctx).unwrap();
    let expected: Value = serde_json::from_str(include_str!("../../../../tests/scoring/v1/bot-substeps.json")).unwrap();
    let actual = serde_json::to_value(evidence).unwrap();
    for key in ["row_basis", "responses", "forced_steps", "adjacency"] {
        assert_eq!(actual[key], expected[key], "{key}");
    }
    let rows = actual["rows"].as_array().unwrap();
    let expected = expected["rows"].as_array().unwrap();
    assert_eq!(rows.len(), expected.len());
    for (actual, expected) in rows.iter().zip(expected) {
        assert_eq!(actual, expected, "response {} substep {}", expected["k"], expected["substep"]);
    }
    let picks: Vec<_> = rows.iter().filter(|r| r["k"] == 73).collect();
    assert_eq!(picks.len(), 2);
    assert_ne!(picks[0]["opts"], picks[1]["opts"]);
    assert!(!rows.iter().any(|r| r["k"] == 74 || r["k"] == 75));
}

#[test]
fn identity_is_checked_before_reduction() {
    for (field, bad) in [("k", 9000), ("seat", 2), ("tp", -1)] {
        let mut input = bot_fixture();
        let last = input["table"].as_array_mut().unwrap().last_mut().unwrap();
        last[field] = json!(bad);
        assert!(scoring::validate_record(input).is_err(), "{field}");
    }
    let mut input = bot_fixture();
    input["responses"][0]["seat"] = json!(1);
    assert!(scoring::validate_record(input).is_err());

    let mut input = bot_fixture();
    input["responses"][0]["opt"] = json!([63]);
    assert!(scoring::validate_record(input).is_err());
    let mut input = bot_fixture();
    input["source"] = json!("mycard");
    input["responses"][0]["seat"] = json!(-1);
    let rec = scoring::validate_record(input).unwrap();
    assert!(!scoring::valid(&rec.table[0]));
}

#[test]
fn missing_and_observed_zero_have_distinct_coverage() {
    let mut input = bot_fixture();
    let mut hand_chance = input["table"][0].clone();
    let n = input["table"].as_array().unwrap().iter().take_while(|r| r["turn"] == 1).count();
    input["table"].as_array_mut().unwrap().truncate(n);
    input["responses"].as_array_mut().unwrap().truncate(n);
    input["end"]["turn"] = json!(1);
    input["result"]["turns"] = json!(1);
    let missing = metric(input.clone(), "turn_two_response_windows", None);
    assert_eq!(missing["reason"], "missing_turn_two_decisions");
    assert!(missing["value"].is_null());

    input["end"]["turn"] = json!(2);
    input["result"]["turns"] = json!(2);
    hand_chance["k"] = json!(n);
    hand_chance["turn"] = json!(2);
    hand_chance["tp"] = json!(1);
    hand_chance["msg"] = json!(0x10);
    hand_chance["pick"] = json!(1);
    hand_chance["opts"] = json!([["activate",10001,2,0],["pass",0,0,0]]);
    hand_chance["window"] = json!("handtrap");
    hand_chance["forced"] = json!(false);
    input["table"].as_array_mut().unwrap().push(hand_chance);
    input["responses"].as_array_mut().unwrap().push(json!({"seat":0,"r":"ffffffff","opt":[1]}));
    let observed = metric(input.clone(), "turn_two_response_windows", None);
    assert_eq!(observed["value"]["windows"], 1);
    assert_eq!(observed["value"]["first_window_interruptions"], 0);

    input["kind"] = json!("seat");
    input["viewer"] = json!(0);
    input["messages"] = json!([]);
    let mut responses = vec![];
    let mut rows = vec![];
    for (row, reply) in input["table"].as_array().unwrap().iter()
        .zip(input["responses"].as_array().unwrap()).filter(|(r, _)| r["seat"] == 0)
    {
        let mut row = row.clone();
        row["k"] = json!(rows.len());
        rows.push(row);
        responses.push(reply.clone());
    }
    input["table"] = json!(rows);
    input["responses"] = json!(responses);
    assert_eq!(metric(input, "activation_windows", Some(1))["reason"], "hidden_seat");
}

#[test]
fn lp_uses_recorded_start_and_breaks_at_invalid_rows() {
    let mut input = bot_fixture();
    input["table"].as_array_mut().unwrap().truncate(4);
    input["responses"].as_array_mut().unwrap().truncate(4);
    input["rules"]["start_lp"] = json!(4000);
    for (index, lp) in [4000, 4000, 2000, 2000].into_iter().enumerate() {
        input["table"][index]["lp"] = json!([4000, lp]);
    }
    input["table"][1]["valid"]["board"] = json!(false);
    let facts = metric(input, "ending_turn_and_lp_losses", None);
    assert_eq!(facts["value"]["lp_coverage"]["starting_lp"], json!([4000,4000]));
    assert_eq!(facts["value"]["lp_coverage"]["excluded"], 2);
    assert_eq!(facts["value"]["lp_losses"], json!([]));
    assert_eq!(facts["status"], "partial");
}

#[test]
fn supplied_values_use_actor_sign_and_turn_two_fallback() {
    let fixture: Value = serde_json::from_str(include_str!("../../../../tests/scoring/v1/supplied-values.json")).unwrap();
    for row in fixture["decision_changes"].as_array().unwrap() {
        let value = scoring::value_change(
            row["current"].as_f64().unwrap(), row["actor"].as_i64().unwrap(),
            row["next"].as_f64().unwrap(), row["next_actor"].as_i64().unwrap(),
        );
        assert!((value.unwrap() - row["expected_pp"].as_f64().unwrap()).abs() < 1e-10);
    }
    for row in fixture["turn_two_levels"].as_array().unwrap() {
        let rows = serde_json::from_value::<Vec<(i64, i64, Option<f64>)>>(row["rows"].clone()).unwrap();
        let actual = scoring::turn_two_level(row["first"].as_i64().unwrap(), &rows);
        let expected = row["expected_points"].as_f64();
        assert!(match (actual, expected) {
            (None, None) => true,
            (Some(a), Some(e)) => (a-e).abs() < 1e-10,
            _ => false,
        });
    }
}

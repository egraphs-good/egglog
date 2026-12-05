//! `--to-json` writes the whole e-graph unless `--max-functions` / `--max-calls-per-function` are passed.

use std::path::Path;
use std::process::Command;

const ROWS: usize = 100;
const RELATIONS: usize = 50;

/// Runs `egglog --to-json` with `extra_args` on a program with `ROWS` rows of `R` and `RELATIONS`
/// single-row relations `F0`, `F1`, ..., returning the number of `R` nodes and of distinct relations
/// in the JSON.
fn to_json_counts(name: &str, extra_args: &[&str]) -> (usize, usize) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("many.egg");
    let mut program = String::from("(relation R (i64))\n");
    for i in 0..ROWS {
        program.push_str(&format!("(R {i})\n"));
    }
    for f in 0..RELATIONS {
        program.push_str(&format!("(relation F{f} (i64))\n(F{f} {f})\n"));
    }
    std::fs::write(&input, program).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_egglog"))
        .arg("--to-json")
        .args(extra_args)
        .arg(&input)
        .status()
        .unwrap();
    assert!(status.success());

    let json = egraph_serialize::EGraph::from_json_file(dir.join("many.json")).unwrap();
    let count = |op: &str| json.nodes.values().filter(|n| n.op == op).count();
    let relations = (0..RELATIONS)
        .filter(|f| count(&format!("F{f}")) == 1)
        .count();
    (count("R"), relations + usize::from(count("R") > 0))
}

#[test]
fn to_json_is_complete_by_default() {
    assert_eq!(
        to_json_counts("cli-serialize-default", &[]),
        (ROWS, RELATIONS + 1)
    );
}

#[test]
fn to_json_respects_explicit_limits() {
    assert_eq!(
        to_json_counts(
            "cli-serialize-limited",
            &["--max-functions", "10", "--max-calls-per-function", "7"]
        ),
        (7, 10)
    );
}

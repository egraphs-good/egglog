//! Tests for global variable naming warnings.
//! These tests use testing_logger which requires exclusive access to the global logger,
//! so they are in a separate test binary to avoid conflicts with env_logger in other tests.

use egglog::*;
use serial_test::serial;

#[test]
#[serial]
fn globals_missing_prefix_warns_by_default() {
    testing_logger::setup();

    let mut egraph = EGraph::default();
    egraph
        .parse_and_run_program(None, "(let value 41)")
        .unwrap();

    testing_logger::validate(|logs| {
        let bodies: Vec<_> = logs.iter().map(|entry| entry.body.clone()).collect();
        assert!(
            bodies
                .iter()
                .any(|body| body.contains("Global `value` should start with `$`")),
            "expected warning about missing global prefix, got logs: {bodies:?}"
        );
    });
}

#[test]
#[serial]
fn globals_missing_prefix_warns_for_prefixed_pattern_variable_by_default() {
    testing_logger::setup();

    let mut egraph = EGraph::default();
    egraph
        .parse_and_run_program(None, "(rule ((= $x 1)) ())")
        .unwrap();

    testing_logger::validate(|logs| {
        let bodies: Vec<_> = logs.iter().map(|entry| entry.body.clone()).collect();
        assert!(
            bodies
                .iter()
                .any(|body| body.contains("Non-global `$x` should not start with `$`")),
            "expected warning about missing global prefix, got logs: {bodies:?}"
        );
    });
}

#[test]
#[serial]
fn globals_missing_prefix_warns_for_prefixed_rule_let_by_default() {
    testing_logger::setup();

    let mut egraph = EGraph::default();
    egraph
        .parse_and_run_program(None, "(rule () ((let $y 1)))")
        .unwrap();

    testing_logger::validate(|logs| {
        let bodies: Vec<_> = logs.iter().map(|entry| entry.body.clone()).collect();
        assert!(
            bodies
                .iter()
                .any(|body| body.contains("Non-global `$y` should not start with `$`")),
            "expected warning about missing global prefix, got logs: {bodies:?}"
        );
    });
}

/// The proof encoding binds top-level actions to generated globals; those must
/// not trip the `$` naming convention meant for user globals.
const PROOF_PROGRAM_WITH_TOP_LEVEL_ACTIONS: &str = "
(datatype Math (Num i64) (Add Math Math))
(relation edge (i64 i64))
(edge 1 2)
(let $a (Add (Num 1) (Num 2)))
(union $a (Num 3))
(prove (edge 1 2))
(prove (= $a (Num 3)))
";

#[test]
#[serial]
fn proofs_do_not_warn_about_generated_globals() {
    testing_logger::setup();

    let mut egraph = EGraph::new_with_proofs();
    egraph
        .parse_and_run_program(None, PROOF_PROGRAM_WITH_TOP_LEVEL_ACTIONS)
        .unwrap();

    testing_logger::validate(|logs| {
        let bodies: Vec<_> = logs.iter().map(|entry| entry.body.clone()).collect();
        assert!(
            !bodies
                .iter()
                .any(|body| body.contains("should start with `$`")),
            "expected no global prefix warning, got logs: {bodies:?}"
        );
    });
}

#[test]
#[serial]
fn proofs_allow_generated_globals_in_strict_mode() {
    let mut egraph = EGraph::new_with_proofs();
    egraph.set_strict_mode(true);
    egraph
        .parse_and_run_program(None, PROOF_PROGRAM_WITH_TOP_LEVEL_ACTIONS)
        .unwrap();
}

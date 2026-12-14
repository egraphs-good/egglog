//! Tests for `prove-html` and the fixtures used by the proof viewer's own tests
//! (`proof-viewer/test/`).

use egglog::*;

const PROGRAM: &str = "
(datatype Math (Num i64) (Add Math Math))
(let $a (Add (Num 1) (Num 2)))
(rewrite (Add x y) (Add y x))
(run 1)
";

/// Snapshots the text of every proof printed by the proof examples, one
/// snapshot per proof. The proof viewer's tests parse these snapshots, so a
/// change to how egglog prints proofs shows up here and is then checked
/// against the viewer.
#[test]
fn proof_viewer_fixtures() {
    let mut paths: Vec<_> = glob::glob("tests/**/proofs/*.egg")
        .unwrap()
        .map(Result::unwrap)
        .collect();
    paths.sort();
    assert!(!paths.is_empty());
    for path in paths {
        let program = std::fs::read_to_string(&path).unwrap();
        let mut egraph = EGraph::new_with_proofs();
        let outputs = egraph
            .parse_and_run_program(Some(path.to_string_lossy().into_owned()), &program)
            .unwrap();
        let stem = path
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .replace('-', "_");
        let proofs = outputs
            .iter()
            .filter(|output| matches!(output, CommandOutput::ProveExists { .. }));
        for (i, proof) in proofs.enumerate() {
            insta::assert_snapshot!(format!("fixture_{stem}_{}", i + 1), proof.to_string());
        }
    }
}

#[test]
fn prove_html_writes_proof_page() {
    let dir = std::env::temp_dir().join(format!("egglog-prove-html-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let mut egraph = EGraph::new_with_proofs();
    egraph.fact_directory = Some(dir.clone());
    egraph.parse_and_run_program(None, PROGRAM).unwrap();
    let html_outputs = egraph
        .parse_and_run_program(
            None,
            "(prove-html \"proof.html\" (= $a (Add (Num 2) (Num 1))))",
        )
        .unwrap();

    let mut plain = EGraph::new_with_proofs();
    plain.parse_and_run_program(None, PROGRAM).unwrap();
    let prove_outputs = plain
        .parse_and_run_program(None, "(prove (= $a (Add (Num 2) (Num 1))))")
        .unwrap();

    // `prove-html` prints the same proof as `prove`.
    let proof_text = html_outputs.last().unwrap().to_string();
    assert_eq!(proof_text, prove_outputs.last().unwrap().to_string());

    let page = std::fs::read_to_string(dir.join("proof.html")).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(page.contains(egglog::proof::VIEWER_JS));
    let escape = |text: &str| {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    assert!(page.contains(&escape(&proof_text)));
    // The page carries the program, run in an earlier call, for the viewer to
    // show its rules as written.
    assert!(page.contains(&escape(PROGRAM)));
}

#[test]
fn prove_html_requires_proofs() {
    let mut egraph = EGraph::default();
    egraph.parse_and_run_program(None, PROGRAM).unwrap();
    let err = egraph
        .parse_and_run_program(None, "(prove-html \"proof.html\" (= $a $a))")
        .unwrap_err();
    assert!(err.to_string().contains("requires proofs"), "{err}");
}

#[test]
fn prove_html_commands_print_and_reparse() {
    let mut egraph = EGraph::default();
    for text in [
        "(prove-html \"proof.html\" (= (A) (B)) (C))",
        "(prove-exists A :html \"proof.html\")",
        "(prove-exists A)",
    ] {
        let commands = egraph.parse_program(None, text).unwrap();
        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].to_string(), text);
    }
}

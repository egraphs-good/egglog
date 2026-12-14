//! Tests for `--visualize-proofs` and the fixtures used by the proof viewer's
//! own tests (`proof-viewer/test/`).

use egglog::*;
use std::path::Path;
use std::process::Command;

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

/// `--visualize-proofs` writes each proof of each input file as a page that
/// carries the proof and the program's rules, here from an earlier file.
#[test]
fn visualize_proofs_writes_proof_pages() {
    const PROVES: &str = "
(prove (= $a (Add (Num 2) (Num 1))))
(prove (= $a $a))
";
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("visualize-proofs");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rules = dir.join("rules.egg");
    let proofs = dir.join("proofs.egg");
    std::fs::write(&rules, PROGRAM).unwrap();
    std::fs::write(&proofs, PROVES).unwrap();
    let pages = dir.join("pages");
    let output = Command::new(env!("CARGO_BIN_EXE_egglog"))
        .arg("--visualize-proofs")
        .arg(&pages)
        .args([&rules, &proofs])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let mut egraph = EGraph::new_with_proofs();
    egraph.parse_and_run_program(None, PROGRAM).unwrap();
    let texts: Vec<String> = egraph
        .parse_and_run_program(None, PROVES)
        .unwrap()
        .iter()
        .filter_map(|output| match output {
            CommandOutput::ProveExists {
                proof_store,
                proof_id,
            } => Some(proof_store.proof_to_string(*proof_id)),
            _ => None,
        })
        .collect();
    assert_eq!(texts.len(), 2);

    let mut names: Vec<String> = std::fs::read_dir(&pages)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names, ["proofs-1.html", "proofs-2.html"]);
    let escape = |text: &str| {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    for (name, text) in names.iter().zip(&texts) {
        let page = std::fs::read_to_string(pages.join(name)).unwrap();
        assert!(page.contains(egglog::proof::VIEWER_JS));
        assert!(page.contains(&escape(text)));
        assert!(page.contains(&escape(PROGRAM)));
    }
}

//! Standalone HTML pages for `prove-html`, rendered with the proof viewer in
//! `proof-viewer/egglog-proof-viewer.mjs`.

/// The proof viewer module, inlined into each page.
const PROOF_VIEWER_JS: &str = include_str!("../../proof-viewer/egglog-proof-viewer.mjs");

const PAGE_HEAD: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>egglog proof</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 72rem; padding: 0 1rem; }
  pre { white-space: pre-wrap; }
</style>
</head>
<body>
<h1>egglog proof</h1>
<div id="proof"></div>
<details><summary>Proof text</summary><pre id="proof-text"></pre></details>
<script type="module">
"#;

const PAGE_TAIL: &str = r#";
document.getElementById("proof-text").textContent = proofText;
mount("proof", proofText);
</script>
</body>
</html>
"#;

/// A self-contained HTML page that renders `proof_text`, the output of a
/// `prove` command, with the default term renderer.
pub(crate) fn proof_html(proof_text: &str) -> String {
    // A JSON string is a valid JavaScript string literal. Escaping `<` keeps
    // the proof text from closing the surrounding script tag.
    let proof_literal = serde_json::to_string(proof_text)
        .expect("strings serialize to JSON")
        .replace('<', "\\u003c");
    let mut page = String::with_capacity(
        PAGE_HEAD.len() + PROOF_VIEWER_JS.len() + proof_literal.len() + PAGE_TAIL.len() + 32,
    );
    page.push_str(PAGE_HEAD);
    page.push_str(PROOF_VIEWER_JS);
    page.push_str("\nconst proofText = ");
    page.push_str(&proof_literal);
    page.push_str(PAGE_TAIL);
    page
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewer_can_be_inlined_in_a_script_tag() {
        assert!(!PROOF_VIEWER_JS.contains("</script"));
    }

    #[test]
    fn proof_text_cannot_close_the_script_tag() {
        let page = proof_html("(Fiat (= \"</script>\" \"</script>\"))");
        assert_eq!(page.matches("</script>").count(), 1);
    }
}

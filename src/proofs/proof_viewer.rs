//! egglog's proof viewer, and the standalone pages `prove-html` writes with it.

/// The proof viewer: a dependency-free ES module whose `mount(element, proofText,
/// { renderTerm })` renders the text printed by a `prove` command. It matches
/// this version of egglog's proof format. See `proof-viewer/README.md`.
pub const VIEWER_JS: &str = include_str!("../../proof-viewer/egglog-proof-viewer.mjs");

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
<details><summary>Proof text</summary><pre id="proof-text">
"#;

const PAGE_MIDDLE: &str = r#"</pre></details>
<script type="module">
"#;

const PAGE_TAIL: &str = r#"
mount("proof", document.getElementById("proof-text").textContent);
</script>
</body>
</html>
"#;

/// A self-contained HTML page that renders `proof_text`, the output of a
/// `prove` command, with the default term renderer.
pub(crate) fn proof_html(proof_text: &str) -> String {
    // The proof text goes in a <pre> as escaped HTML; the page reads it back
    // from there. (The parser drops the newline that starts PAGE_HEAD's <pre>.)
    let escaped = proof_text
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    [PAGE_HEAD, &escaped, PAGE_MIDDLE, VIEWER_JS, PAGE_TAIL].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewer_can_be_inlined_in_a_script_tag() {
        assert!(!VIEWER_JS.contains("</script"));
    }

    #[test]
    fn proof_text_is_escaped() {
        let page = proof_html("(Fiat (= \"</script>&\" \"</script>&\"))");
        assert_eq!(page.matches("</script>").count(), 1);
        assert!(page.contains("(Fiat (= \"&lt;/script&gt;&amp;\" \"&lt;/script&gt;&amp;\"))"));
    }
}

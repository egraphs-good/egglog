//! egglog's proof viewer, and the standalone pages `--visualize-proofs` writes with it.

/// The proof viewer: a dependency-free ES module whose `mount(element, proofText,
/// { renderTerm })` renders the text printed by a `prove` command. It matches
/// this version of egglog's proof format. See `proof-viewer/README.md`.
pub const VIEWER_JS: &str = include_str!("../../proof-viewer/egglog-proof-viewer.mjs");

#[cfg(feature = "bin")]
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

#[cfg(feature = "bin")]
const PAGE_PROGRAM: &str = r#"</pre></details>
<pre id="program-text" hidden>
"#;

#[cfg(feature = "bin")]
const PAGE_MIDDLE: &str = r#"</pre>
<script type="module">
"#;

#[cfg(feature = "bin")]
const PAGE_TAIL: &str = r#"
const text = (id) => document.getElementById(id).textContent;
mount("proof", text("proof-text"), { program: text("program-text") });
</script>
</body>
</html>
"#;

/// A self-contained HTML page that renders `proof_text`, the output of a
/// `prove` command, with the default term renderer. `program` is the egglog
/// program that printed it.
#[cfg(feature = "bin")]
pub(crate) fn proof_html(proof_text: &str, program: &str) -> String {
    // The texts go in <pre>s as escaped HTML; the page reads them back from
    // there. (The parser drops the newline that starts a <pre>.)
    let escape = |text: &str| {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    [
        PAGE_HEAD,
        &escape(proof_text),
        PAGE_PROGRAM,
        &escape(program),
        PAGE_MIDDLE,
        VIEWER_JS,
        PAGE_TAIL,
    ]
    .concat()
}

#[cfg(all(test, feature = "bin"))]
mod tests {
    use super::*;

    #[test]
    fn viewer_can_be_inlined_in_a_script_tag() {
        assert!(!VIEWER_JS.contains("</script"));
    }

    #[test]
    fn proof_text_is_escaped() {
        let page = proof_html(
            "(Fiat (= \"</script>&\" \"</script>&\"))",
            "(check (= \"</script>&\" \"</script>&\"))",
        );
        assert_eq!(page.matches("</script>").count(), 1);
        assert!(page.contains("(Fiat (= \"&lt;/script&gt;&amp;\" \"&lt;/script&gt;&amp;\"))"));
        assert!(page.contains("(check (= \"&lt;/script&gt;&amp;\" \"&lt;/script&gt;&amp;\"))"));
    }
}

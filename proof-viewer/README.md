# egglog proof viewer

An interactive view of the proofs printed by egglog's `prove` command. It shows
the chain of rewrites from one side of the proven equality to the other; each
step's justification (rule, substitution, premises) expands one level at a time.

## Quick look: `prove-html`

```
(prove-html "proof.html" (= $expr1 $expr2))
```

Run with `--proofs`. `prove-html` proves its facts like `prove`, prints the same
proof, and writes a standalone page that renders it with the default term
renderer.

## Embedding

`egglog-proof-viewer.mjs` is a dependency-free ES module. Rust embedders get
it from `egglog::proof::VIEWER_JS`, which always matches the proofs their egglog
prints; serve that text as the module (or load it from a `Blob` URL).

```html
<div id="proof"></div>
<script type="module">
  import { mount } from "./egglog-proof-viewer.mjs";
  mount("proof", proofText, { renderTerm });
</script>
```

- `proofText` is the text printed by one `prove` command.
- `renderTerm(term, { highlight })` is optional. `term` is `{ kind: "app", op, args }`
  or `{ kind: "lit", type, text }` (`type` is `int`, `float`, `bool`, `string`,
  `unit`, or `other`). `highlight` is the path of child indices to the subterm a
  step rewrote, or `null`. Return a DOM node, or a string for plain text. The
  default renders the term as an s-expression.

Sub-proofs are labelled (`P1`, `P2`, ...) in a stable breadth-first order. A
sub-proof used in several places keeps its label everywhere and can be
expanded wherever it appears.

## Tests

`node --test proof-viewer/test/` checks parsing and flattening against the
proofs snapshotted by `tests/proof_viewer.rs`. If egglog's proof printing
changes, update those snapshots with `cargo insta` and rerun the node tests.

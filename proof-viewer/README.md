# egglog proof viewer

An interactive view of the proofs printed by egglog's `prove` command.

- **Equalities** are a chain of terms, each obtained from the one before by one
  step (a rule, given fact, merge, or container normalization) applied to the
  highlighted subterm. Symmetry, transitivity, and congruence are flattened.
- **Premises.** egglog applies a rule to a term *equal* to the one in the chain;
  the premise proving that equality is a nested chain, captioned with the rule
  it is a premise of. Small nested chains start expanded; larger ones are one
  row with their step count until clicked.
- **Steps** expand to the rule, with each variable colored the same in the rule
  text and in the instance it rewrote, then any other conditions and the full
  substitution.
- **Facts** (a relation holding, or a term existing) are a derivation tree.
- **Big proofs.** Shared sub-proofs are never unfolded ahead of time and long
  chains render a page at a time, so the view stays fast for any proof size.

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
- `renderTerm(term, { highlights })` is optional. `term` is `{ kind: "app", op, args }`
  or `{ kind: "lit", type, text }` (`type` is `int`, `float`, `bool`, `string`,
  `unit`, or `other`). `highlights` lists `{ path, class }`: `path` is the child
  indices of a subterm, and `class` is `epv-hl` for the subterm a step rewrote
  or `epv-v0` ... `epv-v5` for a rule variable's binding. Return a DOM node, or
  a string for plain text. The default renders the term as an s-expression.

Nested chains, conditions, and derivation premises are labelled (`P1`, `P2`,
...): those in the top-level view first, in reading order, then those inside
them. A sub-proof used in several places keeps its label everywhere and can be
expanded wherever it appears.

## Tests

`node --test proof-viewer/test/` checks parsing and flattening against the
proofs snapshotted by `tests/proof_viewer.rs`. If egglog's proof printing
changes, update those snapshots with `cargo insta` and rerun the node tests.

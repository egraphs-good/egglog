# egglog proof viewer

An interactive view of the proofs printed by egglog's `prove` command.

- **Equalities** read like term rewriting: a chain of terms, each obtained from
  the one before by one step (a rule, a fact added at top level, a merge, or a
  container normalization), with `by` and the rule as written in the program
  in a column beside it (below it in narrow panes); the column fits the widest
  rule, up to half the pane. A rule given a `:name` shows its name. When a rule
  has several actions, the one that made the step is outlined and the others
  faded. A step by the same rule as the one before says so. The subterm a step
  rewrote is outlined in the term above and filled in its own term, in one
  color per step (alternating between neighbouring steps), with an arrow
  between them when nothing lies in between. A rule that matched neither term
  (one that unions two variables of what it matched, say) shows the fact it
  matched, with the two terms marked inside it. Symmetry, transitivity, and
  congruence are flattened. When egglog applied a rule to a term equal to the
  one in the chain, the steps to that term come first. Detours back to an
  earlier term are left out.
- **Outlines.** A chain shows at most 8 rows at a time. A row can stand for
  several steps (a rule application with the steps to its match, a stretch of
  a long chain, or a sub-proof used in several places, labelled `P1`, `P2`,
  ... the same wherever it appears), read as `term1 = ⋯ = term2`, and opens in
  place into its own outline, so big proofs are explored a level at a time.
  Shared sub-proofs are never unfolded ahead of time, so the view stays fast
  for any proof size.
- **Terms** are laid out like egglog prints them, to fit the pane (and again
  when it is resized): on one line if they fit, otherwise one argument per
  line. A row of a function reads `(f inputs) -> output`. In a term too big for
  one line, long subterms that egglog's printer named with `let` (because they
  are repeated) are shown by that name; click a name to see the subterm.
- **Steps** open (▸) to the other facts the rule's query matched, each with how
  it holds, and the substitution: the rule as written with each variable
  replaced by `variable: term`, each variable in its own color.
- **Facts** (a relation holding, or a term existing) are a derivation tree.
  Long lists of facts show ten at first.

## Quick look: `--visualize-proofs`

```
egglog --visualize-proofs proofs/ program.egg
```

Runs the program with proofs on and writes each `prove` command's proof to
`proofs/program-1.html`, `proofs/program-2.html`, …: standalone pages that render
it with the default term renderer. Each page carries the program's source, for
the viewer to show its rules and functions. `-P` is short for
`--visualize-proofs`.

## Embedding

`egglog-proof-viewer.mjs` is a dependency-free ES module. Rust embedders get
it from `egglog::proof::VIEWER_JS`, which always matches the proofs their egglog
prints; serve that text as the module (or load it from a `Blob` URL).

```html
<div id="proof"></div>
<script type="module">
  import { mount } from "./egglog-proof-viewer.mjs";
  mount("proof", proofText, { program, renderTerm, width });
</script>
```

- `proofText` is the text printed by one `prove` command.
- `program` is optional: the egglog program that printed the proof. With it,
  rules are shown as written (without it, as the proof names them: egglog's
  printed form, or the `:name`), and rows of functions as
  `(f inputs) -> output`.
- `width` is optional: the columns terms are laid out in. By default, what fits
  in the element, laid out again when it is resized.
- `renderTerm(term, { highlights, width, names, functions })` is optional. `term` is
  `{ kind: "app", op, args }` or `{ kind: "lit", type, text }` (`type` is `int`,
  `float`, `bool`, `string`, `unit`, or `other`). `highlights` lists
  `{ path, kind, pair, class }`: `path` is the child indices of a subterm;
  `kind` is `"from"` for the subterm the next step rewrites or `"to"` for the
  subterm the step on this row produced; `pair` (0 or 1) is the same for the
  two ends of one step and differs between neighbouring steps; and `class`
  holds the viewer's classes for these (`epv-from`/`epv-to` and
  `epv-rw0`/`epv-rw1`). `names` maps a term's `key` to the name egglog's printer
  gave it, and `functions` (given a program) maps each function to its number
  of inputs; its row's last argument is the output. Return a DOM node, or a
  string for plain text. The default lays the
  term out as an s-expression (see Terms above).

## Tests

`make test` runs `node --test proof-viewer/test/*.test.mjs` (Node 18+), which checks
parsing, outlines, term layout, and finding rules in their programs against
the proofs snapshotted by
`tests/proof_viewer.rs`. If egglog's proof printing changes, update those
snapshots with `cargo insta` and rerun the node tests.

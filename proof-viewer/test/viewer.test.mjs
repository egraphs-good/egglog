// Tests for the proof viewer's parsing and flattening. Run with
// `node --test proof-viewer/test/`.
//
// The fixtures are the `prove` outputs snapshotted by `tests/proof_viewer.rs`,
// so these tests check the viewer against how egglog currently prints proofs.

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { flatten, parseProof, subproofs, termToString } from "../egglog-proof-viewer.mjs";

const snapshots = join(dirname(fileURLToPath(import.meta.url)), "../../tests/snapshots");

/** Proof texts from the insta snapshots (one proof each), grouped by example name. */
function fixtures() {
  const result = new Map();
  for (const file of readdirSync(snapshots).sort()) {
    const match = file.match(/^proof_viewer__fixture_(.+)_(\d+)\.snap$/);
    if (!match) continue;
    // An insta snapshot is a `---`-delimited header followed by the contents.
    const proof = readFileSync(join(snapshots, file), "utf8").split(/^---$/m).slice(2).join("---");
    if (!result.has(match[1])) result.set(match[1], []);
    result.get(match[1]).push(proof);
  }
  return result;
}

function allProofs(root) {
  const seen = new Set([root]);
  const queue = [root];
  for (let i = 0; i < queue.length; i++) {
    for (const sub of subproofs(queue[i])) {
      if (!seen.has(sub)) {
        seen.add(sub);
        queue.push(sub);
      }
    }
  }
  return queue;
}

test("fixtures exist", () => {
  assert.ok(fixtures().size >= 5);
});

test("every fixture parses and every sub-proof flattens into a connected chain", () => {
  for (const [name, proofs] of fixtures()) {
    for (const text of proofs) {
      const root = parseProof(text);
      const labels = new Set();
      for (const proof of allProofs(root)) {
        if (proof.kind === "Eval") continue;
        const chain = flatten(proof);
        assert.ok(chain.connected, `${name}: ${proof.kind} proof does not connect`);
        assert.equal(chain.terms[0].key, proof.lhs.key, name);
        assert.equal(chain.terms.at(-1).key, proof.rhs.key, name);
        assert.equal(chain.steps.length + 1, chain.terms.length, name);
        if (["Rule", "Fiat", "Merge"].includes(proof.kind)) assert.ok(proof.label, `${name}: unlabelled ${proof.kind}`);
        if (proof.label) {
          assert.ok(!labels.has(proof.label), `${name}: duplicate label ${proof.label}`);
          labels.add(proof.label);
        }
      }
    }
  }
});

test("eqsat-basic: two top-level rewrites, the second under congruence", () => {
  const [text] = fixtures().get("eqsat_basic_proof");
  const chain = flatten(parseProof(text));
  assert.deepEqual(chain.terms.map(termToString), [
    '(Mul (Num 2) (Add (Var "x") (Num 3)))',
    '(Add (Mul (Num 2) (Num 3)) (Mul (Num 2) (Var "x")))',
    '(Add (Num 6) (Mul (Num 2) (Var "x")))',
  ]);
  assert.deepEqual(
    chain.steps.map((s) => s.path),
    [[], [0]],
  );
  assert.deepEqual(
    chain.steps.map((s) => s.backwards),
    [true, false],
  );
  assert.equal(chain.steps[0].proof.name, "(rewrite (Add a b) (Add b a))");
  // The congruence's base proves that the term exists.
  assert.equal(chain.notes[1].length, 1);
});

test("path: an existence proof has no steps, just its derivation", () => {
  const [text] = fixtures().get("path_proof");
  const root = parseProof(text);
  const chain = flatten(root);
  assert.equal(chain.steps.length, 0);
  assert.deepEqual(chain.notes[0], [root]);
  assert.equal(root.label, "P1");
  assert.deepEqual(
    root.premises.map((p) => p.label),
    ["P2", "P3"],
  );
  assert.deepEqual(
    root.substitution.map((e) => `${e.variable}=${termToString(e.term)}`),
    ["z=4", "x=1", "y=3"],
  );
});

test("container-set-collapse: congruence into a container, then normalization", () => {
  const [text] = fixtures().get("container_set_collapse");
  const root = parseProof(text);
  assert.equal(root.name, "@prove_exists_rule");
  const transitive = root.premises.find((p) => p.kind === "Trans");
  const chain = flatten(transitive.right);
  assert.deepEqual(chain.terms.map(termToString), [
    "(Holds (set-of (A) (B)))",
    "(Holds (set-of (A) (A)))",
    "(Holds (set-of (A)))",
  ]);
  assert.deepEqual(
    chain.steps.map((s) => s.path),
    [[0, 1], [0]],
  );
  assert.equal(chain.steps[1].proof.kind, "ContainerNormalize");
});

test("shared sub-proofs are one object with one label", () => {
  const [text] = fixtures().get("commute_collapse");
  const root = parseProof(text);
  const sym = root.left;
  const premise = root.right.inner.premises[0];
  assert.equal(sym, premise);
  assert.equal(sym.uses, 2);
});

test("literals", () => {
  const proof = parseProof('(Fiat (= (F "a \\"q\\" \\\\" () -3 2.5 true) (F "a \\"q\\" \\\\" () -3 2.5 true)))');
  const [str, unit, int, float, bool] = proof.lhs.args;
  assert.equal(str.type, "string");
  assert.equal(str.value, 'a "q" \\');
  assert.equal(termToString(proof.lhs), '(F "a \\"q\\" \\\\" () -3 2.5 true)');
  assert.deepEqual(
    [unit, int, float, bool].map((t) => t.type),
    ["unit", "int", "float", "bool"],
  );
});

test("symmetry reverses a chain and flips each step", () => {
  const proof = parseProof(`
    (let p (Trans (= (A) (C)) (Fiat (= (A) (B))) (Fiat (= (B) (C)))))
    (Sym (= (C) (A)) p)`);
  const chain = flatten(proof);
  assert.deepEqual(chain.terms.map(termToString), ["(C)", "(B)", "(A)"]);
  assert.deepEqual(
    chain.steps.map((s) => s.backwards),
    [true, true],
  );
});

test("nested congruence lifts steps to the full term", () => {
  const proof = parseProof(`
    (Congr (= (F (G (A))) (F (G (B))))
      (Fiat (= (F (G (A))) (F (G (A)))))
      (Congr (= (G (A)) (G (B))) (Fiat (= (G (A)) (G (A)))) (Fiat (= (A) (B))) 0)
      0)`);
  const chain = flatten(proof);
  assert.deepEqual(chain.terms.map(termToString), ["(F (G (A)))", "(F (G (B)))"]);
  assert.deepEqual(chain.steps[0].path, [0, 0]);
});

test("malformed input is rejected", () => {
  assert.throws(() => parseProof("(Fiat (= (A) (A))"), /unbalanced/);
  assert.throws(() => parseProof("(Bogus (= (A) (A)))"), /unknown proof step/);
  assert.throws(() => parseProof(""), /no proof/);
});

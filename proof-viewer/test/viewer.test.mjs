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

import { chainItems, flatten, isReflexive, parseProof, ruleShape, stepCount, subproofs, termToString } from "../egglog-proof-viewer.mjs";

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

const show = (chain) => chain.terms.map(termToString);

test("fixtures exist", () => {
  assert.ok(fixtures().size >= 5);
});

test("every sub-proof of every fixture flattens into a connected chain", () => {
  for (const [name, proofs] of fixtures()) {
    for (const text of proofs) {
      const labels = new Set();
      for (const proof of allProofs(parseProof(text))) {
        if (proof.kind === "Eval") continue;
        const chain = flatten(proof);
        assert.ok(chain.connected, `${name}: ${proof.kind} proof does not connect`);
        assert.equal(chain.terms[0].key, proof.lhs.key, name);
        assert.equal(chain.terms.at(-1).key, proof.rhs.key, name);
        assert.equal(BigInt(chain.steps.length), stepCount(proof), name);
        if (proof.label) {
          assert.ok(!labels.has(proof.label), `${name}: duplicate label ${proof.label}`);
          labels.add(proof.label);
        }
      }
    }
  }
});

test("eqsat-basic: the premise a rule matched through is a nested chain before it", () => {
  const [text] = fixtures().get("eqsat_basic_proof");
  const chain = flatten(parseProof(text));
  assert.deepEqual(show(chain), [
    '(Mul (Num 2) (Add (Var "x") (Num 3)))',
    '(Add (Mul (Num 2) (Var "x")) (Mul (Num 2) (Num 3)))',
    '(Add (Mul (Num 2) (Num 3)) (Mul (Num 2) (Var "x")))',
    '(Add (Num 6) (Mul (Num 2) (Var "x")))',
  ]);
  assert.deepEqual(
    chain.steps.map((s) => s.proof.name),
    [
      "(rewrite (Mul a (Add b c)) (Add (Mul a b) (Mul a c)))",
      "(rewrite (Add a b) (Add b a))",
      "(rewrite (Mul (Num a) (Num b)) (Num (* a b)))",
    ],
  );
  // Every rewrite applies left to right, to the subterm at `path`.
  assert.deepEqual(
    chain.steps.map((s) => [s.direction, s.path]),
    [
      [1, []],
      [1, []],
      [1, [0]],
    ],
  );
  // Distributivity is the premise that lets commutativity match.
  const [nesting] = chain.steps[0].nesting;
  assert.equal(nesting.rule, chain.steps[1].proof);
  assert.equal(nesting.proof.label, "P1");
  assert.deepEqual(
    chain.steps.slice(1).map((s) => s.nesting.length),
    [0, 0],
  );
  // The rule step rewrote exactly the term its pattern matched.
  assert.equal(termToString(chain.steps[1].redex), '(Add (Mul (Num 2) (Var "x")) (Mul (Num 2) (Num 3)))');
});

test("path: a proof that a fact holds is a derivation, not a chain", () => {
  const [text] = fixtures().get("path_proof");
  const root = parseProof(text);
  assert.ok(isReflexive(root));
  assert.equal(flatten(root).steps.length, 0);
  assert.equal(root.label, undefined);
  assert.deepEqual(
    root.premises.map((p) => `${p.label} ${termToString(p.lhs)}`),
    ["P1 (path 1 3)", "P2 (edge 3 4)"],
  );
  assert.deepEqual(
    root.premises[0].premises.map((p) => p.label),
    ["P3", "P4"],
  );
});

test("container-set-collapse: congruence into a container, then normalization", () => {
  const [text] = fixtures().get("container_set_collapse");
  const root = parseProof(text);
  assert.equal(root.name, "@prove_exists_rule");
  const transitive = root.premises.find((p) => p.kind === "Trans");
  const chain = flatten(transitive.right);
  assert.deepEqual(show(chain), ["(Holds (set-of (A) (B)))", "(Holds (set-of (A) (A)))", "(Holds (set-of (A)))"]);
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
  assert.ok(sym.label);
});

test("a rule's other premises are its conditions", () => {
  const proof = parseProof(`
    (let ab (Fiat (= (A) (B))))
    (let lo (Fiat (= (Lo (A)) (Lo (A)))))
    (Rule (= (A) (C)) (name "(rule ((= x (B)) (Lo x)) ((union x (C))))")
      (premises ab lo)
      (substitution (x (A))))`);
  const shape = ruleShape(proof);
  assert.equal(shape.before.proof.kind, "Fiat");
  assert.deepEqual(
    shape.conditions.map((q) => termToString(q.lhs)),
    ["(Lo (A))"],
  );
  assert.deepEqual(show(flatten(proof)), ["(A)", "(B)", "(C)"]);
});

test("a premise about the rule's result side comes after the step", () => {
  const proof = parseProof(`
    (Rule (= (X) (Y)) (name "r")
      (premises (Fiat (= (Y) (F (X)))))
      (substitution))`);
  const chain = flatten(proof);
  assert.deepEqual(show(chain), ["(X)", "(F (X))", "(Y)"]);
  assert.equal(chain.steps[0].direction, -1);
  assert.equal(chain.steps[1].nesting.length, 1);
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
  assert.deepEqual(show(flatten(proof)), ["(C)", "(B)", "(A)"]);
  const rule = parseProof(`
    (Sym (= (Y) (X)) (Rule (= (X) (Y)) (name "r") (premises (Fiat (= (X) (X)))) (substitution)))`);
  assert.deepEqual(
    flatten(rule).steps.map((s) => s.direction),
    [-1],
  );
});

test("nested congruence lifts steps to the full term", () => {
  const proof = parseProof(`
    (Congr (= (F (G (A))) (F (G (B))))
      (Fiat (= (F (G (A))) (F (G (A)))))
      (Congr (= (G (A)) (G (B))) (Fiat (= (G (A)) (G (A)))) (Fiat (= (A) (B))) 0)
      0)`);
  const chain = flatten(proof);
  assert.deepEqual(show(chain), ["(F (G (A)))", "(F (G (B)))"]);
  assert.deepEqual(chain.steps[0].path, [0, 0]);
});

// A chain of `n` given equalities (A 0) = (A 1) = ... = (A n), nested the way
// egglog's union-find nests `Trans`.
function longChain(n) {
  const lines = ["(let p0 (Fiat (= (A 0) (A 1))))"];
  for (let i = 1; i < n; i++) {
    lines.push(`(let p${i} (Trans (= (A 0) (A ${i + 1})) p${i - 1} (Fiat (= (A ${i}) (A ${i + 1})))))`);
  }
  lines.push(`p${n - 1}`);
  return lines.join("\n");
}

test("deeply nested proofs parse and flatten without overflowing the stack", () => {
  const proof = parseProof(longChain(100000));
  assert.equal(stepCount(proof), 100000n);
  const chain = flatten(proof);
  assert.ok(chain.connected);
  assert.equal(termToString(chain.terms.at(-1)), "(A 100000)");
});

test("chains are generated lazily, however large the shared proof unfolds", () => {
  // Each level uses the one below three times, so the chain has 3^60 steps.
  const lines = ["(let p0 (Fiat (= (A) (B))))"];
  for (let i = 1; i <= 60; i++) {
    lines.push(`(let q${i} (Sym (= (B) (A)) p${i - 1}))`);
    lines.push(`(let p${i} (Trans (= (A) (B)) p${i - 1} (Trans (= (B) (B)) q${i} p${i - 1})))`);
  }
  lines.push("p60");
  const proof = parseProof(lines.join("\n"));
  assert.equal(stepCount(proof), 3n ** 60n);
  const items = chainItems(proof);
  const first = Array.from({ length: 5 }, () => items.next().value);
  assert.deepEqual(
    first.map((s) => termToString(s.to)),
    ["(B)", "(A)", "(B)", "(A)", "(B)"],
  );
  const { steps, truncated } = flatten(proof, { limit: 1000 });
  assert.ok(truncated);
  assert.equal(steps.length, 1000);
});

test("malformed input is rejected", () => {
  assert.throws(() => parseProof("(Fiat (= (A) (A))"), /unbalanced/);
  assert.throws(() => parseProof("(Bogus (= (A) (A)))"), /unknown proof step/);
  assert.throws(() => parseProof(""), /no proof/);
});

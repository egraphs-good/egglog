// Tests for the proof viewer's parsing, outlines, and term layout. `make test`
// runs them.
//
// The fixtures are the `prove` outputs snapshotted by `tests/proof_viewer.rs`,
// so these tests check the viewer against how egglog currently prints proofs.

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  app,
  chainItems,
  chainOutline,
  findRule,
  flatten,
  isReflexive,
  layoutTermText,
  openSegment,
  parseProof,
  readProgram,
  ruleShape,
  stepCount,
  subproofs,
  termToString,
  usedAction,
} from "../egglog-proof-viewer.mjs";

const tests = join(dirname(fileURLToPath(import.meta.url)), "../../tests");
const snapshots = join(tests, "snapshots");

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

/** The programs that printed the fixtures, by example name. */
function programs() {
  const result = new Map();
  for (const dir of ["proofs", "web-demo/proofs"]) {
    for (const file of readdirSync(join(tests, dir))) {
      if (file.endsWith(".egg")) result.set(file.slice(0, -4).replaceAll("-", "_"), readFileSync(join(tests, dir, file), "utf8"));
    }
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

// Opens every group and range of an outline, checking that each level has at
// most 8 rows that connect and never revisit a term, and that each row's steps
// lead from its start to its end.
function openAll(segments) {
  assert.ok(segments.length <= 8, `${segments.length} rows`);
  const terms = new Set([segments[0]?.from.key]);
  for (const [i, s] of segments.entries()) {
    if (i > 0) assert.equal(s.from.key, segments[i - 1].to.key);
    assert.ok(!terms.has(s.to.key), "a level of the outline revisits a term");
    terms.add(s.to.key);
  }
  return segments.flatMap((s) => {
    if (s.type === "step") return [s];
    const opened = openSegment(s);
    assert.ok(opened.length > 1 || opened[0].type === "step", "opening a row shows just one row");
    const steps = openAll(opened);
    assert.ok(BigInt(steps.length) <= s.steps);
    assert.equal(steps[0].from.key, s.from.key);
    assert.equal(steps.at(-1).to.key, s.to.key);
    return steps;
  });
}

test("fixtures exist", () => {
  assert.ok(fixtures().size >= 5);
});

test("every sub-proof of every fixture flattens into a connected chain", () => {
  for (const [name, proofs] of fixtures()) {
    for (const text of proofs) {
      for (const proof of allProofs(parseProof(text))) {
        if (proof.kind === "Eval") continue;
        const chain = flatten(proof);
        assert.ok(chain.connected, `${name}: ${proof.kind} proof does not connect`);
        assert.equal(chain.terms[0].key, proof.lhs.key, name);
        assert.equal(chain.terms.at(-1).key, proof.rhs.key, name);
        assert.equal(BigInt(chain.steps.length), stepCount(proof), name);
        // Opening the whole outline gives the same steps, without detours.
        if (isReflexive(proof)) continue;
        const opened = openAll(chainOutline(proof));
        assert.equal(opened.at(-1).to.key, proof.rhs.key, name);
        if (new Set(chain.terms.map((t) => t.key)).size === chain.terms.length) {
          assert.deepEqual(
            opened.map((s) => [s.proof, s.to.key]),
            chain.steps.map((s) => [s.proof, s.to.key]),
            name,
          );
        } else {
          assert.ok(opened.length < chain.steps.length, name);
        }
      }
    }
  }
});

test("eqsat-basic: the steps to the term a rule matched come before the rule", () => {
  const [text] = fixtures().get("eqsat_basic_proof");
  const root = parseProof(text);
  const chain = flatten(root);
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
  // Three steps fit in one level of the outline.
  assert.deepEqual(
    chainOutline(root).map((s) => s.type),
    ["step", "step", "step"],
  );
  // The rule step rewrote exactly the term its pattern matched.
  assert.equal(termToString(chain.steps[1].redex), '(Add (Mul (Num 2) (Var "x")) (Mul (Num 2) (Num 3)))');
});

test("path: a proof that a fact holds is a derivation, not a chain", () => {
  const [text] = fixtures().get("path_proof");
  const root = parseProof(text);
  assert.ok(isReflexive(root));
  assert.equal(flatten(root).steps.length, 0);
  assert.deepEqual(
    root.premises.map((p) => termToString(p.lhs)),
    ["(path 1 3)", "(edge 3 4)"],
  );
  assert.deepEqual(
    root.premises[0].premises.map((p) => termToString(p.lhs)),
    ["(path 1 2)", "(edge 2 3)"],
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

test("shared sub-proofs are one object", () => {
  const [text] = fixtures().get("commute_collapse");
  const root = parseProof(text);
  const sym = root.left;
  const premise = root.right.inner.premises[0];
  assert.equal(sym, premise);
  assert.equal(sym.uses, 2);
});

test("a sub-proof used in several places stays one group in the outline", () => {
  const proof = parseProof(`
    (let s (Trans (= (A) (D)) (Fiat (= (A) (B))) (Trans (= (B) (D)) (Fiat (= (B) (C))) (Fiat (= (C) (D))))))
    (Trans (= (A) (A)) s (Sym (= (D) (A)) s))`);
  const outline = chainOutline(proof);
  assert.deepEqual(
    outline.map((s) => [s.type, s.steps]),
    [
      ["group", 3n],
      ["group", 3n],
    ],
  );
  assert.equal(outline[0].proof, outline[1].proof);
  assert.deepEqual(
    openSegment(outline[1]).map((s) => termToString(s.to)),
    ["(C)", "(B)", "(A)"],
  );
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
  // The outline splits the chain into at most 8 rows at each level.
  let outline = chainOutline(proof);
  assert.equal(
    outline.reduce((n, s) => n + (s.type === "step" ? 1n : s.steps), 0n),
    100000n,
  );
  let depth = 0;
  for (; outline[0].type !== "step"; depth++) {
    assert.ok(outline.length <= 8);
    outline = openSegment(outline[0]);
  }
  assert.ok(depth <= 8, `${depth} levels`);
  assert.equal(termToString(outline[0].to), "(A 1)");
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
  // Without its detours it is the one fact it repeats, shown at once rather
  // than as 60 rows that each open into just the next.
  const outline = chainOutline(proof);
  assert.equal(outline.length, 1);
  assert.equal(outline[0].type, "step");
  assert.equal(termToString(outline[0].to), "(B)");
});

test("the outline skips detours back to an earlier term", () => {
  const proof = parseProof(`
    (Trans (= (A) (D))
      (Trans (= (A) (A)) (Fiat (= (A) (B))) (Trans (= (B) (A)) (Fiat (= (B) (C))) (Fiat (= (C) (A)))))
      (Fiat (= (A) (D))))`);
  assert.equal(stepCount(proof), 4n);
  assert.deepEqual(
    chainOutline(proof).map((s) => termToString(s.to)),
    ["(D)"],
  );
});

test("terms are laid out like egglog prints them", () => {
  const term = parseProof(`(Fiat (= (Add (Mul (Num 2) (Var "x")) (Mul (Num 2) (Num 3))) (Add (Num 1) (Num 1))))`).lhs;
  assert.equal(layoutTermText(term, { width: 80 }), '(Add (Mul (Num 2) (Var "x")) (Mul (Num 2) (Num 3)))');
  assert.equal(
    layoutTermText(term, { width: 30 }),
    ['(Add', '  (Mul (Num 2) (Var "x"))', "  (Mul (Num 2) (Num 3)))"].join("\n"),
  );
  assert.equal(
    layoutTermText(term, { width: 24 }),
    ["(Add", "  (Mul", "    (Num 2)", '    (Var "x"))', "  (Mul (Num 2) (Num 3)))"].join("\n"),
  );
});

test("rules are found in the program that printed the proof, as written", () => {
  const sources = programs();
  for (const [name, proofs] of fixtures()) {
    const program = readProgram(sources.get(name));
    for (const text of proofs) {
      for (const p of allProofs(parseProof(text))) {
        if (p.kind !== "Rule" || p.name.startsWith("@") || p.name.includes("prove_exists_rule")) continue;
        const source = findRule(program, p.name);
        assert.ok(source, `${name}: ${p.name}`);
        assert.ok(sources.get(name).includes(source.text));
      }
    }
  }
  // Rules without `:name` are named by egglog's printed form: `"` as `'`, each
  // `_` a fresh variable, and keyword arguments in its own order.
  const program = readProgram(`
(function lo (Math) i64 :merge (min old new))
(rule ((= a (Var _)) (= s "x"))
      ((union a (Add a (Const 0))))
      :name   "add zero")
(rewrite (Mul a b) (Mul b a) :ruleset fold :when ((> (lo a) 0)))
(datatype Math (Num i64))`);
  assert.deepEqual([...program.functions], [["lo", 1]]);
  assert.equal(findRule(program, "add zero").text.split("\n").length, 3);
  assert.equal(findRule(program, "add zero").column, 0);
  const rewrite = findRule(program, "(rewrite (Mul a b) (Mul b a) :when ((> (lo a) 0)) :ruleset fold)");
  assert.equal(rewrite.text, "(rewrite (Mul a b) (Mul b a) :ruleset fold :when ((> (lo a) 0)))");
  assert.equal(findRule(readProgram('(rule ((= a (Var _ "x"))) ((A a)))'), "(rule ((= a (Var @__3 'x')))\n      ((A a))\n       )")?.text, '(rule ((= a (Var _ "x"))) ((A a)))');
  assert.equal(findRule(program, "a name not in the program"), null);
});

test("a rule with several actions marks the one that produced the step's fact", () => {
  const rule = "(rule ((= e (Add x y)))\n      ((union e (Add y x))\n       (union e (Mul x y))\n       (set (lo e) 1)))";
  const proof = (lhs, rhs, bindings) => ({
    lhs,
    rhs,
    substitution: Object.entries(bindings).map(([variable, term]) => ({ variable, term })),
  });
  const [x, y] = [app("X", []), app("Y", [])];
  const e = app("Add", [x, y]);
  const bindings = { e, x, y };
  assert.equal(usedAction(rule, proof(e, app("Mul", [x, y]), bindings)), "(union e (Mul x y))");
  assert.equal(usedAction(rule, proof(app("Add", [y, x]), e, bindings)), "(union e (Add y x))");
  const row = parseProof("(Fiat (= (lo (Add (X) (Y)) 1) (lo (Add (X) (Y)) 1)))");
  assert.equal(usedAction(rule, proof(row.lhs, row.rhs, bindings)), "(set (lo e) 1)");
  // Nothing to mark when the rule has one action, or no action matches.
  assert.equal(usedAction("(rule ((= e (Add x y))) ((union e (Add y x))))", proof(app("Add", [y, x]), e, bindings)), null);
  assert.equal(usedAction(rule, proof(e, x, bindings)), null);
});

test("a function's row is shown as its inputs, an arrow, and its output", () => {
  const functions = new Map([["lo", 1]]);
  const row = parseProof("(Fiat (= (lo (Add (X) (Y)) 1) (lo (Add (X) (Y)) 1)))").lhs;
  assert.equal(layoutTermText(row, { functions }), "(lo (Add (X) (Y))) -> 1");
  assert.equal(layoutTermText(row, { functions, width: 16 }), "(lo\n  (Add (X) (Y)))\n-> 1");
  // A constructor, or a call without its output, is a plain term.
  assert.equal(layoutTermText(row, {}), "(lo (Add (X) (Y)) 1)");
  assert.equal(layoutTermText(app("lo", [app("X", [])]), { functions }), "(lo (X))");
});

test("long subterms egglog's printer named are shown by name when a term does not fit", () => {
  const big = '(Pair (Long "aaaaaaaaaaaaaaaaaaaa") (Long "bbbbbbbbbbbbbbbbbbbb"))';
  const root = parseProof(`
    (let t_1 ${big})
    (let t_2 (Small 1))
    (Fiat (= (F t_1 t_2 (G t_1)) (F t_1 t_2 (G t_1))))`);
  assert.equal(root.termNames.get(parseProof(`(Fiat (= ${big} ${big}))`).lhs.key), "t_1");
  const term = root.lhs;
  const options = { width: 40, names: root.termNames };
  // Small named terms are shown in full; the long one by name.
  assert.equal(layoutTermText(term, options), "(F t_1 (Small 1) (G t_1))");
  // A term that fits is shown in full.
  assert.equal(layoutTermText(term, { ...options, width: 200 }), term.key);
  // So is a subterm with a highlight in it.
  assert.equal(
    layoutTermText(term, { ...options, highlights: [{ path: [0, 1], class: "epv-hl" }] }),
    ["(F", "  (Pair", '    (Long "aaaaaaaaaaaaaaaaaaaa")', '    (Long "bbbbbbbbbbbbbbbbbbbb"))', "  (Small 1)", "  (G t_1))"].join("\n"),
  );
});

test("malformed input is rejected", () => {
  assert.throws(() => parseProof("(Fiat (= (A) (A))"), /unbalanced/);
  assert.throws(() => parseProof("(Bogus (= (A) (A)))"), /unknown proof step/);
  assert.throws(() => parseProof(""), /no proof/);
});

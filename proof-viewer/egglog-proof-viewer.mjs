// egglog proof viewer: an interactive view of a proof printed by egglog's
// `prove` command. Dependency-free ES module.
//
//   import { mount } from "./egglog-proof-viewer.mjs";
//   mount(elementOrId, proofText, { renderTerm });
//
// `proofText` is the output of one `prove` command. An equality is shown as a
// chain of terms, each obtained from the one before by one step (a rule, given
// fact, merge, or container normalization) applied to the highlighted subterm.
// egglog applies a rule to a term *equal* to the one in the chain; the premise
// proving that equality is a nested chain next to the step. Small nested chains
// start expanded, larger ones expand on click, and long chains are shown a page
// at a time, so big proofs stay fast. A proof that a fact holds (or that a term
// exists) is shown as its derivation tree.
//
// `renderTerm(term, { highlights })` is optional. It receives a parsed term,
// `{ kind: "app", op, args }` or `{ kind: "lit", type, text }`, and returns a
// DOM node or a plain-text string. `highlights` lists `{ path, class }`: `path`
// is the child indices of a subterm, `class` is `epv-hl` for the subterm a step
// rewrote or `epv-v0` ... `epv-v5` for a rule variable's binding. The default
// renders s-expressions.

// ---------------------------------------------------------------------------
// Parsing

function tokenize(text) {
  const tokens = [];
  let i = 0;
  while (i < text.length) {
    const c = text[i];
    if (c === "(" || c === ")") {
      tokens.push({ type: c });
      i++;
    } else if (/\s/.test(c)) {
      i++;
    } else if (c === ";") {
      while (i < text.length && text[i] !== "\n") i++;
    } else if (c === '"') {
      let value = "";
      i++;
      while (i < text.length && text[i] !== '"') {
        if (text[i] === "\\" && i + 1 < text.length) i++;
        value += text[i++];
      }
      if (i >= text.length) throw new Error("unterminated string literal");
      i++;
      tokens.push({ type: "str", value });
    } else {
      let j = i;
      while (j < text.length && !/[\s()";]/.test(text[j])) j++;
      tokens.push({ type: "atom", value: text.slice(i, j) });
      i = j;
    }
  }
  return tokens;
}

// S-expressions: lists are arrays, atoms are `{ atom }`, strings are `{ str }`.
function readSexps(text) {
  const stack = [[]];
  for (const token of tokenize(text)) {
    if (token.type === "(") {
      stack.push([]);
    } else if (token.type === ")") {
      if (stack.length === 1) throw new Error("unbalanced ')'");
      const list = stack.pop();
      stack[stack.length - 1].push(list);
    } else {
      stack[stack.length - 1].push(token.type === "str" ? { str: token.value } : { atom: token.value });
    }
  }
  if (stack.length !== 1) throw new Error("unbalanced '('");
  return stack[0];
}

/** Quotes a string the way egglog prints string literals. */
function quote(s) {
  return '"' + s.replace(/[\\"]/g, (c) => "\\" + c) + '"';
}

function lit(type, text) {
  return { kind: "lit", type, text, key: text };
}

/** Builds an application term. Terms with the same `key` are equal. */
export function app(op, args) {
  return { kind: "app", op, args, key: `(${[op, ...args.map((a) => a.key)].join(" ")})` };
}

/** Prints a term as an s-expression, as egglog does. */
export function termToString(term) {
  return term.key;
}

function atomLiteral(atom) {
  if (/^-?\d+$/.test(atom)) return lit("int", atom);
  if (/^-?(\d+\.\d*(e-?\d+)?|inf|NaN)$/.test(atom)) return lit("float", atom);
  if (atom === "true" || atom === "false") return lit("bool", atom);
  return lit("other", atom);
}

// The proof-valued sub-forms of a proof form, for each kind of step.
function proofForms(list, kind, expectList) {
  switch (kind) {
    case "Eval":
    case "Fiat":
      return [];
    case "Rule":
      return expectList(list[3], "premises").slice(1);
    case "Merge":
      return [list[3], list[4]];
    case "Trans":
    case "Congr":
      return [list[2], list[3]];
    case "Sym":
    case "ContainerNormalize":
      return [list[2]];
    default:
      throw new Error(`unknown proof step ${kind}`);
  }
}

// Builds terms and proofs bottom-up with explicit stacks, so deeply nested
// proofs (long chains of `Trans`) do not overflow the call stack.
class ProofBuilder {
  constructor(env) {
    this.env = env;
    this.termMemo = new Map();
    this.proofMemo = new Map();
    this.proofsBySig = new Map();
  }

  // Follows let-bound names; generated names never clash with literals.
  deref(s) {
    for (let hops = 0; s && s.atom !== undefined && this.env.has(s.atom); hops++) {
      if (hops > this.env.size) throw new Error(`cyclic let binding ${s.atom}`);
      s = this.env.get(s.atom);
    }
    return s;
  }

  expectList(s, head, what) {
    s = this.deref(s);
    if (!Array.isArray(s) || (head !== undefined && (s.length === 0 || s[0].atom !== head))) {
      throw new Error(`expected ${what ?? `(${head} ...)`}`);
    }
    return s;
  }

  // Runs `build` on each form after the forms `deps` returns for it, memoized.
  bottomUp(root, memo, deps, build) {
    root = this.deref(root);
    const stack = [root];
    const visiting = new Set();
    while (stack.length > 0) {
      const s = stack[stack.length - 1];
      if (memo.has(s)) {
        stack.pop();
        continue;
      }
      const missing = deps(s)
        .map((d) => this.deref(d))
        .filter((d) => !memo.has(d));
      if (missing.length > 0) {
        if (visiting.has(s)) throw new Error("cyclic let bindings");
        visiting.add(s);
        stack.push(...missing);
        continue;
      }
      visiting.delete(s);
      memo.set(s, build(s));
      stack.pop();
    }
    return memo.get(root);
  }

  term(s) {
    return this.bottomUp(
      s,
      this.termMemo,
      (s) => (Array.isArray(s) ? s.slice(1) : []),
      (s) => {
        if (Array.isArray(s)) {
          if (s.length === 0) return lit("unit", "()");
          if (s[0].atom === undefined) throw new Error("expected a constructor name");
          return app(
            s[0].atom,
            s.slice(1).map((child) => this.termMemo.get(this.deref(child))),
          );
        }
        if (s.str !== undefined) return { ...lit("string", quote(s.str)), value: s.str };
        return atomLiteral(s.atom);
      },
    );
  }

  prop(s) {
    const list = this.expectList(s, "=", "an equality (= lhs rhs)");
    if (list.length !== 3) throw new Error("expected an equality (= lhs rhs)");
    return { lhs: this.term(list[1]), rhs: this.term(list[2]) };
  }

  proof(s) {
    const kindOf = (list) => list[0]?.atom;
    return this.bottomUp(
      s,
      this.proofMemo,
      (s) => {
        const list = this.expectList(s, undefined, "a proof");
        return proofForms(list, kindOf(list), (s, head) => this.expectList(s, head));
      },
      (s) => this.buildProof(this.expectList(s), kindOf(this.expectList(s))),
    );
  }

  buildProof(list, kind) {
    const child = (i) => this.proofMemo.get(this.deref(list[i]));
    let proof;
    switch (kind) {
      case "Eval":
        proof = { kind };
        break;
      case "Fiat":
        proof = { kind, ...this.prop(list[1]) };
        break;
      case "Rule":
        proof = {
          kind,
          ...this.prop(list[1]),
          name: this.expectList(list[2], "name")[1].str,
          premises: this.expectList(list[3], "premises")
            .slice(1)
            .map((p) => this.proofMemo.get(this.deref(p))),
          substitution: this.expectList(list[4], "substitution")
            .slice(1)
            .map((entry) => {
              const pair = this.expectList(entry, undefined, "a substitution entry");
              return { variable: pair[0].atom, term: this.term(pair[1]) };
            }),
        };
        break;
      case "Merge":
        proof = { kind, ...this.prop(list[1]), function: list[2].atom, old: child(3), new: child(4) };
        break;
      case "Trans":
        proof = { kind, ...this.prop(list[1]), left: child(2), right: child(3) };
        break;
      case "Sym":
        proof = { kind, ...this.prop(list[1]), inner: child(2) };
        break;
      case "Congr":
        proof = {
          kind,
          ...this.prop(list[1]),
          base: child(2),
          child: child(3),
          index: Number(this.deref(list[4]).atom),
        };
        break;
      case "ContainerNormalize":
        proof = { kind, ...this.prop(list[1]), inner: child(2) };
        break;
      default:
        throw new Error(`unknown proof step ${kind}`);
    }
    // Structurally equal proofs share one object, so they share a label.
    const sig = proofSignature(proof);
    const shared = this.proofsBySig.get(sig);
    if (shared) return shared;
    this.proofsBySig.set(sig, proof);
    return proof;
  }
}

const proofIds = new WeakMap();
let nextProofId = 0;
function proofId(proof) {
  if (!proofIds.has(proof)) proofIds.set(proof, nextProofId++);
  return proofIds.get(proof);
}

function proofSignature(p) {
  const parts = [p.kind, p.lhs?.key, p.rhs?.key];
  if (p.kind === "Rule") {
    parts.push(p.name, p.premises.map(proofId).join(","));
    parts.push(p.substitution.map((e) => `${e.variable}=${e.term.key}`).join(","));
  } else if (p.kind === "Merge") {
    parts.push(p.function, proofId(p.old), proofId(p.new));
  } else if (p.kind === "Congr") {
    parts.push(proofId(p.base), proofId(p.child), p.index);
  } else {
    for (const key of ["left", "right", "inner"]) if (p[key]) parts.push(proofId(p[key]));
  }
  return parts.join("\u0000");
}

/** The sub-proofs a proof refers to, in display order. */
export function subproofs(p) {
  switch (p.kind) {
    case "Rule":
      return p.premises;
    case "Merge":
      return [p.old, p.new];
    case "Trans":
      return [p.left, p.right];
    case "Sym":
    case "ContainerNormalize":
      return [p.inner];
    case "Congr":
      return [p.base, p.child];
    default:
      return [];
  }
}

/**
 * Parses the output of one `prove` command into a proof object.
 * Every proof except `Eval` has `lhs` and `rhs` terms; `kind` names the step.
 */
export function parseProof(text) {
  const env = new Map();
  let body = null;
  for (const form of readSexps(text)) {
    if (Array.isArray(form) && form.length === 3 && form[0].atom === "let" && form[1].atom !== undefined) {
      env.set(form[1].atom, form[2]);
    } else if (body === null) {
      body = form;
    } else {
      throw new Error("expected a single proof after the let bindings");
    }
  }
  if (body === null) throw new Error("no proof found");
  const root = new ProofBuilder(env).proof(body);
  labelProofs(root);
  return root;
}

// ---------------------------------------------------------------------------
// The shape of a proof

/** Whether `p` proves `t = t`: that a term exists, or that a fact holds. */
export function isReflexive(p) {
  return p.lhs !== undefined && p.lhs.key === p.rhs.key;
}

function isPrimitiveFact(p) {
  return p.kind === "Fiat" && p.lhs.kind === "lit" && isReflexive(p);
}

function isLeaf(p) {
  return p.kind === "Rule" || p.kind === "Fiat" || p.kind === "Merge";
}

/**
 * How a rule application proving `lhs = rhs` fits in a chain: `lhs`, then the
 * `before` premise's chain to `from`, the rule's own step from `from` to `to`,
 * then the `after` premise's chain to `rhs`. `before` and `after` are
 * `{ proof, reversed }` or null; they prove that a term in the chain equals the
 * term the rule matched. `direction` is 1 if the step goes from the rule's
 * matched side to its other side, -1 for the reverse, and 0 if both or neither
 * side was matched. `conditions` are the remaining premises worth showing.
 */
export function ruleShape(p) {
  if (p.shape) return p.shape;
  const used = new Set();
  const premiseAbout = (term) => {
    const q = p.premises.find(
      (q) => !used.has(q) && q.kind !== "Eval" && !isReflexive(q) && (q.lhs.key === term.key || q.rhs.key === term.key),
    );
    if (q) used.add(q);
    return q ?? null;
  };
  const qa = premiseAbout(p.lhs);
  const qb = premiseAbout(p.rhs);
  const before = qa && { proof: qa, reversed: qa.lhs.key !== p.lhs.key };
  const after = qb && { proof: qb, reversed: qb.rhs.key !== p.rhs.key };
  const from = qa ? (before.reversed ? qa.lhs : qa.rhs) : p.lhs;
  const to = qb ? (after.reversed ? qb.rhs : qb.lhs) : p.rhs;
  // A premise proving `t = t` for a term of the step says the rule matched t.
  const sides = [from, to, p.lhs, p.rhs].map((t) => t.key);
  const existence = (t) => p.premises.some((q) => isReflexive(q) && q.lhs.key === t.key);
  const matchedFrom = Boolean(qa) || existence(from);
  const matchedTo = Boolean(qb) || existence(to);
  const conditions = p.premises.filter(
    (q, i) =>
      p.premises.indexOf(q) === i &&
      !used.has(q) &&
      !isPrimitiveFact(q) &&
      !(isReflexive(q) && sides.includes(q.lhs.key)),
  );
  p.shape = {
    before,
    after,
    from,
    to,
    direction: matchedFrom === matchedTo ? 0 : matchedFrom ? 1 : -1,
    conditions,
  };
  return p.shape;
}

// The sub-proofs whose chains are flattened into `p`'s chain (`inline`) and
// the ones shown as nested chains (`nested`), in chain order.
function chainParts(p) {
  switch (p.kind) {
    case "Trans":
      return { inline: [p.left, p.right], nested: [] };
    case "Congr":
      return { inline: [p.base, p.child], nested: [] };
    case "Sym":
    case "ContainerNormalize":
      return { inline: [p.inner], nested: [] };
    case "Rule": {
      if (isReflexive(p)) return { inline: [], nested: [] };
      const { before, after } = ruleShape(p);
      return { inline: [], nested: [before, after].filter(Boolean).map((part) => part.proof) };
    }
    default:
      return { inline: [], nested: [] };
  }
}

// The steps `p` contributes itself, outside its sub-proofs.
function ownSteps(p) {
  if (p.kind === "ContainerNormalize") return p.inner.rhs.key === p.rhs.key ? 0n : 1n;
  if (isLeaf(p)) return isReflexive(p) ? 0n : 1n;
  return 0n;
}

// A memoized bottom-up count over the proof DAG, without recursion.
function countUp(root, memo, deps, combine) {
  const stack = [root];
  while (stack.length > 0) {
    const p = stack[stack.length - 1];
    if (memo.has(p)) {
      stack.pop();
      continue;
    }
    const missing = deps(p).filter((d) => !memo.has(d));
    if (missing.length > 0) {
      stack.push(...missing);
      continue;
    }
    memo.set(p, combine(p));
    stack.pop();
  }
  return memo.get(root);
}

const rowsMemo = new WeakMap();
const itemsMemo = new WeakMap();

/** The number of steps in `p`'s chain with every nested chain expanded (a BigInt). */
export function stepCount(p) {
  const deps = (p) => [...chainParts(p).inline, ...chainParts(p).nested];
  return countUp(p, rowsMemo, deps, (p) => deps(p).reduce((n, d) => n + rowsMemo.get(d), ownSteps(p)));
}

// The number of items in `p`'s chain, counting each nested chain as one.
function itemCount(p) {
  const deps = (p) => chainParts(p).inline;
  return countUp(p, itemsMemo, deps, (p) =>
    deps(p).reduce((n, d) => n + itemsMemo.get(d), ownSteps(p) + BigInt(chainParts(p).nested.length)),
  );
}

// ---------------------------------------------------------------------------
// Chains

function replaceChild(term, index, child) {
  if (term.kind !== "app" || index >= term.args.length) {
    throw new Error(`congruence at child ${index} of ${term.key}`);
  }
  return app(
    term.op,
    term.args.map((arg, i) => (i === index ? child : arg)),
  );
}

// Where a chain sits: `wrap` puts a term at `path` inside the enclosing term.
const TOP = { path: [], wrap: (t) => t };

function enter(place, context, index) {
  return { path: [...place.path, index], wrap: (t) => place.wrap(replaceChild(context, index, t)) };
}

function step(proof, redex, result, direction, place) {
  return {
    type: "step",
    proof,
    redex,
    result,
    direction,
    path: place.path,
    from: place.wrap(redex),
    to: place.wrap(result),
  };
}

function nested(rule, part, start, end, place) {
  return {
    type: "nested",
    rule,
    proof: part.proof,
    reversed: part.reversed,
    place,
    path: place.path,
    from: place.wrap(start),
    to: place.wrap(end),
  };
}

function flipItem(item) {
  return item.type === "step"
    ? { ...item, redex: item.result, result: item.redex, from: item.to, to: item.from, direction: -item.direction }
    : { ...item, reversed: !item.reversed, from: item.to, to: item.from };
}

// The parts of `p`'s chain in proof order: frames to expand, and items.
function expand(p, place) {
  const frame = (proof, reversed, at = place) => ({ proof, reversed, place: at });
  switch (p.kind) {
    case "Trans":
      return [frame(p.left, false), frame(p.right, false)];
    case "Sym":
      return [frame(p.inner, true)];
    case "Congr":
      return [frame(p.base, false), frame(p.child, false, enter(place, p.base.rhs, p.index))];
    case "ContainerNormalize":
      return p.inner.rhs.key === p.rhs.key
        ? [frame(p.inner, false)]
        : [frame(p.inner, false), { item: step(p, p.inner.rhs, p.rhs, 1, place) }];
    case "Eval":
      return [];
    default: {
      if (isReflexive(p)) return [];
      // A given equality or merge has no direction.
      if (p.kind !== "Rule") return [{ item: step(p, p.lhs, p.rhs, 0, place) }];
      const shape = ruleShape(p);
      const parts = [];
      if (shape.before) parts.push({ item: nested(p, shape.before, p.lhs, shape.from, place) });
      parts.push({ item: step(p, shape.from, shape.to, shape.direction, place) });
      if (shape.after) parts.push({ item: nested(p, shape.after, shape.to, p.rhs, place) });
      return parts;
    }
  }
}

/**
 * The items of the chain proving `p`, from `p.lhs` to `p.rhs` (or back, if
 * `reversed`), generated lazily. Transitivity, symmetry, congruence, and
 * container normalization are flattened; congruence lifts steps into the
 * enclosing term, with `path` leading to the rewritten subterm. Items are
 * `step`s (`proof` rewrote `from` into `to`; `redex` and `result` are the
 * rewritten subterms) and `nested` chains (a rule's premise, proving that a
 * term in the chain equals the one the rule matched).
 */
export function* chainItems(p, reversed = false, place = TOP) {
  const stack = [{ proof: p, reversed, place }];
  while (stack.length > 0) {
    const top = stack.pop();
    if (top.item) {
      yield top.item;
      continue;
    }
    const parts = expand(top.proof, top.place);
    if (top.reversed) {
      for (const part of parts) stack.push(part.item ? { item: flipItem(part.item) } : { ...part, reversed: !part.reversed });
    } else {
      for (let i = parts.length - 1; i >= 0; i--) stack.push(parts[i]);
    }
  }
}

/**
 * Flattens the chain proving `p` with every nested chain expanded, into the
 * terms `lhs = t1 = ... = rhs`: `steps[i]` rewrites `terms[i]` into
 * `terms[i + 1]`, and `steps[i].nesting` lists the nested chains it is in.
 * Stops after `limit` steps (`truncated`). `connected` is false if the steps do
 * not line up, which means the proof is malformed.
 */
export function flatten(p, { limit = Infinity } = {}) {
  const terms = [p.lhs];
  const steps = [];
  const iterators = [chainItems(p)];
  const nesting = [];
  let connected = true;
  let truncated = false;
  while (iterators.length > 0) {
    const next = iterators[iterators.length - 1].next();
    if (next.done) {
      iterators.pop();
      nesting.pop();
      continue;
    }
    const item = next.value;
    if (item.type === "nested") {
      iterators.push(chainItems(item.proof, item.reversed, item.place));
      nesting.push(item);
      continue;
    }
    if (steps.length >= limit) {
      truncated = true;
      break;
    }
    if (item.from.key !== terms[terms.length - 1].key) connected = false;
    steps.push({ ...item, nesting: nesting.slice() });
    terms.push(item.to);
  }
  if (!truncated && terms[terms.length - 1].key !== p.rhs.key) connected = false;
  return { terms, steps, connected, truncated };
}

// For a proof of `t = t` with no steps: the rule, given fact, or merge that
// made `t` exist.
function existenceLeaf(p) {
  for (;;) {
    if (isLeaf(p)) return p;
    if (p.kind === "Sym" || p.kind === "ContainerNormalize") p = p.inner;
    else if (p.kind === "Congr") p = p.base;
    else if (p.kind === "Trans") p = p.left;
    else return null;
  }
}

// The premises a derivation shows under a rule or merge proving a fact.
function derivationPremises(p) {
  if (p.kind === "Merge") return [p.old, p.new];
  if (p.kind !== "Rule") return [];
  return p.premises.filter((q, i) => p.premises.indexOf(q) === i && !isPrimitiveFact(q));
}

// Labels the sub-proofs the view shows as units: nested chains, conditions,
// and derivation premises. Units directly in the root's view come first, in
// reading order, then units inside those, and so on. `uses` counts the places
// in the proof that refer to a unit.
function labelProofs(root) {
  let next = 1;
  // Chains hide proofs that a term exists, so only a derivation's own node
  // (`top`) shows its premises.
  const units = (p, top) => {
    if (p.kind === "Rule" && !isReflexive(p) && p.name !== QUERY_RULE) {
      const { before, conditions, after } = ruleShape(p);
      return [before?.proof, ...conditions, after?.proof].filter(Boolean);
    }
    if (top && isLeaf(p) && (isReflexive(p) || p.name === QUERY_RULE)) return derivationPremises(p);
    return [];
  };
  const walked = new Set();
  const queue = [root];
  for (let i = 0; i < queue.length; i++) {
    // Walk the chain structure of `queue[i]`, in order, stopping at units.
    const stack = [queue[i]];
    while (stack.length > 0) {
      const p = stack.pop();
      if (walked.has(p)) continue;
      walked.add(p);
      for (const unit of units(p, p === queue[i])) {
        unit.uses = (unit.uses ?? 0) + 1;
        if (unit.label === undefined && unit.kind !== "Eval") {
          unit.label = `P${next++}`;
          queue.push(unit);
        }
      }
      stack.push(...chainParts(p).inline.slice().reverse());
    }
  }
}

// ---------------------------------------------------------------------------
// Rendering

const QUERY_RULE = "@prove_exists_rule";
// Chain items rendered at a time; the rest wait behind a "more" button.
const PAGE = 100;
// Nested chains and derivations this small start expanded, while the view has
// auto-expanded fewer than `AUTO_BUDGET` steps in total.
const AUTO_NESTED = 4;
const AUTO_DERIVATION = 12;
const AUTO_BUDGET = 60;
const VARIABLE_COLORS = 6;

const STYLE = `
.epv { line-height: 1.5; }
.epv-sexp { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.92em; white-space: pre-wrap; overflow-wrap: anywhere; }
.epv-hl { background: rgba(250, 204, 21, 0.45); border-radius: 3px; }
.epv-v0 { background: rgba(59, 130, 246, 0.25); border-radius: 3px; }
.epv-v1 { background: rgba(34, 197, 94, 0.28); border-radius: 3px; }
.epv-v2 { background: rgba(236, 72, 153, 0.25); border-radius: 3px; }
.epv-v3 { background: rgba(168, 85, 247, 0.25); border-radius: 3px; }
.epv-v4 { background: rgba(249, 115, 22, 0.28); border-radius: 3px; }
.epv-v5 { background: rgba(20, 184, 166, 0.28); border-radius: 3px; }
.epv-row { display: grid; grid-template-columns: 1.5em minmax(0, 1fr) minmax(0, max-content); gap: 0.75em; align-items: baseline; padding: 1px 4px; }
.epv-step > summary, .epv-collapsed { cursor: pointer; list-style: none; }
.epv-step > summary::-webkit-details-marker { display: none; }
.epv-step > summary:hover, .epv-collapsed:hover, .epv-node > summary:hover, .epv-caption:hover { background: rgba(127, 127, 127, 0.1); }
.epv-rel { opacity: 0.6; text-align: center; }
.epv-why { opacity: 0.75; font-size: 0.85em; max-width: 45ch; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.epv-step > summary .epv-why::before, .epv-collapsed .epv-why::before { content: "\\25B8  "; }
.epv-step[open] > summary .epv-why::before { content: "\\25BE  "; }
.epv-nested { margin-left: 0.6em; border-left: 2px dashed rgba(127, 127, 127, 0.45); }
.epv-caption { cursor: pointer; opacity: 0.7; font-size: 0.85em; padding: 0 4px 0 0.6em; }
.epv-label { display: inline-block; font-size: 0.75em; padding: 0 4px; margin-right: 6px; border: 1px solid rgba(127, 127, 127, 0.5); border-radius: 3px; opacity: 0.8; }
.epv-body { margin: 2px 0 8px 2em; padding-left: 0.75em; border-left: 2px solid rgba(127, 127, 127, 0.3); }
.epv-node > summary, .epv-premise > summary { cursor: pointer; padding: 1px 4px; }
.epv-line { padding: 1px 4px; }
.epv-muted { opacity: 0.7; }
.epv-error { color: #c00; }
.epv-rule { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.9em; white-space: pre-wrap; margin: 2px 0; }
.epv-instance { margin: 2px 0; }
.epv-subst > summary { cursor: pointer; opacity: 0.7; font-size: 0.85em; }
.epv-subst td { padding: 0 0.75em 0 0; vertical-align: baseline; }
.epv-fact { margin: 0.5em 0; }
.epv-more { margin: 2px 0 2px 2.25em; font: inherit; font-size: 0.85em; cursor: pointer; }
`;

function injectStyle(doc) {
  if (doc.getElementById("egglog-proof-viewer-style")) return;
  const style = doc.createElement("style");
  style.id = "egglog-proof-viewer-style";
  style.textContent = STYLE;
  doc.head.append(style);
}

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs ?? {})) {
    if (value !== undefined && value !== null) el.setAttribute(key, value);
  }
  for (const child of children) if (child !== null && child !== undefined) el.append(child);
  return el;
}

function startsWith(path, prefix) {
  return prefix.length <= path.length && prefix.every((index, i) => path[i] === index);
}

function appendSexp(parent, term, path, highlights) {
  const here = highlights.filter((hl) => startsWith(hl.path, path));
  let target = parent;
  for (const hl of here) {
    if (hl.path.length === path.length) {
      const span = h("span", { class: hl.class });
      target.append(span);
      target = span;
    }
  }
  const deeper = here.filter((hl) => hl.path.length > path.length);
  if (deeper.length === 0 || term.kind !== "app") {
    target.append(term.key);
    return;
  }
  target.append(`(${term.op}`);
  term.args.forEach((arg, i) => {
    target.append(" ");
    appendSexp(target, arg, [...path, i], deeper);
  });
  target.append(")");
}

/** The default term renderer: an s-expression with highlighted subterms. */
export function renderTermDefault(term, { highlights = [] } = {}) {
  const span = h("span", { class: "epv-sexp" });
  appendSexp(span, term, [], highlights);
  return span;
}

function renderTerm(ctx, term, highlights = []) {
  const rendered = ctx.renderTerm(term, { highlights });
  return typeof rendered === "string" ? document.createTextNode(rendered) : rendered;
}

// The rewritten subterm of a chain row, unless the whole term was rewritten.
function rewritten(item) {
  return item.path.length > 0 ? [{ path: item.path, class: "epv-hl" }] : [];
}

function labelBadge(p) {
  if (!p.label) return null;
  const title = p.uses > 1 ? `${p.label} is used ${p.uses} times in this proof` : null;
  return h("span", { class: "epv-label", title }, p.label);
}

function oneLine(s) {
  return s.replace(/\s+/g, " ").trim();
}

/** A short description of why a step or fact holds. */
function describe(p) {
  switch (p.kind) {
    case "Rule":
      return oneLine(p.name);
    case "Fiat":
      return "given";
    case "Merge":
      return `merge function of ${p.function}`;
    case "ContainerNormalize":
      return "container normalization";
    default:
      return p.kind;
  }
}

// Rule variables shown to the reader, each with its color class.
function ruleVariables(p) {
  return p.substitution
    .filter((e) => !e.variable.startsWith("@"))
    .map((e, i) => ({ ...e, class: `epv-v${i % VARIABLE_COLORS}` }));
}

// Highlights for each variable's binding inside `term` (outermost first).
function variableHighlights(term, variables) {
  const byKey = new Map();
  for (const v of variables) if (!byKey.has(v.term.key)) byKey.set(v.term.key, v.class);
  const highlights = [];
  const stack = [{ term, path: [] }];
  while (stack.length > 0) {
    const { term, path } = stack.pop();
    const cls = byKey.get(term.key);
    if (cls) highlights.push({ path, class: cls });
    else if (term.kind === "app") term.args.forEach((arg, i) => stack.push({ term: arg, path: [...path, i] }));
  }
  return highlights;
}

// The rule's text with its variables colored, if the name is the rule itself.
function ruleText(p, variables) {
  const box = h("div", { class: "epv-rule" });
  if (!p.name.trimStart().startsWith("(")) {
    box.append(p.name);
    return box;
  }
  const classes = new Map(variables.map((v) => [v.variable, v.class]));
  for (const piece of p.name.split(/([\s()]+)/)) {
    box.append(classes.has(piece) ? h("span", { class: classes.get(piece) }, piece) : piece);
  }
  return box;
}

function substitutionTable(ctx, variables) {
  const table = h("table", {});
  for (const { variable, term, class: cls } of variables) {
    table.append(h("tr", {}, h("td", { class: "epv-sexp" }, h("span", { class: cls }, variable)), h("td", {}, "↦"), h("td", {}, renderTerm(ctx, term))));
  }
  return h("details", { class: "epv-subst" }, h("summary", {}, "substitution"), table);
}

// Builds the content of a <details> element when it is first opened.
function lazyDetails(attrs, summary, build, open = false) {
  const details = h("details", attrs, summary);
  let built = false;
  const fill = () => {
    if (details.open && !built) {
      built = true;
      details.append(build());
    }
  };
  details.addEventListener("toggle", fill);
  if (open) {
    details.open = true;
    fill();
  }
  return details;
}

// Takes `n` from the view's budget of automatically expanded steps, if it fits.
function autoExpand(ctx, n, limit) {
  if (n > BigInt(limit) || n > BigInt(ctx.budget)) return false;
  ctx.budget -= Number(n);
  return true;
}

// What a rule step expands to: the rule and the instance it rewrote, with
// matching colors for each variable, then its conditions and substitution.
function stepDetails(ctx, item) {
  const p = item.proof;
  const body = h("div", { class: "epv-body" });
  if (p.kind === "Rule") {
    const variables = ruleVariables(p);
    body.append(ruleText(p, variables));
    const [left, right] = item.direction < 0 ? [item.result, item.redex] : [item.redex, item.result];
    body.append(
      h(
        "div",
        { class: "epv-instance" },
        renderTerm(ctx, left, variableHighlights(left, variables)),
        item.direction === 0 ? " = " : " → ",
        renderTerm(ctx, right, variableHighlights(right, variables)),
      ),
    );
    const { conditions } = ruleShape(p);
    if (conditions.length > 0) {
      body.append(h("div", { class: "epv-muted" }, "if:"));
      for (const q of conditions) body.append(factView(ctx, q));
    }
    if (variables.length > 0) body.append(substitutionTable(ctx, variables));
  } else if (p.kind === "Merge") {
    body.append(h("div", { class: "epv-muted" }, "old value:"), factView(ctx, p.old));
    body.append(h("div", { class: "epv-muted" }, "new value:"), factView(ctx, p.new));
  }
  return body;
}

function stepView(ctx, item) {
  const p = item.proof;
  const title = describe(p) + (item.direction < 0 ? " (applied right to left)" : "");
  const cells = [
    h("span", { class: "epv-rel" }, "="),
    h("span", {}, renderTerm(ctx, item.to, rewritten(item))),
    h("span", { class: "epv-why", title }, item.direction < 0 ? "← " : "", describe(p)),
  ];
  if (p.kind !== "Rule" && p.kind !== "Merge") return h("div", { class: "epv-row" }, ...cells);
  return lazyDetails({ class: "epv-step" }, h("summary", { class: "epv-row" }, ...cells), () => stepDetails(ctx, item));
}

// A rule's premise, as a nested chain: one row until expanded.
function nestedView(ctx, item, open = autoExpand(ctx, stepCount(item.proof), AUTO_NESTED)) {
  const about = `premise of ${describe(item.rule)}`;
  if (!open) {
    const steps = stepCount(item.proof);
    const row = h(
      "div",
      { class: "epv-row epv-collapsed", role: "button", tabindex: "0" },
      h("span", { class: "epv-rel" }, "="),
      h("span", {}, renderTerm(ctx, item.to, rewritten(item))),
      h("span", { class: "epv-why", title: about }, labelBadge(item.proof), `${steps} step${steps === 1n ? "" : "s"} · ${about}`),
    );
    const expand = () => row.replaceWith(nestedView(ctx, item, true));
    row.addEventListener("click", expand);
    row.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        expand();
      }
    });
    return row;
  }
  const caption = h("div", { class: "epv-caption", role: "button", tabindex: "0", title: "collapse" }, "▾ ", labelBadge(item.proof), about);
  const view = h("div", { class: "epv-nested" }, caption);
  caption.addEventListener("click", () => view.replaceWith(nestedView(ctx, item, false)));
  appendItems(ctx, view, chainItems(item.proof, item.reversed, item.place), itemCount(item.proof));
  return view;
}

// Renders chain items a page at a time.
function appendItems(ctx, container, items, remaining, first = items.next()) {
  let next = first;
  for (let shown = 0; !next.done; shown++) {
    if (shown === PAGE) {
      const pending = next;
      const more = h("button", { class: "epv-more", type: "button" }, `show more (${remaining} steps left)`);
      more.addEventListener("click", () => {
        const page = document.createDocumentFragment();
        appendItems(ctx, page, items, remaining, pending);
        more.replaceWith(page);
      });
      container.append(more);
      return;
    }
    const item = next.value;
    container.append(item.type === "step" ? stepView(ctx, item) : nestedView(ctx, item));
    if (remaining > 0n) remaining--;
    next = items.next();
  }
}

// The chain of steps proving `p`, one row per term.
function chainView(ctx, p) {
  const view = h("div", { class: "epv-chain" });
  if (stepCount(p) <= 10000n && !flatten(p).connected) {
    view.append(h("div", { class: "epv-error" }, "Warning: the steps of this proof do not connect."));
  }
  view.append(h("div", { class: "epv-row" }, h("span", { class: "epv-rel" }), h("span", {}, renderTerm(ctx, p.lhs))));
  appendItems(ctx, view, chainItems(p), itemCount(p));
  return view;
}

const sizeMemo = new WeakMap();
// The number of nodes a derivation shows when fully expanded.
function derivationSize(p) {
  const deps = (p) => (isLeaf(p) && isReflexive(p) ? derivationPremises(p) : []);
  return countUp(p, sizeMemo, deps, (p) =>
    isLeaf(p) && isReflexive(p) ? deps(p).reduce((n, q) => n + sizeMemo.get(q), 1n) : isReflexive(p) ? 1n : stepCount(p) + 1n,
  );
}

// How a fact (`t = t`) holds: the rule, given fact, or merge that derived it,
// with its premises below.
function derivationView(ctx, p, open = autoExpand(ctx, derivationSize(p), AUTO_DERIVATION)) {
  const line = (tag) => h(tag, { class: tag === "div" ? "epv-line" : null }, labelBadge(p), renderTerm(ctx, p.lhs), h("span", { class: "epv-muted" }, ` — ${describe(p)}`));
  const premises = derivationPremises(p);
  if (premises.length === 0 && p.kind !== "Rule") return line("div");
  return lazyDetails(
    { class: "epv-node" },
    line("summary"),
    () => {
      const body = h("div", { class: "epv-body" });
      if (p.kind === "Merge") {
        body.append(h("div", { class: "epv-muted" }, "old value:"), factView(ctx, p.old));
        body.append(h("div", { class: "epv-muted" }, "new value:"), factView(ctx, p.new));
      } else {
        for (const q of premises) body.append(factView(ctx, q));
        const variables = ruleVariables(p);
        if (variables.length > 0) body.append(substitutionTable(ctx, variables));
      }
      return body;
    },
    open,
  );
}

// A premise or query fact: a derivation if it proves `t = t`, else a chain.
function factView(ctx, p, open) {
  if (p.kind === "Eval") return h("div", { class: "epv-muted" }, "side condition, checked by evaluation");
  if (isPrimitiveFact(p)) return h("div", { class: "epv-muted" }, renderTerm(ctx, p.lhs), " (primitive)");
  if (isReflexive(p)) {
    if (isLeaf(p)) return derivationView(ctx, p, open);
    // A chain from `t` back to `t`, e.g. through a container normalization.
    if (itemCount(p) > 0n) return h("div", { class: "epv-fact" }, chainView(ctx, p));
    const leaf = existenceLeaf(p);
    return leaf ? derivationView(ctx, leaf, open) : h("div", { class: "epv-line" }, renderTerm(ctx, p.lhs));
  }
  const summary = h("summary", {}, labelBadge(p), renderTerm(ctx, p.lhs), " = ", renderTerm(ctx, p.rhs));
  return lazyDetails({ class: "epv-premise" }, summary, () => h("div", { class: "epv-body" }, chainView(ctx, p)), open);
}

function proofView(ctx, root) {
  // `prove` wraps queries that are not a single equality in a rule whose
  // premises are the query's facts.
  if (root.kind === "Rule" && root.name === QUERY_RULE) {
    const view = h("div", {}, h("div", { class: "epv-muted" }, "The query holds:"));
    for (const fact of derivationPremises(root)) {
      if (fact.kind === "Eval") continue;
      view.append(h("div", { class: "epv-fact" }, factView(ctx, fact, true)));
    }
    return view;
  }
  return isReflexive(root) ? factView(ctx, root, true) : chainView(ctx, root);
}

/**
 * Renders the proof printed by one `prove` command into `target` (an element or
 * its id), replacing its contents. Returns the parsed proof, or null (after
 * showing the error) if the text could not be parsed.
 */
export function mount(target, proofText, { renderTerm = renderTermDefault } = {}) {
  const el = typeof target === "string" ? document.getElementById(target) : target;
  if (!el) throw new Error(`egglog proof viewer: no element ${target}`);
  injectStyle(el.ownerDocument);
  let root;
  try {
    root = parseProof(proofText);
  } catch (e) {
    el.replaceChildren(h("div", { class: "epv epv-error" }, `Could not read the proof: ${e.message}`), h("pre", {}, proofText));
    return null;
  }
  const ctx = { renderTerm, budget: AUTO_BUDGET };
  el.replaceChildren(h("div", { class: "epv" }, proofView(ctx, root)));
  return root;
}

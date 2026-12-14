// egglog proof viewer: an interactive view of a proof printed by egglog's
// `prove` command. Dependency-free ES module.
//
//   import { mount } from "./egglog-proof-viewer.mjs";
//   mount(elementOrId, proofText, { program, renderTerm });
//
// `proofText` is the output of one `prove` command, and `program` (optional)
// the egglog program that printed it: with it, rules are shown as written,
// and rows of functions as `(f inputs) -> output`. An equality is shown as a
// chain of terms, each obtained from the one before by one step (a rule, given
// fact, merge, or container normalization, shown beside it) applied to the
// highlighted subterm.
// When egglog applied a rule to a term equal to the one in the chain, the steps
// to that term come first. The chain is an outline of at most 8 rows: a row can
// stand for several steps (such as a rule application with the steps to its
// match, or a sub-proof used in several places) and opens into its own
// outline, so big proofs are explored a level at a time. A proof that a fact
// holds (or that a term exists) is shown as its derivation tree.
//
// `renderTerm(term, { highlights, width, names, functions })` is optional. It receives a
// parsed term, `{ kind: "app", op, args }` or `{ kind: "lit", type, text }`,
// and returns a DOM node or a plain-text string. `highlights` lists
// `{ path, kind, pair, class }`: `path` is the child indices of a subterm,
// `kind` is "from" for the subterm the next step rewrites or "to" for the one
// the step on this row produced, `pair` (0 or 1) matches a step's two ends, and
// `class` holds the viewer's classes for them. The default renders s-expressions laid out like egglog
// prints them, in `width` columns, showing long repeated subterms by the
// names egglog's printer gave them (`names` maps a term's `key` to its name),
// and function rows (`functions` maps a function to its number of inputs) as
// `(f inputs) -> output`.

// ---------------------------------------------------------------------------
// Parsing

function tokenize(text) {
  const tokens = [];
  const token = /\s+|;[^\n]*|"((?:[^"\\]|\\[\s\S])*)"|[()]|[^\s()";]+/y;
  while (token.lastIndex < text.length) {
    const at = token.lastIndex;
    const m = token.exec(text);
    if (!m) throw new Error("unterminated string literal");
    const t = m[0];
    const c = t[0];
    if (c === "(" || c === ")") tokens.push({ type: c });
    else if (c === '"') tokens.push({ type: "str", value: m[1].replace(/\\([\s\S])/g, "$1") });
    else if (c !== ";" && !/^\s/.test(t)) tokens.push({ type: "atom", value: t });
    if (token.lastIndex === at) throw new Error("could not read the proof text");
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
    if (memo.has(root)) return memo.get(root);
    const stack = [root];
    const visiting = new Set();
    while (stack.length > 0) {
      const s = stack[stack.length - 1];
      if (memo.has(s)) {
        stack.pop();
        continue;
      }
      const missing = [];
      for (const d of deps(s)) {
        const form = this.deref(d);
        if (!memo.has(form)) missing.push(form);
      }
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
  const builder = new ProofBuilder(env);
  const root = builder.proof(body);
  countUses(root);
  // The names egglog's printer gave repeated terms with `let`.
  root.termNames = new Map();
  for (const [name, form] of env) {
    const term = builder.termMemo.get(builder.deref(form));
    if (term && !root.termNames.has(term.key)) root.termNames.set(term.key, name);
  }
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
    matched: matchedFrom || matchedTo,
    conditions,
  };
  return p.shape;
}

// The sub-proofs whose chains make up `p`'s chain, in chain order.
function chainChildren(p) {
  switch (p.kind) {
    case "Trans":
      return [p.left, p.right];
    case "Congr":
      return [p.base, p.child];
    case "Sym":
    case "ContainerNormalize":
      return [p.inner];
    case "Rule": {
      if (isReflexive(p)) return [];
      const { before, after } = ruleShape(p);
      return [before, after].filter(Boolean).map((part) => part.proof);
    }
    default:
      return [];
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

const stepsMemo = new WeakMap();

/** The number of rewrite steps in `p`'s chain (a BigInt). */
export function stepCount(p) {
  return countUp(p, stepsMemo, chainChildren, (p) =>
    chainChildren(p).reduce((n, d) => n + stepsMemo.get(d), ownSteps(p)),
  );
}

// Counts the places in the proof that refer to each sub-proof (`uses`).
function countUses(root) {
  const seen = new Set([root]);
  const stack = [root];
  while (stack.length > 0) {
    for (const q of subproofs(stack.pop())) {
      q.uses = (q.uses ?? 0) + 1;
      if (!seen.has(q)) {
        seen.add(q);
        stack.push(q);
      }
    }
  }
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

function flipItem(item) {
  return { ...item, redex: item.result, result: item.redex, from: item.to, to: item.from, direction: -item.direction };
}

// The parts of `p`'s chain in proof order: frames (sub-proofs, with their
// direction and place in the enclosing term) and step items. A rule's step
// comes after the chain from the term in the chain to the term it matched.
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
      if (shape.before) parts.push(frame(shape.before.proof, shape.before.reversed));
      parts.push({ item: step(p, shape.from, shape.to, shape.direction, place) });
      if (shape.after) parts.push(frame(shape.after.proof, shape.after.reversed));
      return parts;
    }
  }
}

// Pushes the parts of `frame` that have steps onto `stack`, so that they pop in
// chain order.
function pushParts(stack, frame) {
  const parts = expand(frame.proof, frame.place).filter((part) => part.item || stepCount(part.proof) > 0n);
  if (frame.reversed) {
    for (const part of parts) stack.push(part.item ? { item: flipItem(part.item) } : { ...part, reversed: !part.reversed });
  } else {
    for (let i = parts.length - 1; i >= 0; i--) stack.push(parts[i]);
  }
}

/**
 * The steps of the chain proving `p`, from `p.lhs` to `p.rhs` (or back, if
 * `reversed`), generated lazily. Each step (`proof`) rewrote `from` into `to`,
 * at `path`; `redex` and `result` are the rewritten subterms. A rule's step
 * comes right after the steps proving that the term before them equals the
 * term the rule matched.
 */
export function* chainItems(p, reversed = false, place = TOP) {
  const stack = [{ proof: p, reversed, place }];
  while (stack.length > 0) {
    const top = stack.pop();
    if (top.item) yield top.item;
    else pushParts(stack, top);
  }
}

/**
 * Flattens the chain proving `p` into the terms `lhs = t1 = ... = rhs`:
 * `steps[i]` rewrites `terms[i]` into `terms[i + 1]`. Stops after `limit` steps
 * (`truncated`). `connected` is false if the steps do not line up, which means
 * the proof is malformed.
 */
export function flatten(p, { limit = Infinity } = {}) {
  const terms = [p.lhs];
  const steps = [];
  let connected = true;
  let truncated = false;
  for (const item of chainItems(p)) {
    if (steps.length >= limit) {
      truncated = true;
      break;
    }
    if (item.from.key !== terms[terms.length - 1].key) connected = false;
    steps.push(item);
    terms.push(item.to);
  }
  if (!truncated && terms[terms.length - 1].key !== p.rhs.key) connected = false;
  return { terms, steps, connected, truncated };
}

// ---------------------------------------------------------------------------
// Outlines: a chain a few rows at a time

// Rows in one level of an outline.
const ROWS = 8;
// Pieces listed when a group is opened; sub-proofs past this stay whole.
const MAX_PIECES = 4096;
// A sub-proof used in several places stays one group if it has at least this
// many steps, as egglog's printer names repeated terms with `let`.
const SHARED_STEPS = 3n;

// Whether `p` is used in several places and big enough to label.
function isShared(p) {
  return p.uses > 1 && (isReflexive(p) ? derivationSize(p) > 1n : stepCount(p) >= SHARED_STEPS);
}

// Sub-proofs an outline keeps whole until opened: rule applications that first
// rewrite to the term they matched, and shared sub-proofs.
function isUnit(p) {
  if (p.kind === "Rule" && !isReflexive(p)) {
    const { before, after } = ruleShape(p);
    if (before || after) return true;
  }
  return isShared(p);
}

function frameSegment(frame) {
  const steps = stepCount(frame.proof);
  if (steps === 1n) return chainItems(frame.proof, frame.reversed, frame.place).next().value;
  const { proof, reversed, place } = frame;
  const [from, to] = reversed ? [proof.rhs, proof.lhs] : [proof.lhs, proof.rhs];
  return { type: "group", proof, reversed, place, from: place.wrap(from), to: place.wrap(to), steps };
}

function segmentSteps(segment) {
  return segment.type === "step" ? 1n : segment.steps;
}

// The pieces of `frame`'s chain one level down: transitivity, symmetry,
// congruence, and container normalization are flattened; units stay whole. If
// `strict`, returns null when there are more than `limit` pieces; otherwise
// sub-proofs left once there are `limit` pieces stay whole.
function pieces(frame, limit, strict) {
  const out = [];
  const stack = [];
  pushParts(stack, frame);
  while (stack.length > 0) {
    // Every frame on the stack has steps, so it becomes at least one piece.
    if (strict && out.length + stack.length > limit) return null;
    const top = stack.pop();
    if (top.item) out.push(top.item);
    else if (isUnit(top.proof) || out.length >= limit) out.push(frameSegment(top));
    else pushParts(stack, top);
  }
  return out;
}

function range(parts) {
  if (parts.length === 1) return parts[0];
  const steps = parts.reduce((n, s) => n + segmentSteps(s), 0n);
  return { type: "range", parts, from: parts[0].from, to: parts[parts.length - 1].to, steps };
}

// Drops the segments between two visits to the same term, since egglog's
// chains sometimes rewrite a term and later come back to it.
function withoutLoops(segments) {
  const out = [];
  const seen = new Map();
  if (segments.length > 0) seen.set(segments[0].from.key, 0);
  for (const segment of segments) {
    const back = seen.get(segment.to.key);
    if (back !== undefined) {
      for (const dropped of out.splice(back)) seen.delete(dropped.to.key);
    } else {
      out.push(segment);
      seen.set(segment.to.key, out.length);
    }
  }
  // A chain from a term back to itself keeps its steps.
  return out.length > 0 || segments.length === 0 ? out : segments;
}

// At most `ROWS` segments covering `segments`: opens the biggest groups while
// their pieces fit, or splits a longer list into ranges.
function layout(segments) {
  segments = withoutLoops(segments);
  if (segments.length > ROWS) {
    const size = Math.ceil(segments.length / ROWS);
    const ranges = [];
    for (let i = 0; i < segments.length; i += size) ranges.push(range(segments.slice(i, i + size)));
    return ranges;
  }
  segments = segments.slice();
  for (;;) {
    // Shared sub-proofs stay whole, so that they read as one labeled unit.
    const groups = segments
      .map((s, i) => i)
      .filter((i) => segments[i].type === "group" && !isShared(segments[i].proof))
      .sort((a, b) => (segments[a].steps < segments[b].steps ? 1 : segments[a].steps > segments[b].steps ? -1 : 0));
    const i = groups.find((i) => {
      const inner = pieces(segments[i], ROWS - segments.length + 1, true);
      if (inner) {
        segments.splice(i, 1, ...inner);
        segments = withoutLoops(segments);
      }
      return inner;
    });
    if (i !== undefined) continue;
    // Fill the rows left with the biggest group's pieces, in ranges (a lone
    // shared group too, rather than a single row).
    const room = ROWS - segments.length + 1;
    const j = groups[0] ?? (segments.length === 1 && segments[0].type === "group" ? 0 : undefined);
    if (room >= 2 && j !== undefined) {
      const inner = withoutLoops(pieces(segments[j], MAX_PIECES, false));
      if (inner.length === 0) return withoutLoops(segments.filter((s, k) => k !== j));
      const size = Math.ceil(inner.length / room);
      const ranges = [];
      for (let k = 0; k < inner.length; k += size) ranges.push(range(inner.slice(k, k + size)));
      segments.splice(j, 1, ...ranges);
    }
    return withoutLoops(segments);
  }
}

/**
 * The top level of the outline of the chain proving `p`: at most 8 segments,
 * each a `step` (see `chainItems`), a `group` (a sub-proof's chain, with its
 * `proof`, `reversed`, and `place`), or a `range` of consecutive segments
 * (`parts`). Groups and ranges rewrite `from` into `to` in `steps` steps (a
 * BigInt); `openSegment` gives their own outline.
 */
export function chainOutline(p, reversed = false, place = TOP) {
  return unwrap(layout(pieces({ proof: p, reversed, place }, MAX_PIECES, false)));
}

/** The outline of a group or range from `chainOutline`, at most 8 segments. */
export function openSegment(segment) {
  return unwrap(layout(segment.type === "range" ? segment.parts : pieces(segment, MAX_PIECES, false)));
}

// An outline that is a single group or range is replaced by that one's
// outline, so opening a row never shows just one row.
function unwrap(segments) {
  for (let i = 0; i < 1000 && segments.length === 1 && segments[0].type !== "step"; i++) {
    const [only] = segments;
    segments = layout(only.type === "range" ? only.parts : pieces(only, MAX_PIECES, false));
    if (segments.length === 1 && segments[0].type === only.type && segments[0].proof === only.proof && segments[0].steps === only.steps) break;
  }
  return segments;
}

// The path to the smallest subterm containing every difference between `a` and `b`.
function changedPath(a, b) {
  const path = [];
  while (a.kind === "app" && b.kind === "app" && a.op === b.op && a.args.length === b.args.length) {
    const differing = a.args.flatMap((arg, i) => (arg.key === b.args[i].key ? [] : [i]));
    if (differing.length !== 1) break;
    path.push(differing[0]);
    a = a.args[differing[0]];
    b = b.args[differing[0]];
  }
  return path;
}

// ---------------------------------------------------------------------------
// Laying out terms

// Subterms egglog's printer named are shown by name if they are at least this
// long and the term around them does not fit on one line.
const NAME_MIN = 40;

function startsWith(path, prefix) {
  return prefix.length <= path.length && prefix.every((index, i) => path[i] === index);
}

// Lays out `term` like egglog's printer: on one line if it fits in `width`
// columns (from column `indent`), otherwise one argument per line, indented by
// two. A subterm that does not fit is shown by the name egglog's printer gave
// it, if it has one (`names` maps a term's key to its name), is long, and is
// not in `expanded` (a set of keys). A row of a function (`functions` maps a
// function to its number of inputs; its row adds the output) is shown as
// `(f inputs) -> output`. Writes to `out`: `text(s)`, `open(class)` and
// `close()` around highlighted subterms, and `name(name, subterm)` for a
// subterm shown by name.
function layoutTerm(term, { highlights = [], width = 80, names, expanded, functions } = {}, out) {
  const within = (hls, path) => hls.filter((hl) => startsWith(hl.path, path));
  // The name `t` is shown by, if any; a subterm with a highlight is shown in full.
  const named = (t, hls) => {
    const name = names?.get(t.key);
    return name && t.key.length >= NAME_MIN && hls.length === 0 && !expanded?.has(t.key) ? name : null;
  };
  // The length of `t` on one line with its long named subterms shown by name.
  const shortMemo = new Map();
  const shortLength = (t, path, hls) => {
    if (t.kind !== "app" || t.args.length === 0) return t.key.length;
    if (hls.length === 0 && shortMemo.has(t.key)) return shortMemo.get(t.key);
    let length = t.op.length + 2;
    t.args.forEach((arg, i) => {
      const at = [...path, i];
      const inside = within(hls, at);
      length += 1 + (named(arg, inside)?.length ?? shortLength(arg, at, inside));
    });
    if (hls.length === 0) shortMemo.set(t.key, length);
    return length;
  };
  const openAt = (hls, path) => {
    const here = hls.filter((hl) => hl.path.length === path.length);
    for (const hl of here) out.open(hl.class);
    return here.length;
  };
  const close = (n) => {
    for (let i = 0; i < n; i++) out.close();
  };
  // `t` on one line; with `short`, its long named subterms are shown by name.
  const inline = (t, path, hls, short) => {
    const opened = openAt(hls, path);
    const deeper = hls.filter((hl) => hl.path.length > path.length);
    if (t.kind !== "app" || (deeper.length === 0 && !(short && shortLength(t, path, []) < t.key.length))) {
      out.text(t.key);
    } else {
      out.text(`(${t.op}`);
      t.args.forEach((arg, i) => {
        const at = [...path, i];
        const inside = within(deeper, at);
        const name = short && named(arg, inside);
        out.text(" ");
        if (name) out.name(name, arg);
        else inline(arg, at, inside, short);
      });
      out.text(")");
    }
    close(opened);
  };
  const visit = (t, path, hls, indent, top) => {
    if (t.kind !== "app" || t.args.length === 0 || indent + t.key.length <= width) {
      inline(t, path, hls, false);
      return;
    }
    const name = !top && named(t, hls);
    if (name) {
      out.name(name, t);
      return;
    }
    if (indent + shortLength(t, path, hls) <= width) {
      inline(t, path, hls, true);
      return;
    }
    const opened = openAt(hls, path);
    out.text(`(${t.op}`);
    t.args.forEach((arg, i) => {
      const at = [...path, i];
      out.text("\n" + " ".repeat(indent + 2));
      visit(arg, at, within(hls, at), indent + 2, false);
    });
    out.text(")");
    close(opened);
  };
  const inputs = term.kind === "app" ? functions?.get(term.op) : undefined;
  if (inputs === undefined || term.args.length !== inputs + 1) {
    visit(term, [], highlights, 0, true);
    return;
  }
  const call = app(term.op, term.args.slice(0, inputs));
  const output = term.args[inputs];
  const opened = openAt(highlights, []);
  const deeper = highlights.filter((hl) => hl.path.length > 0);
  const toOutput = within(deeper, [inputs]);
  visit(call, [], deeper.filter((hl) => hl.path[0] < inputs), 0, true);
  const oneLine = call.key.length + 4 + output.key.length <= width;
  out.text(oneLine ? " -> " : "\n-> ");
  visit(output, [inputs], toOutput, oneLine ? call.key.length + 4 : 3, false);
  close(opened);
}

/** `term` laid out as plain text by the default renderer (see `renderTermDefault`). */
export function layoutTermText(term, options) {
  let text = "";
  layoutTerm(term, options, { text: (s) => (text += s), open() {}, close() {}, name: (name) => (text += name) });
  return text;
}

// ---------------------------------------------------------------------------
// The program

const FORM_TOKEN = /\s+|;[^\n]*|"(?:[^"\\]|\\[\s\S])*"|[()]|[^\s()";]+/y;

// The s-expressions in `text`, with their offsets: `{ list, start, end }`,
// `{ atom, start, end }`, or `{ str, start, end }`. Lenient: what does not
// parse is skipped.
function readForms(text) {
  const token = new RegExp(FORM_TOKEN.source, "y");
  const stack = [{ list: [] }];
  while (token.lastIndex < text.length) {
    const start = token.lastIndex;
    const t = token.exec(text)?.[0];
    if (t === undefined) break;
    const end = token.lastIndex;
    if (t === "(") stack.push({ list: [], start });
    else if (t === ")") {
      if (stack.length === 1) continue;
      const node = stack.pop();
      node.end = end;
      stack.at(-1).list.push(node);
    } else if (t[0] === '"') stack.at(-1).list.push({ str: t, start, end });
    else if (t[0] !== ";" && !/^\s/.test(t)) stack.at(-1).list.push({ atom: t, start, end });
  }
  return stack[0].list;
}

const RULE_COMMANDS = new Set(["rule", "rewrite", "birewrite"]);

// A rule command's tokens, with its keyword arguments in a fixed order: what
// the command and the name egglog gives a rule without `:name` (the command
// printed, `"` as `'` and each `_` as a fresh `@__` variable) have in common.
function ruleKey(form) {
  const token = (node) => (node.str ?? (/^@__\d+$/.test(node.atom) ? "_" : node.atom)).replaceAll('"', "'");
  const flat = (node) => (node.list ? `(${node.list.map(flat).join(" ")})` : token(node));
  const parts = [];
  const keywords = [];
  for (let i = 0; i < form.list.length; i++) {
    const item = form.list[i];
    const next = form.list[i + 1];
    if (!item.atom?.startsWith(":")) parts.push(flat(item));
    else if (next && !next.atom?.startsWith(":")) keywords.push(`${item.atom} ${flat(next)}`), i++;
    else keywords.push(item.atom);
  }
  return `(${[...parts, ...keywords.sort()].join(" ")})`;
}

// Where `form` sits in `text`: its text and the column it starts at.
function sourceOf(text, form) {
  return { text: text.slice(form.start, form.end), column: form.start - (text.lastIndexOf("\n", form.start - 1) + 1) };
}

/**
 * What the viewer uses from the egglog program that printed a proof: each
 * function's number of inputs (its rows show the output as a last argument),
 * and the source of each rule given a `:name`, as written.
 */
export function readProgram(program) {
  const functions = new Map();
  const rules = new Map();
  const stack = readForms(program);
  while (stack.length > 0) {
    const form = stack.pop();
    if (!form.list) continue;
    const [head, name, inputs] = form.list;
    if (head?.atom === "function" && name?.atom !== undefined && inputs?.list) functions.set(name.atom, inputs.list.length);
    if (RULE_COMMANDS.has(head?.atom)) {
      const source = sourceOf(program, form);
      const label = form.list[form.list.findIndex((x) => x.atom === ":name") + 1];
      if (label?.str && form.list.indexOf(label) > 1) rules.set(label.str.slice(1, -1).replace(/\\([\s\S])/g, "$1"), source);
      else rules.set(ruleKey(form), source);
    } else stack.push(...form.list);
  }
  return { text: program, functions, rules };
}

/** The source of the rule a proof calls `name`, as `readProgram` found it, if it did. */
export function findRule(program, name) {
  const named = program.rules.get(name);
  if (named || !name.trimStart().startsWith("(")) return named ?? null;
  const form = readForms(name)[0];
  return (form?.list && program.rules.get(ruleKey(form))) ?? null;
}

// The source of the rule `p` applied, as written in the program, or else as
// its name prints it; null for a rule given a `:name` not in the program.
function ruleSource(ctx, p) {
  if (ctx.sources.has(p.name)) return ctx.sources.get(p.name);
  let source = ctx.program ? findRule(ctx.program, p.name) : null;
  if (!source && p.name.trimStart().startsWith("(")) source = { text: p.name, column: 0 };
  if (source) source = { ...source, form: readForms(source.text)[0] ?? null };
  ctx.sources.set(p.name, source);
  return source;
}

// For a rule with several actions, of which exactly one produced `p`'s fact,
// that action's range in `source.text` and the other actions' ranges.
function actionMarks(source, p) {
  const form = source.form;
  const actions = form?.list?.[0]?.atom === "rule" ? form.list[2]?.list : null;
  if (!actions || actions.length < 2) return [];
  const bindings = ruleBindings(p);
  // An expression's term, written as a key, or null if it calls a primitive or
  // uses a name the substitution does not have.
  const term = (node) => {
    if (node.str !== undefined) return node.str;
    if (node.atom !== undefined) return bindings.get(node.atom)?.key ?? (/^-?\d|^(true|false)$/.test(node.atom) ? node.atom : null);
    const [head, ...args] = node.list;
    if (head?.atom === undefined) return null;
    const keys = args.map(term);
    return keys.includes(null) ? null : `(${[head.atom, ...keys].join(" ")})`;
  };
  const [lhs, rhs] = [p.lhs.key, p.rhs.key];
  const produces = (action) => {
    const [head, a, b] = action.list ?? [];
    if (head?.atom === "union" && a && b) {
      const [x, y] = [term(a), term(b)];
      return x !== null && ((x === lhs && y === rhs) || (x === rhs && y === lhs));
    }
    if (lhs !== rhs) return false;
    if (head?.atom === "set" && a?.list && b) {
      const [call, value] = [term(a), term(b)];
      return call !== null && value !== null && `${call.slice(0, -1)} ${value})` === lhs;
    }
    return term(action) === lhs;
  };
  const used = actions.filter(produces);
  if (used.length !== 1) return [];
  return actions.map((a) =>
    a === used[0]
      ? { start: a.start, end: a.end, class: "epv-used", title: "the action this step used" }
      : { start: a.start, end: a.end, class: "epv-unused" },
  );
}

/** The text of the action that produced `proof`'s fact, for a rule with several. */
export function usedAction(ruleText, proof) {
  const source = { text: ruleText, form: readForms(ruleText)[0] ?? null };
  const used = actionMarks(source, proof).find((m) => m.class === "epv-used");
  return used ? ruleText.slice(used.start, used.end) : null;
}

// ---------------------------------------------------------------------------
// Rendering

// The rule `prove` wraps a query in, numbered when a program proves several.
const QUERY_RULE = /^@prove_exists_rule(_\d+)?$/;
// Derivations this small start expanded, while the view has auto-expanded
// fewer than `AUTO_BUDGET` nodes in total.
const AUTO_DERIVATION = 12;
const AUTO_BUDGET = 60;

const STYLE = `
.epv { line-height: 1.5; container-type: inline-size; }
.epv [hidden] { display: none; }
.epv-sexp { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.92em; white-space: pre-wrap; overflow-wrap: anywhere; }
.epv-from, .epv-to { border-radius: 3px; }
.epv-from.epv-rw0 { background: rgba(245, 158, 11, 0.12); box-shadow: 0 0 0 1.5px rgba(217, 119, 6, 0.8); }
.epv-to.epv-rw0 { background: rgba(245, 158, 11, 0.38); }
.epv-from.epv-rw1 { background: rgba(14, 165, 233, 0.1); box-shadow: 0 0 0 1.5px rgba(2, 132, 199, 0.8); }
.epv-to.epv-rw1 { background: rgba(14, 165, 233, 0.3); }
.epv-v0 { background: rgba(236, 72, 153, 0.22); }
.epv-v1 { background: rgba(34, 197, 94, 0.25); }
.epv-v2 { background: rgba(99, 102, 241, 0.25); }
.epv-v3 { background: rgba(234, 179, 8, 0.32); }
.epv-v4 { background: rgba(20, 184, 166, 0.25); }
.epv-v5 { background: rgba(100, 116, 139, 0.28); }
.epv-binding { border-radius: 3px; padding: 0 2px; }
.epv-binding-var { font-weight: 600; }
.epv-chain { position: relative; }
.epv-arrows { position: absolute; left: 0; top: 0; overflow: visible; pointer-events: none; }
.epv-name { cursor: pointer; text-decoration: underline dotted; text-underline-offset: 3px; color: #2563eb; }
.epv-row { display: grid; grid-template-columns: 1em 1em minmax(0, 1fr) min(50cqw, var(--epv-why, 48ch)); column-gap: 0.5em; align-items: baseline; padding: 2px 4px; }
@container (max-width: 560px) {
  .epv-row { grid-template-columns: 1em 1em minmax(0, 1fr); }
  .epv-why, .epv-wide { grid-column: 3; }
}
.epv-wide { grid-column: 3 / 5; }
.epv-toggle { cursor: pointer; }
.epv-toggle:hover { background: rgba(127, 127, 127, 0.1); }
.epv-gutter { font-size: 0.85em; opacity: 0.6; text-align: center; }
.epv-toggle > .epv-gutter::before { content: "\\25B8"; }
.epv-toggle[aria-expanded="true"] > .epv-gutter::before { content: "\\25BE"; }
.epv-rel { opacity: 0.6; text-align: center; }
.epv-why { font-size: 0.85em; overflow-wrap: anywhere; }
.epv-by { opacity: 0.6; }
.epv-source { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; display: inline-block; vertical-align: top; }
.epv-just { display: inline-flex; gap: 0.35em; align-items: baseline; max-width: 100%; }
.epv-just > .epv-source { min-width: 0; }
.epv-just > .epv-by { flex: none; }
.epv-why .epv-source { font-size: 0.94em; }
.epv-source-line { display: block; white-space: pre-wrap; overflow-wrap: anywhere; padding-left: 2ch; text-indent: -2ch; }
.epv-used { outline: 1.5px solid currentColor; outline-offset: 1px; border-radius: 2px; }
.epv-unused { opacity: 0.45; }
.epv-steps { opacity: 0.75; }
.epv-matched { margin-left: 1.5em; }
.epv-group-body, .epv-body { margin: 2px 0 6px 1.5em; padding-left: 0.5em; border-left: 2px solid rgba(127, 127, 127, 0.3); }
.epv-group-body, .epv-body, .epv-matched, .epv-subst-body { container-type: inline-size; }
:is(.epv-body, .epv-group-body) :is(.epv-body, .epv-group-body) :is(.epv-body, .epv-group-body) :is(.epv-body, .epv-group-body) :is(.epv-body, .epv-group-body) :is(.epv-body, .epv-group-body) { margin-left: 0.3em; }
.epv-body > .epv-muted, .epv-subst > .epv-muted { padding: 2px 4px; }
.epv-instantiated { display: block; padding: 2px 4px; }
.epv-subst-body { margin-left: 1.5em; }
.epv-label { display: inline-block; font-size: 0.75em; padding: 0 4px; margin-right: 6px; border: 1px solid rgba(127, 127, 127, 0.5); border-radius: 3px; opacity: 0.8; }
.epv-muted { opacity: 0.7; }
.epv-error { color: #c00; }
.epv-fact { margin: 0.5em 0; }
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

// Makes `el` act like a button: `action` runs on click, Enter, or Space.
function onActivate(el, action) {
  el.addEventListener("click", (e) => {
    e.stopPropagation();
    e.preventDefault();
    action();
  });
  el.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.stopPropagation();
      e.preventDefault();
      action();
    }
  });
}

function clip(s, n = 300) {
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

// Lays out `term` into `root`. Clicking a name lays the term out again with
// that subterm shown in full.
function fillTerm(root, term, options) {
  root.replaceChildren();
  const open = [root];
  const classes = [];
  const push = (cls) => {
    const span = h("span", { class: cls });
    open.at(-1).append(span);
    open.push(span);
  };
  layoutTerm(term, options, {
    text: (s) => {
      if (!s.startsWith("\n") || open.length === 1) return open.at(-1).append(s);
      // A line break inside highlighted subterms: the highlights stop before it
      // and start again after the indentation.
      root.append(s);
      open.length = 1;
      for (const cls of classes) push(cls);
    },
    open: (cls) => {
      push(cls);
      classes.push(cls);
    },
    close: () => {
      open.pop();
      classes.pop();
    },
    name: (name, subterm) => {
      const chip = h("span", { class: "epv-name", role: "button", tabindex: "0", title: `${name} = ${clip(subterm.key)}` }, name);
      onActivate(chip, () => fillTerm(root, term, { ...options, expanded: new Set([...(options.expanded ?? []), subterm.key]) }));
      open[open.length - 1].append(chip);
    },
  });
}

/**
 * The default term renderer: an s-expression laid out like egglog prints it,
 * in `width` columns, with highlighted subterms. Long subterms named in
 * `names` are shown by name in terms that do not fit on one line; clicking a
 * name shows the subterm.
 */
export function renderTermDefault(term, options = {}) {
  const span = h("span", { class: "epv-sexp" });
  fillTerm(span, term, options);
  return span;
}

function renderTerm(ctx, term, highlights = [], width = ctx.width) {
  const rendered = ctx.renderTerm(term, { highlights, width, names: ctx.names, functions: ctx.functions });
  return typeof rendered === "string" ? document.createTextNode(rendered) : rendered;
}

// Where a segment rewrites its first term into its last: the subterm a step
// rewrote, or else the part that changed. Empty for the whole term.
function rewritePath(segment) {
  return segment.type === "step" && segment.path.length > 0 ? segment.path : changedPath(segment.from, segment.to);
}

// Content laid out to fit `el`: `draw(columns)` fills it for a box `columns`
// characters of the term font wide. Drawn at once for the context's width,
// then again by `fit` once `el` is shown, if it holds a different number.
function fitted(ctx, el, draw) {
  // With a fixed width, drawn once for it.
  if (!ctx.fixedWidth) el.classList.add("epv-fit");
  Object.assign(el, { epvDraw: draw, epvChar: ctx.char });
  el.epvColumns = ctx.width;
  draw(el.epvColumns);
  return el;
}

// Redraws the shown content in `root` whose box changed width.
function fit(root) {
  if (!root.isConnected) return;
  const els = [...root.querySelectorAll(".epv-fit")].filter((el) => el.getClientRects().length > 0);
  const widths = els.map((el) => el.getBoundingClientRect().width);
  els.forEach((el, i) => {
    if (!(el.epvChar > 0)) return;
    const columns = Math.max(16, Math.floor(widths[i] / el.epvChar) - 1);
    if (columns === el.epvColumns) return;
    el.epvColumns = columns;
    el.epvDraw(columns);
  });
}

function muted(text) {
  return h("span", { class: "epv-muted" }, text);
}

// A row: a gutter for its open/close marker, a relation, its content, and why
// it holds in a side column. Without `why`, the content takes that column too.
function row(rel, content, why, cls = "") {
  return h(
    "div",
    { class: `epv-row ${cls}`.trim() },
    h("span", { class: "epv-gutter" }),
    h("span", { class: "epv-rel" }, rel),
    h("span", { class: why ? "epv-cell" : "epv-cell epv-wide" }, ...content),
    why ? h("span", { class: "epv-why" }, ...why) : null,
  );
}

// A row showing `term`, with the subterm the step on this row produced and the
// subterm the next step rewrites marked once `markRewrites` runs.
function termRow(ctx, term, rel = "", why = null) {
  const r = row(rel, [], why, "epv-term");
  Object.assign(r, { epvCtx: ctx, epvTerm: term, epvCell: r.children[2], epvTo: null, epvFrom: null });
  fitted(ctx, r.epvCell, (columns) => r.epvCell.replaceChildren(renderTerm(ctx, term, [r.epvTo, r.epvFrom].filter(Boolean), columns)));
  return r;
}

function drawTerm(r) {
  r.epvCell.epvDraw(r.epvCell.epvColumns);
}

// Makes `head` open and close a body, built by `build` and appended to
// `container` when first opened; its gutter shows ▸ or ▾.
function toggler(head, container, build, { open = false, title, onToggle } = {}) {
  head.classList.add("epv-toggle");
  for (const [key, value] of Object.entries({ role: "button", tabindex: "0", "aria-expanded": "false" })) head.setAttribute(key, value);
  if (title) head.title = title;
  let body = null;
  const set = (value) => {
    head.setAttribute("aria-expanded", String(value));
    if (value && !body) container.append((body = build()));
    if (body) body.hidden = !value;
    onToggle?.(value);
    if (value) fit(body);
  };
  onActivate(head, () => set(head.getAttribute("aria-expanded") !== "true"));
  if (open) set(true);
}

function shownIn(el, root) {
  for (; el && el !== root; el = el.parentElement) if (el.hidden) return false;
  return true;
}

const sameHighlight = (a, b) => a?.class === b?.class && String(a?.path) === String(b?.path) && a?.path.length === b?.path.length;

// Marks each rewrite shown in `chain`: the subterm it rewrote is outlined in
// the term above it and what it became is filled in its own row, in one of two
// alternating colors, with an arrow between them. Run again when a group opens
// or closes.
function markRewrites(chain) {
  const own = (el) => el.closest(".epv-chain") === chain && shownIn(el, chain);
  const to = new Map();
  const from = new Map();
  let above = null;
  let n = 0;
  for (const el of chain.querySelectorAll(".epv-term, .epv-step, .epv-group")) {
    if (!own(el)) continue;
    if (el.classList.contains("epv-term")) {
      above = el;
      continue;
    }
    if (el.epvOpen) continue;
    el.epvFromRow = above;
    const path = rewritePath(el.epvSegment);
    if (path.length === 0 || !above) continue;
    const pair = n++ % 2;
    from.set(above, { path, class: `epv-from epv-rw${pair}`, kind: "from", pair });
    to.set(el.epvToRow, { path, class: `epv-to epv-rw${pair}`, kind: "to", pair });
  }
  for (const r of chain.querySelectorAll(".epv-term")) {
    if (r.closest(".epv-chain") !== chain) continue;
    const [t, f] = [to.get(r) ?? null, from.get(r) ?? null];
    if (!sameHighlight(t, r.epvTo) || !sameHighlight(f, r.epvFrom)) {
      Object.assign(r, { epvTo: t, epvFrom: f });
      drawTerm(r);
    }
  }
  drawArrows(chain);
}

function svg(tag, attrs) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  return el;
}

const ARROW_COLORS = { "epv-rw0": "rgba(217, 119, 6, 0.85)", "epv-rw1": "rgba(2, 132, 199, 0.85)" };

// Draws, for each step shown in `chain`, an arrow from the subterm it rewrote to
// what that became. Redrawn whenever the chain changes size.
function drawArrows(chain) {
  chain.querySelector(":scope > .epv-arrows")?.remove();
  if (!chain.isConnected) return;
  const base = chain.getBoundingClientRect();
  if (base.width === 0) return;
  const layer = svg("svg", { class: "epv-arrows", width: base.width, height: base.height });
  for (const step of chain.querySelectorAll(".epv-step")) {
    if (step.closest(".epv-chain") !== chain || !shownIn(step, chain)) continue;
    const fromRow = step.epvFromRow;
    const start = fromRow && [...fromRow.epvCell.querySelectorAll(".epv-from")].at(-1);
    const end = step.epvToRow.epvCell.querySelector(".epv-to");
    const a = start && [...start.getClientRects()].at(-1);
    const b = end && end.getClientRects()[0];
    // Only where nothing lies between the two subterms.
    if (!a || !b || b.top - a.bottom > a.height * 1.1) continue;
    const [x1, y1] = [a.left - base.left + Math.min(8, a.width / 2), a.bottom - base.top + 1];
    const [x2, y2] = [b.left - base.left + Math.min(8, b.width / 2), b.top - base.top - 1];
    const color = ARROW_COLORS[[...start.classList].find((c) => c in ARROW_COLORS)] ?? ARROW_COLORS["epv-rw0"];
    const mid = (y1 + y2) / 2;
    layer.append(
      svg("path", { d: `M${x1},${y1} C${x1},${mid} ${x2},${mid} ${x2},${y2 - 3}`, fill: "none", stroke: color, "stroke-width": 1.25 }),
      svg("path", { d: `M${x2 - 3},${y2 - 4} L${x2 + 3},${y2 - 4} L${x2},${y2} z`, fill: color }),
    );
  }
  if (layer.childElementCount > 0) chain.append(layer);
}

// A label for a shared sub-proof, the same wherever it appears.
function labelBadge(ctx, p) {
  if (!isShared(p)) return null;
  if (!ctx.labels.has(p)) ctx.labels.set(p, `P${ctx.labels.size + 1}`);
  return h("span", { class: "epv-label", title: `This sub-proof is used in ${p.uses} places` }, ctx.labels.get(p));
}

function oneLine(s) {
  return s.replace(/\s+/g, " ").trim();
}

function ruleName(p) {
  return oneLine(p.name).replace(/\(\s+/g, "(").replace(/\s+\)/g, ")");
}

/** Why a step or fact holds, in words. */
function describe(p) {
  switch (p.kind) {
    case "Rule":
      return `by ${ruleName(p)}`;
    case "Fiat":
      return "added at top level";
    case "Merge":
      return `by the merge function of ${p.function}`;
    case "ContainerNormalize":
      return "by container normalization";
    default:
      return p.kind;
  }
}

// Why a step or fact holds: `by` and the rule as written (or its name, if it
// has one), with the action it used marked; or `describe`.
function justification(ctx, p) {
  if (p.kind !== "Rule") return [describe(p)];
  const source = ruleSource(ctx, p);
  const named = !p.name.trimStart().startsWith("(");
  const rule = source && !named ? sourceView(source, { marks: actionMarks(source, p) }) : h("span", {}, ruleName(p));
  return [h("span", { class: "epv-just" }, h("span", { class: "epv-by" }, "by"), rule)];
}

// The widest line of a rule as `justification` shows it, in characters.
function ruleColumns(ctx, name) {
  const source = ruleSource(ctx, { name });
  if (!source || !name.trimStart().startsWith("(")) return name.length;
  const indent = (line) => Math.min(source.column, line.length - line.trimStart().length);
  return Math.max(...source.text.split("\n").map((line, i) => line.length - (i > 0 ? indent(line) : 0)));
}

// How many characters wide the side column must be to show every rule `root`
// uses as written (and `describe`'s texts), "by" included.
function justificationColumns(ctx, root) {
  const names = new Set();
  const seen = new Set([root]);
  const stack = [root];
  while (stack.length > 0) {
    const p = stack.pop();
    if (p.kind === "Rule" && !p.name.startsWith("@")) names.add(p.name);
    for (const q of subproofs(p)) if (!seen.has(q)) seen.add(q), stack.push(q);
  }
  return Math.max("added at top level".length, ...[...names].map((name) => ruleColumns(ctx, name))) + 4;
}

function stepsText(n) {
  return `${n} step${n === 1n ? "" : "s"}`;
}

// Highlights each occurrence in `term` of the given subterms, `{ term, ...highlight }`.
function occurrences(term, subterms) {
  const byKey = new Map();
  for (const { term: t, ...highlight } of subterms) if (!byKey.has(t.key)) byKey.set(t.key, highlight);
  const highlights = [];
  const stack = [{ term, path: [] }];
  while (stack.length > 0) {
    const { term, path } = stack.pop();
    const highlight = byKey.get(term.key);
    if (highlight) highlights.push({ path, ...highlight });
    else if (term.kind === "app") term.args.forEach((arg, i) => stack.push({ term: arg, path: [...path, i] }));
  }
  return highlights;
}

// A rule's source as written, a line per line (less the column it starts at),
// long lines wrapping with a hanging indent. `bindings` maps a variable to a
// function making the node shown for it; `marks` are ranges of the text to set
// in a class, `{ start, end, class, title }`.
function sourceView(source, { bindings, marks = [] } = {}) {
  const box = h("span", { class: "epv-source" });
  const token = new RegExp(FORM_TOKEN.source, "y");
  const text = source.text;
  let line;
  let cur;
  let mark = null;
  const newLine = () => {
    line = h("span", { class: "epv-source-line" });
    box.append(line);
    cur = line;
  };
  // Text goes in the mark only from its first non-space on each line.
  const put = (node, space) => {
    if (mark && cur === line && !space) {
      cur = h("span", { class: mark.class, title: mark.title });
      line.append(cur);
    }
    cur.append(node);
  };
  newLine();
  let afterOpen = false;
  while (token.lastIndex < text.length) {
    const start = token.lastIndex;
    const t = token.exec(text)?.[0];
    if (t === undefined) {
      put(text.slice(start), false);
      break;
    }
    mark = marks.find((m) => m.start === start) ?? mark;
    if (/^\s/.test(t)) {
      t.split("\n").forEach((part, i) => {
        if (i > 0) {
          newLine();
          part = part.slice(Math.min(source.column, part.length - part.trimStart().length));
        }
        if (part) put(part, true);
      });
    } else {
      const variable = !afterOpen && t[0] !== '"' && t[0] !== ";" && t !== "(" && t !== ")" ? bindings?.get(t) : undefined;
      put(variable ? variable() : t, false);
      afterOpen = t === "(";
    }
    if (mark && token.lastIndex === mark.end) {
      mark = null;
      cur = line;
    }
  }
  return box;
}

// The variables a rule bound, without the ones egglog introduced.
function ruleBindings(p) {
  return new Map(p.substitution.filter((e) => !e.variable.startsWith("@")).map((e) => [e.variable, e.term]));
}

// A variable's binding on one line, as `[length, node]`. A long term egglog's
// printer named is shown by its name until clicked.
function bindingTerm(ctx, term) {
  const inline = () => {
    const rendered = ctx.renderTerm(term, { highlights: [], width: Infinity, names: ctx.names });
    return typeof rendered === "string" ? document.createTextNode(rendered) : rendered;
  };
  const name = ctx.names?.get(term.key);
  if (!name || term.key.length < NAME_MIN) return [term.key.length, inline];
  return [
    name.length,
    () => {
      const chip = h("span", { class: "epv-name", role: "button", tabindex: "0", title: clip(term.key) }, name);
      onActivate(chip, () => chip.replaceWith(inline()));
      return chip;
    },
  ];
}

const VARIABLE_COLORS = 6;

// What a rule bound its variables to: its source with each variable replaced by
// `variable: term`, each variable in its own color. Without the source (a rule
// with a `:name` when the program is not given), its bindings in a list.
function substitutionView(ctx, p) {
  const bindings = ruleBindings(p);
  if (bindings.size === 0) return null;
  const terms = new Map([...bindings].map(([v, t], i) => [v, [...bindingTerm(ctx, t), `epv-v${i % VARIABLE_COLORS}`]]));
  const binding = (variable) => {
    const [, node, color] = terms.get(variable);
    return h("span", { class: `epv-binding ${color}` }, h("span", { class: "epv-binding-var" }, `${variable}:`), " ", node());
  };
  const box = h("span", { class: "epv-sexp epv-instantiated" });
  const source = ruleSource(ctx, p);
  if (!source) {
    [...bindings.keys()].forEach((v, i) => box.append(i > 0 ? "  " : "", binding(v)));
    return box;
  }
  const nodes = new Map([...bindings.keys()].map((v) => [v, () => binding(v)]));
  box.append(sourceView(source, { bindings: nodes, marks: actionMarks(source, p) }));
  return box;
}

// The substitution under a heading; behind its own toggle unless it is all
// there is to show.
function substitutionSection(ctx, p, alone) {
  const view = substitutionView(ctx, p);
  if (!view) return null;
  if (alone) return h("div", { class: "epv-subst" }, h("div", { class: "epv-muted" }, "substitution:"), view);
  const head = row("", [muted("substitution")], null);
  const section = h("div", { class: "epv-subst" }, head);
  toggler(head, section, () => h("div", { class: "epv-subst-body" }, view));
  return section;
}

// Appends a view of each of `items` to `parent`: the first ten, then a row
// that shows fifty more at a time.
function appendSome(parent, items, view, first = 10, batch = 50) {
  const show = (start, n) => {
    for (const item of items.slice(start, start + n)) parent.append(view(item));
    const rest = items.length - start - n;
    if (rest <= 0) return;
    const more = row("", [muted(`${rest} more`)], null, "epv-more");
    toggler(more, parent, () => h("div", {}), {
      title: `show ${Math.min(rest, batch)} more`,
      onToggle: () => {
        more.remove();
        show(start + n, batch);
        fit(parent);
      },
    });
    parent.append(more);
  };
  show(0, first);
}

// Takes `n` from the view's budget of automatically expanded nodes, if it fits.
function autoExpand(ctx, n, limit) {
  if (n > BigInt(limit) || n > BigInt(ctx.auto.budget)) return false;
  ctx.auto.budget -= Number(n);
  return true;
}

// The context for content indented one level.
function nested(ctx) {
  return { ...ctx, width: Math.max(20, ctx.width - ctx.indent) };
}

// What a step opens to: the other facts its rule matched and how it bound its
// variables, or a merge's old and new values.
function stepDetails(ctx, item, shownConditions) {
  ctx = nested(ctx);
  const p = item.proof;
  const body = h("div", { class: "epv-body" });
  if (p.kind === "Rule") {
    const conditions = shownConditions ? [] : ruleShape(p).conditions;
    if (conditions.length > 0) {
      body.append(h("div", { class: "epv-muted" }, "also matched:"));
      appendSome(body, conditions, (q) => factView(ctx, q));
    }
    const substitution = substitutionSection(ctx, p, conditions.length === 0);
    if (substitution) body.append(substitution);
  } else if (p.kind === "Merge") {
    body.append(h("div", { class: "epv-muted" }, "old value:"), factView(ctx, p.old));
    body.append(h("div", { class: "epv-muted" }, "new value:"), factView(ctx, p.new));
  }
  return body;
}

// One step: the term it rewrites to, and by what. A rule that matched neither
// of the step's terms (e.g. one that unions two variables of what it matched)
// shows the facts it matched below, with the step's terms marked inside them.
function stepView(ctx, item, sameRule = false) {
  const p = item.proof;
  const reversed = item.direction < 0;
  const why = sameRule ? [h("span", { class: "epv-by", title: ruleName(p) }, "by the same rule")] : justification(ctx, p);
  if (reversed) {
    // The arrow goes with "by", so the rule stays beside them.
    const by = typeof why[0] === "string" ? null : why[0].matches(".epv-by") ? why[0] : why[0].querySelector(".epv-by");
    if (by) by.prepend("← ");
    else why.unshift("← ");
  }
  const r = termRow(ctx, item.to, "=", why);
  if (reversed) r.title = "the rule was applied right to left";
  const view = h("div", { class: "epv-step" }, r);
  Object.assign(view, { epvSegment: item, epvToRow: r });
  const shape = p.kind === "Rule" ? ruleShape(p) : null;
  const matched = shape && !shape.matched ? shape.conditions : [];
  const mark = (t) =>
    occurrences(t, [
      { term: item.from, class: "epv-from epv-rw0", kind: "from", pair: 0 },
      { term: item.to, class: "epv-to epv-rw0", kind: "to", pair: 0 },
    ]);
  for (const q of matched) view.append(h("div", { class: "epv-matched" }, factView(nested(ctx), q, { mark, prefix: "matched " })));
  const details = p.kind === "Merge" || (shape && (ruleBindings(p).size > 0 || (matched.length === 0 && shape.conditions.length > 0)));
  if (details) toggler(r, view, () => stepDetails(ctx, item, matched.length > 0), { title: "show how the rule applied" });
  return view;
}

// Views of consecutive segments. A step by the same rule as the step before it
// says so instead of repeating the rule.
function segmentViews(ctx, segments) {
  return segments.map((segment, i) => {
    if (segment.type !== "step") return groupView(ctx, segment);
    const before = segments[i - 1];
    const same = before?.type === "step" && before.proof.kind === "Rule" && segment.proof.kind === "Rule" && before.proof.name === segment.proof.name;
    return stepView(ctx, segment, same);
  });
}

// Several steps, read `term1 = ⋯ = term2`: a row with their count, then the
// term they end at. Opened, the steps replace both.
function groupView(ctx, segment) {
  const badge = segment.type === "group" ? labelBadge(ctx, segment.proof) : null;
  const dots = row("=", [muted("⋯")], [badge, h("span", { class: "epv-steps" }, stepsText(segment.steps))], "epv-dots");
  const to = termRow(ctx, segment.to, "=");
  const view = h("div", { class: "epv-group" }, dots, to);
  Object.assign(view, { epvSegment: segment, epvToRow: to });
  const build = () => {
    const body = h("div", { class: "epv-group-body" });
    body.append(...segmentViews(nested(ctx), openSegment(segment)));
    return body;
  };
  toggler(dots, view, build, {
    title: "show these steps",
    onToggle: (open) => {
      dots.title = open ? "hide these steps" : "show these steps";
      dots.children[1].textContent = open ? "" : "=";
      dots.children[2].replaceChildren(...(open ? [] : [muted("⋯")]));
      to.hidden = open;
      view.epvOpen = open;
      markRewrites(view.closest(".epv-chain"));
    },
  });
  return view;
}

// The chain of steps proving `p`, as an outline.
function chainView(ctx, p) {
  const view = h("div", { class: "epv-chain" });
  if (stepCount(p) <= 10000n && !flatten(p).connected) {
    view.append(h("div", { class: "epv-error" }, "Warning: the steps of this proof do not connect."));
  }
  view.append(termRow(ctx, p.lhs));
  view.append(...segmentViews(ctx, chainOutline(p)));
  markRewrites(view);
  if (typeof ResizeObserver === "function") new ResizeObserver(() => drawArrows(view)).observe(view);
  return view;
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

const sizeMemo = new WeakMap();
// The number of nodes a derivation shows when fully expanded.
function derivationSize(p) {
  const deps = (p) => (isLeaf(p) && isReflexive(p) ? derivationPremises(p) : []);
  return countUp(p, sizeMemo, deps, (p) =>
    isLeaf(p) && isReflexive(p) ? deps(p).reduce((n, q) => n + sizeMemo.get(q), 1n) : isReflexive(p) ? 1n : stepCount(p) + 1n,
  );
}

// A row showing a term, or an equation on one line if it fits and otherwise
// with `= rhs` on the next line, after a prefix and a label.
function factRow(ctx, { prefix, badge, lhs, rhs, mark = () => [] }, why) {
  const r = row("", [], why);
  const cell = r.children[2];
  const reserve = Math.ceil((prefix?.length ?? 0) * 0.65) + (badge ? 4 : 0);
  fitted(ctx, cell, (columns) => {
    const lead = [prefix ? muted(prefix) : null, badge].filter(Boolean);
    const left = renderTerm(ctx, lhs, mark(lhs), Math.max(16, columns - reserve));
    if (!rhs) return cell.replaceChildren(...lead, left);
    const inline = reserve + lhs.key.length + 3 + rhs.key.length <= columns;
    const right = renderTerm(ctx, rhs, mark(rhs), inline ? columns : Math.max(16, columns - 2));
    cell.replaceChildren(...lead, left, ...(inline ? [" = "] : [h("br"), "= "]), right);
  });
  return r;
}

// How a fact (`t = t`) holds: the rule, given fact, or merge that derived it,
// with its premises below.
function derivationView(ctx, p, { open = autoExpand(ctx, derivationSize(p), AUTO_DERIVATION), mark = () => [], prefix } = {}) {
  const head = factRow(ctx, { prefix, badge: labelBadge(ctx, p), lhs: p.lhs, mark }, justification(ctx, p));
  const view = h("div", { class: "epv-node" }, head);
  const premises = derivationPremises(p);
  if (premises.length === 0 && p.kind !== "Merge" && !(p.kind === "Rule" && ruleBindings(p).size > 0)) return view;
  const build = () => {
    ctx = nested(ctx);
    const body = h("div", { class: "epv-body" });
    if (p.kind === "Merge") {
      body.append(h("div", { class: "epv-muted" }, "old value:"), factView(ctx, p.old));
      body.append(h("div", { class: "epv-muted" }, "new value:"), factView(ctx, p.new));
      return body;
    }
    appendSome(body, premises, (q) => factView(ctx, q));
    const substitution = substitutionSection(ctx, p, premises.length === 0);
    if (substitution) body.append(substitution);
    return body;
  };
  toggler(head, view, build, { open });
  return view;
}

// How an equality holds, in a few words: its one step, or its step count.
function equalityReason(ctx, p) {
  if (stepCount(p) === 1n) {
    const { steps } = flatten(p);
    if (steps.length === 1) return justification(ctx, steps[0].proof);
  }
  return [stepsText(stepCount(p))];
}

// A premise or query fact: a derivation if it proves `t = t`, else a chain.
// `mark` gives highlights for its terms; `prefix` is text shown before it.
function factView(ctx, p, { open, mark = () => [], prefix } = {}) {
  if (p.kind === "Eval") return row("", [muted("side condition")], ["checked by evaluation"]);
  if (isPrimitiveFact(p)) return factRow(ctx, { lhs: p.lhs }, ["primitive"]);
  if (isReflexive(p)) {
    if (isLeaf(p)) return derivationView(ctx, p, { open, mark, prefix });
    // A chain from `t` back to `t`, e.g. through a container normalization.
    if (stepCount(p) > 0n) return h("div", { class: "epv-fact" }, chainView(ctx, p));
    const leaf = existenceLeaf(p);
    return leaf ? derivationView(ctx, leaf, { open, mark, prefix }) : factRow(ctx, { prefix, lhs: p.lhs, mark }, null);
  }
  const head = factRow(ctx, { prefix, badge: labelBadge(ctx, p), lhs: p.lhs, rhs: p.rhs, mark }, equalityReason(ctx, p));
  const view = h("div", { class: "epv-premise" }, head);
  // One step with nothing more to show, such as a fact added at top level.
  const only = stepCount(p) === 1n ? flatten(p).steps[0]?.proof : null;
  if (only && only.kind !== "Rule" && only.kind !== "Merge") return view;
  toggler(head, view, () => h("div", { class: "epv-body" }, chainView(nested(ctx), p)), { open });
  return view;
}

function proofView(ctx, root) {
  // `prove` wraps queries that are not a single equality in a rule whose
  // premises are the query's facts.
  if (root.kind === "Rule" && QUERY_RULE.test(root.name)) {
    const view = h("div", {}, h("div", { class: "epv-muted" }, "The query holds:"));
    const facts = derivationPremises(root).filter((fact) => fact.kind !== "Eval");
    appendSome(view, facts, (fact) => h("div", { class: "epv-fact" }, factView(ctx, fact, { open: true })));
    return view;
  }
  return isReflexive(root) ? factView(ctx, root, { open: true }) : chainView(ctx, root);
}

// How many columns of monospace text fit in a row's term cell in `el`, how many
// one level of indentation takes, and how wide a character is, with a side
// column `whyColumns` characters of a rule wide (as `why`, a CSS length).
// Measured from a row.
function measure(el, whyColumns) {
  const probe = (cls) => h("span", { class: cls, style: "position: absolute; visibility: hidden; white-space: pre" }, "0".repeat(40));
  const [termProbe, ruleProbe] = [probe("epv-sexp"), probe("epv-source")];
  const r = row("=", [termProbe], [ruleProbe]);
  const body = h("div", { class: "epv-body" }, h("div", {}, "0"));
  const box = h("div", { class: "epv" }, r, body);
  el.append(box);
  const ruleChar = ruleProbe.getBoundingClientRect().width / 40;
  const why = ruleChar > 0 ? `${Math.ceil(whyColumns * ruleChar)}px` : undefined;
  if (why) box.style.setProperty("--epv-why", why);
  const char = termProbe.getBoundingClientRect().width / 40;
  const cell = r.children[2].getBoundingClientRect().width;
  const indent = body.firstChild.getBoundingClientRect().left - box.getBoundingClientRect().left;
  box.remove();
  if (!(char > 0)) return { width: 80, indent: 3, char: 0 };
  return { width: Math.max(16, Math.floor(cell / char) - 1), indent: Math.ceil(indent / char), char, why };
}

/**
 * Renders the proof printed by one `prove` command into `target` (an element or
 * its id), replacing its contents. Terms are laid out in `width` columns (by
 * default, what fits in `target`). `program`, the egglog program's text, lets
 * the viewer show rules given a `:name` and function rows. Returns the parsed
 * proof, or null (after showing the error) if the text could not be parsed.
 */
export function mount(target, proofText, { renderTerm = renderTermDefault, width, program } = {}) {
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
  const info = program ? readProgram(program) : null;
  const ctx = { renderTerm, auto: { budget: AUTO_BUDGET }, labels: new Map(), names: root.termNames, program: info, functions: info?.functions, sources: new Map() };
  Object.assign(ctx, measure(el, justificationColumns(ctx, root)));
  if (width !== undefined) Object.assign(ctx, { width, fixedWidth: true });
  const view = h("div", { class: "epv" }, proofView(ctx, root));
  // The side column fits the widest rule, up to half the viewer.
  if (ctx.why) view.style.setProperty("--epv-why", ctx.why);
  el.replaceChildren(view);
  fit(view);
  // Lays the proof out again when the viewer changes width.
  if (typeof ResizeObserver === "function") {
    let last = view.clientWidth;
    new ResizeObserver(() => {
      if (view.clientWidth === last) return;
      last = view.clientWidth;
      requestAnimationFrame(() => fit(view));
    }).observe(view);
  }
  return root;
}

// egglog proof viewer: an interactive view of a proof printed by egglog's
// `prove` command. Dependency-free ES module.
//
//   import { mount } from "./egglog-proof-viewer.mjs";
//   mount(elementOrId, proofText, { renderTerm });
//
// `proofText` is the output of one `prove` command. An equality is shown as a
// chain of terms, each obtained from the one before by one step (a rule, given
// fact, merge, or container normalization) applied to the highlighted subterm.
// When egglog applied a rule to a term equal to the one in the chain, the steps
// to that term come first. The chain is an outline of at most 8 rows: a row can
// stand for several steps (such as a rule application with the steps to its
// match, or a sub-proof used in several places) and opens into its own
// outline, so big proofs are explored a level at a time. A proof that a fact
// holds (or that a term exists) is shown as its derivation tree.
//
// `renderTerm(term, { highlights, width, names })` is optional. It receives a
// parsed term, `{ kind: "app", op, args }` or `{ kind: "lit", type, text }`,
// and returns a DOM node or a plain-text string. `highlights` lists
// `{ path, class }`: `path` is the child indices of a subterm, `class` is
// `epv-from` for the subterm the next step rewrites, or `epv-to` for the subterm
// the step above produced. The default renders s-expressions laid out like egglog
// prints them, in `width` columns, showing long repeated subterms by the
// names egglog's printer gave them (`names` maps a term's `key` to its name).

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
// not in `expanded` (a set of keys). Writes to `out`: `text(s)`, `open(class)`
// and `close()` around highlighted subterms, and `name(name, subterm)` for a
// subterm shown by name.
function layoutTerm(term, { highlights = [], width = 80, names, expanded } = {}, out) {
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
  visit(term, [], highlights, 0, true);
}

/** `term` laid out as plain text by the default renderer (see `renderTermDefault`). */
export function layoutTermText(term, options) {
  let text = "";
  layoutTerm(term, options, { text: (s) => (text += s), open() {}, close() {}, name: (name) => (text += name) });
  return text;
}

// ---------------------------------------------------------------------------
// Rendering

const QUERY_RULE = "@prove_exists_rule";
// Derivations this small start expanded, while the view has auto-expanded
// fewer than `AUTO_BUDGET` nodes in total.
const AUTO_DERIVATION = 12;
const AUTO_BUDGET = 60;

const STYLE = `
.epv { line-height: 1.5; }
.epv [hidden] { display: none; }
.epv-sexp { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.92em; white-space: pre-wrap; overflow-wrap: anywhere; }
.epv-from { background: rgba(239, 68, 68, 0.1); box-shadow: 0 0 0 1px rgba(220, 38, 38, 0.55); border-radius: 3px; box-decoration-break: clone; -webkit-box-decoration-break: clone; }
.epv-to { background: rgba(34, 197, 94, 0.28); border-radius: 3px; }
.epv-chain { position: relative; }
.epv-arrow { position: absolute; left: 0; top: 0; overflow: visible; pointer-events: none; }
.epv-name { cursor: pointer; text-decoration: underline dotted; text-underline-offset: 3px; color: #2563eb; }
.epv-row { display: grid; grid-template-columns: 1.5em minmax(0, 1fr); gap: 0.75em; align-items: baseline; padding: 1px 4px; }
.epv-hint[aria-expanded] { cursor: pointer; }
.epv-hint[aria-expanded]:hover, .epv-node > summary:hover, .epv-premise > summary:hover { background: rgba(127, 127, 127, 0.1); }
.epv-rel { opacity: 0.6; text-align: center; }
.epv-why { font-size: 0.85em; overflow-wrap: anywhere; }
.epv-why::before { content: ""; display: inline-block; width: 1.4em; opacity: 0.75; }
.epv-hint[aria-expanded="false"] .epv-why::before { content: "\\25B8"; }
.epv-hint[aria-expanded="true"] .epv-why::before { content: "\\25BE"; }
.epv-rule-text { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.epv-binding-var { font-weight: 600; color: #7c3aed; }
.epv-instantiated { display: block; margin: 2px 0; }
.epv-steps { opacity: 0.75; }
.epv-matched { padding-left: 2.25em; }
.epv-group-body { margin-left: 0.75em; padding-left: 0.5em; border-left: 2px solid rgba(127, 127, 127, 0.3); }
.epv-label { display: inline-block; font-size: 0.75em; padding: 0 4px; margin-right: 6px; border: 1px solid rgba(127, 127, 127, 0.5); border-radius: 3px; opacity: 0.8; }
.epv-body { margin: 2px 0 8px 2em; padding-left: 0.75em; border-left: 2px solid rgba(127, 127, 127, 0.3); }
.epv-node > summary, .epv-premise > summary { cursor: pointer; padding: 1px 4px; }
:is(.epv-node, .epv-premise, .epv-subst) > summary { list-style: none; }
:is(.epv-node, .epv-premise, .epv-subst) > summary::-webkit-details-marker { display: none; }
:is(.epv-node, .epv-premise, .epv-subst) > summary::before, .epv-line::before { content: ""; display: inline-block; width: 1.4em; font-size: 0.85em; opacity: 0.75; }
:is(.epv-node, .epv-premise, .epv-subst) > summary::before { content: "\\25B8"; }
:is(.epv-node, .epv-premise, .epv-subst)[open] > summary::before { content: "\\25BE"; }
.epv-line { padding: 1px 4px; }
.epv-muted { opacity: 0.7; }
.epv-error { color: #c00; }
.epv-subst > summary { cursor: pointer; opacity: 0.7; font-size: 0.85em; }
.epv-subst td { padding: 0 0.75em 0 0; vertical-align: baseline; }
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
  layoutTerm(term, options, {
    text: (s) => open[open.length - 1].append(s),
    open: (cls) => {
      const span = h("span", { class: cls });
      open[open.length - 1].append(span);
      open.push(span);
    },
    close: () => open.pop(),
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

function renderTerm(ctx, term, highlights = []) {
  const rendered = ctx.renderTerm(term, { highlights, width: ctx.width, names: ctx.names });
  return typeof rendered === "string" ? document.createTextNode(rendered) : rendered;
}

// Where a segment rewrites its first term into its last: the subterm a step
// rewrote, or else the part that changed. Empty for the whole term.
function rewritePath(segment) {
  return segment.type === "step" && segment.path.length > 0 ? segment.path : changedPath(segment.from, segment.to);
}

// A row showing `term`, marking the subterm the step above produced (`to`) and,
// once `markRewrites` runs, the subterm the step below rewrites.
function termRow(ctx, term, to = []) {
  const row = h("div", { class: "epv-row epv-term" }, h("span", { class: "epv-rel" }), h("span", {}));
  Object.assign(row, { epvCtx: ctx, epvTerm: term, epvTo: to, epvFrom: [] });
  drawTerm(row);
  return row;
}

function drawTerm(row) {
  const highlights = [];
  if (row.epvTo.length > 0) highlights.push({ path: row.epvTo, class: "epv-to" });
  if (row.epvFrom.length > 0) highlights.push({ path: row.epvFrom, class: "epv-from" });
  row.lastChild.replaceChildren(renderTerm(row.epvCtx, row.epvTerm, highlights));
}

function shownIn(el, root) {
  for (; el && el !== root; el = el.parentElement) if (el.hidden) return false;
  return true;
}

// Marks, in each term shown in `chain`, the subterm that the step below it
// rewrites. Run again when a group opens or closes.
function markRewrites(chain) {
  const own = (el) => el.closest(".epv-chain") === chain && shownIn(el, chain);
  const from = new Map();
  let row = null;
  for (const el of chain.querySelectorAll(".epv-term, .epv-step, .epv-group")) {
    if (!own(el)) continue;
    if (el.classList.contains("epv-term")) row = el;
    else if (row && !el.epvOpen) {
      from.set(row, rewritePath(el.epvSegment));
      el.epvFromRow = row;
    }
  }
  for (const r of chain.querySelectorAll(".epv-term")) {
    if (r.closest(".epv-chain") !== chain) continue;
    const path = from.get(r) ?? [];
    if (path.join() !== r.epvFrom.join() || path.length !== r.epvFrom.length) {
      r.epvFrom = path;
      drawTerm(r);
    }
  }
}

function svg(tag, attrs) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  return el;
}

// While `hint` is pointed at or focused and its step is closed, an arrow from
// the subterm the step rewrote (`segmentEl`'s term above) to what that became
// (in `toRow`). Opening or closing the step redraws it.
function arrowOnHover(hint, segmentEl, toRow) {
  const hide = () => hint.closest(".epv-chain")?.querySelector(":scope > .epv-arrow")?.remove();
  const show = () => {
    hide();
    const chain = hint.closest(".epv-chain");
    if (hint.getAttribute("aria-expanded") === "true") return;
    const a = segmentEl.epvFromRow?.querySelector(".epv-from");
    const b = toRow.hidden ? null : toRow.querySelector(".epv-to");
    if (!chain || !a || !b) return;
    const base = chain.getBoundingClientRect();
    const [ra, rb] = [a.getBoundingClientRect(), b.getBoundingClientRect()];
    const [x1, y1] = [ra.left + ra.width / 2 - base.left, ra.bottom - base.top];
    const [x2, y2] = [rb.left + rb.width / 2 - base.left, rb.top - base.top - 2];
    const mid = (y1 + y2) / 2;
    const arrow = svg("svg", { class: "epv-arrow", width: base.width, height: base.height });
    const head = svg("marker", { id: "epv-head", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" });
    head.append(svg("path", { d: "M0,0 L10,5 L0,10 z", fill: "rgba(220, 38, 38, 0.8)" }));
    const defs = svg("defs", {});
    defs.append(head);
    arrow.append(defs, svg("path", { d: `M${x1},${y1} C${x1},${mid} ${x2},${mid} ${x2},${y2}`, fill: "none", stroke: "rgba(220, 38, 38, 0.8)", "stroke-width": 1.5, "marker-end": "url(#epv-head)" }));
    chain.append(arrow);
  };
  for (const [event, action] of [["pointerenter", show], ["pointerleave", hide], ["focus", show], ["blur", hide]]) hint.addEventListener(event, action);
  const redraw = () => (hint.matches(":hover, :focus") ? show() : hide());
  hint.addEventListener("click", redraw);
  hint.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && redraw());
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

/** A short description of why a step or fact holds. */
function describe(p) {
  switch (p.kind) {
    case "Rule":
      return ruleName(p);
    case "Fiat":
      return "added at top level";
    case "Merge":
      return `merge function of ${p.function}`;
    case "ContainerNormalize":
      return "container normalization";
    default:
      return p.kind;
  }
}

function stepsText(n) {
  return `${n} step${n === 1n ? "" : "s"}`;
}

// Highlights each occurrence in `term` of the given subterms, `{ term, class }`.
function occurrences(term, subterms) {
  const byKey = new Map();
  for (const v of subterms) if (!byKey.has(v.term.key)) byKey.set(v.term.key, v.class);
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

// A rule's text on one line. Rules named with `:name` show their name.
function ruleText(p) {
  const name = ruleName(p);
  return h("span", { class: name.startsWith("(") ? "epv-rule-text" : null }, name);
}

// The variables a rule bound, without the ones egglog introduced.
function ruleBindings(p) {
  return new Map(p.substitution.filter((e) => !e.variable.startsWith("@")).map((e) => [e.variable, e.term]));
}

// The rule's text parsed as an s-expression (an atom is a string, a list an
// array), or null if its name is not its text.
function ruleSexp(p) {
  if (p.sexp !== undefined) return p.sexp;
  p.sexp = null;
  if (!p.name.trimStart().startsWith("(")) return null;
  const stack = [[]];
  const token = /\s+|;[^\n]*|"(?:[^"\\]|\\.)*"|[()]|[^\s()";]+/y;
  while (token.lastIndex < p.name.length) {
    const t = token.exec(p.name)?.[0];
    if (t === undefined) return null;
    if (t === "(") stack.push([]);
    else if (t === ")") {
      if (stack.length < 2) return null;
      const list = stack.pop();
      stack.at(-1).push(list);
    } else if (!/^\s|^;/.test(t)) stack.at(-1).push(t);
  }
  if (stack.length === 1 && stack[0].length === 1) p.sexp = stack[0][0];
  return p.sexp;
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

// What a rule bound its variables to: its text with each variable replaced by
// `variable: term`, laid out like egglog prints s-expressions, or else a table.
function substitutionView(ctx, p) {
  const bindings = ruleBindings(p);
  if (bindings.size === 0) return null;
  const sexp = ruleSexp(p);
  if (!sexp) {
    const table = h("table", {});
    for (const [variable, term] of bindings) {
      table.append(h("tr", {}, h("td", { class: "epv-sexp epv-binding-var" }, variable), h("td", {}, "↦"), h("td", {}, renderTerm(ctx, term))));
    }
    return table;
  }
  const terms = new Map([...bindings].map(([v, t]) => [v, bindingTerm(ctx, t)]));
  const sizes = new Map();
  const size = (node) => {
    if (typeof node === "string") return terms.has(node) ? node.length + 2 + terms.get(node)[0] : node.length;
    if (!sizes.has(node)) sizes.set(node, node.reduce((n, child) => n + size(child) + 1, 1));
    return sizes.get(node);
  };
  const box = h("span", { class: "epv-sexp epv-instantiated" });
  const emit = (node, indent) => {
    if (typeof node === "string") {
      const term = terms.get(node);
      box.append(term ? h("span", { class: "epv-binding" }, h("span", { class: "epv-binding-var" }, `${node}:`), " ", term[1]()) : node);
      return;
    }
    box.append("(");
    const inline = indent + size(node) <= ctx.width;
    const inner = indent + (typeof node[0] === "string" ? 2 : 1);
    node.forEach((child, i) => {
      if (i > 0) box.append(inline ? " " : "\n" + " ".repeat(inner));
      emit(child, inline ? indent : i === 0 ? indent + 1 : inner);
    });
    box.append(")");
  };
  emit(sexp, 0);
  return box;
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

// Takes `n` from the view's budget of automatically expanded nodes, if it fits.
function autoExpand(ctx, n, limit) {
  if (n > BigInt(limit) || n > BigInt(ctx.budget)) return false;
  ctx.budget -= Number(n);
  return true;
}

function substitutionDropdown(substitution) {
  return h("details", { class: "epv-subst" }, h("summary", {}, "substitution"), substitution);
}

// What a step expands to: a rule's conditions and how it bound its variables,
// or a merge's old and new values.
function stepDetails(ctx, item, shownConditions) {
  const p = item.proof;
  const body = h("div", { class: "epv-body" });
  if (p.kind === "Rule") {
    const conditions = shownConditions ? [] : ruleShape(p).conditions;
    if (conditions.length > 0) {
      body.append(h("div", { class: "epv-muted" }, "also matched:"));
      for (const q of conditions) body.append(factView(ctx, q));
    }
    const substitution = substitutionView(ctx, p);
    // Shown at once if it is all there is to show.
    if (substitution && conditions.length === 0) body.append(h("div", { class: "epv-muted" }, "substitution:"), substitution);
    else if (substitution) body.append(substitutionDropdown(substitution));
  } else if (p.kind === "Merge") {
    body.append(h("div", { class: "epv-muted" }, "old value:"), factView(ctx, p.old));
    body.append(h("div", { class: "epv-muted" }, "new value:"), factView(ctx, p.new));
  }
  return body;
}

// The line between two terms saying why they are equal, like a hint in a
// calculational proof. If `toggle` is given, the line opens and closes it.
function hintRow(content, title, toggle) {
  const row = h("div", { class: "epv-row epv-hint", title }, h("span", { class: "epv-rel" }, "="), h("span", { class: "epv-why" }, ...content));
  if (toggle) {
    row.setAttribute("role", "button");
    row.setAttribute("tabindex", "0");
    row.setAttribute("aria-expanded", "false");
    onActivate(row, toggle);
  }
  return row;
}

// One step: why it holds, then the term it rewrites to. Opening a rule or
// merge step shows its details between the two.
function stepView(ctx, item) {
  const p = item.proof;
  const reversed = item.direction < 0;
  const why = p.kind === "Rule" ? ruleText(p) : describe(p);
  const title = reversed ? "applied right to left" : undefined;
  const view = h("div", { class: "epv-step" });
  // A rule that matched neither of the step's terms (e.g. one that unions two
  // variables of what it matched) shows what it matched, with the two terms
  // marked inside it.
  const matched = p.kind === "Rule" && !ruleShape(p).matched ? ruleShape(p).conditions : [];
  const mark = (t) => occurrences(t, [{ term: item.from, class: "epv-from" }, { term: item.to, class: "epv-to" }]);
  const matchedRows = matched.map((q) => h("div", { class: "epv-matched" }, factView(ctx, q, { mark, prefix: "matched " })));
  let body = null;
  const details =
    p.kind === "Merge" || (p.kind === "Rule" && (ruleBindings(p).size > 0 || (matched.length === 0 && ruleShape(p).conditions.length > 0)));
  const toggle = details
    ? () => {
          const open = hint.getAttribute("aria-expanded") !== "true";
          hint.setAttribute("aria-expanded", String(open));
          if (!body) {
            body = stepDetails(ctx, item, matched.length > 0);
            (matchedRows.at(-1) ?? hint).after(body);
          }
          body.hidden = !open;
        }
    : undefined;
  const hint = hintRow([reversed ? "← " : "", why], title, toggle);
  const to = termRow(ctx, item.to, rewritePath(item));
  view.epvSegment = item;
  view.append(hint, ...matchedRows, to);
  arrowOnHover(hint, view, to);
  return view;
}

function segmentView(ctx, segment) {
  return segment.type === "step" ? stepView(ctx, segment) : groupView(ctx, segment);
}

// Several steps: one line with their count, then the term they end at. Opened,
// the steps replace the term.
function groupView(ctx, segment) {
  const badge = segment.type === "group" ? labelBadge(ctx, segment.proof) : null;
  const view = h("div", { class: "epv-group" });
  const to = termRow(ctx, segment.to, rewritePath(segment));
  to.firstChild.textContent = "=";
  let body = null;
  const dots = h("span", {}, "⋯ ");
  const hint = hintRow([dots, badge, h("span", { class: "epv-steps" }, stepsText(segment.steps))], "show these steps", () => {
    const open = hint.getAttribute("aria-expanded") !== "true";
    hint.setAttribute("aria-expanded", String(open));
    hint.title = open ? "hide these steps" : "show these steps";
    hint.firstChild.textContent = open ? "" : "=";
    dots.hidden = open;
    if (!body) {
      body = h("div", { class: "epv-group-body" });
      for (const s of openSegment(segment)) body.append(segmentView(ctx, s));
      view.append(body);
    }
    body.hidden = !open;
    to.hidden = open;
    view.epvOpen = open;
    markRewrites(view.closest(".epv-chain"));
  });
  view.epvSegment = segment;
  view.append(hint, to);
  arrowOnHover(hint, view, to);
  return view;
}

// The chain of steps proving `p`, as an outline.
function chainView(ctx, p) {
  const view = h("div", { class: "epv-chain" });
  if (stepCount(p) <= 10000n && !flatten(p).connected) {
    view.append(h("div", { class: "epv-error" }, "Warning: the steps of this proof do not connect."));
  }
  view.append(termRow(ctx, p.lhs));
  for (const segment of chainOutline(p)) view.append(segmentView(ctx, segment));
  markRewrites(view);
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

// How a fact (`t = t`) holds: the rule, given fact, or merge that derived it,
// with its premises below.
function derivationView(ctx, p, { open = autoExpand(ctx, derivationSize(p), AUTO_DERIVATION), mark = () => [], prefix } = {}) {
  const line = (tag) =>
    h(
      tag,
      { class: tag === "div" ? "epv-line" : null },
      prefix && h("span", { class: "epv-muted" }, prefix),
      labelBadge(ctx, p),
      renderTerm(ctx, p.lhs, mark(p.lhs)),
      h("span", { class: "epv-muted" }, ` — ${describe(p)}`),
    );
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
        const substitution = substitutionView(ctx, p);
        if (substitution) body.append(substitutionDropdown(substitution));
      }
      return body;
    },
    open,
  );
}

// How an equality holds, in a few words: its one step, or its step count.
function equalityReason(p) {
  if (stepCount(p) !== 1n) return stepsText(stepCount(p));
  const { steps } = flatten(p);
  return steps.length === 1 ? describe(steps[0].proof) : stepsText(1n);
}

// A premise or query fact: a derivation if it proves `t = t`, else a chain.
// `mark` gives highlights for its terms; `prefix` is text shown before it.
function factView(ctx, p, { open, mark = () => [], prefix } = {}) {
  if (p.kind === "Eval") return h("div", { class: "epv-muted" }, "side condition, checked by evaluation");
  if (isPrimitiveFact(p)) return h("div", { class: "epv-muted" }, renderTerm(ctx, p.lhs), " (primitive)");
  if (isReflexive(p)) {
    if (isLeaf(p)) return derivationView(ctx, p, { open, mark, prefix });
    // A chain from `t` back to `t`, e.g. through a container normalization.
    if (stepCount(p) > 0n) return h("div", { class: "epv-fact" }, chainView(ctx, p));
    const leaf = existenceLeaf(p);
    return leaf ? derivationView(ctx, leaf, { open, mark, prefix }) : h("div", { class: "epv-line" }, prefix, renderTerm(ctx, p.lhs, mark(p.lhs)));
  }
  const content = [
    prefix && h("span", { class: "epv-muted" }, prefix),
    labelBadge(ctx, p),
    renderTerm(ctx, p.lhs, mark(p.lhs)),
    " = ",
    renderTerm(ctx, p.rhs, mark(p.rhs)),
    h("span", { class: "epv-muted" }, ` — ${equalityReason(p)}`),
  ];
  // One step with nothing more to show, such as a fact added at top level.
  const only = stepCount(p) === 1n ? flatten(p).steps[0]?.proof : null;
  if (only && only.kind !== "Rule" && only.kind !== "Merge") return h("div", { class: "epv-line" }, ...content);
  const summary = h("summary", {}, ...content);
  return lazyDetails({ class: "epv-premise" }, summary, () => h("div", { class: "epv-body" }, chainView(ctx, p)), open);
}

function proofView(ctx, root) {
  // `prove` wraps queries that are not a single equality in a rule whose
  // premises are the query's facts.
  if (root.kind === "Rule" && root.name === QUERY_RULE) {
    const view = h("div", {}, h("div", { class: "epv-muted" }, "The query holds:"));
    for (const fact of derivationPremises(root)) {
      if (fact.kind === "Eval") continue;
      view.append(h("div", { class: "epv-fact" }, factView(ctx, fact, { open: true })));
    }
    return view;
  }
  return isReflexive(root) ? factView(ctx, root, { open: true }) : chainView(ctx, root);
}

// Columns available for terms in `el`'s rows, from its width.
function measureWidth(el) {
  const probe = h("span", { class: "epv-sexp", style: "position: absolute; visibility: hidden; white-space: pre" }, "0".repeat(40));
  el.append(probe);
  const column = probe.getBoundingClientRect().width / 40;
  probe.remove();
  const columns = column > 0 ? Math.floor(el.clientWidth / column) : 0;
  // Leave room for the "=" column.
  return columns > 0 ? Math.max(30, Math.min(100, columns - 6)) : 80;
}

/**
 * Renders the proof printed by one `prove` command into `target` (an element or
 * its id), replacing its contents. Terms are laid out in `width` columns (by
 * default, what fits in `target`). Returns the parsed proof, or null (after
 * showing the error) if the text could not be parsed.
 */
export function mount(target, proofText, { renderTerm = renderTermDefault, width } = {}) {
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
  const ctx = { renderTerm, budget: AUTO_BUDGET, labels: new Map(), width: width ?? measureWidth(el), names: root.termNames };
  el.replaceChildren(h("div", { class: "epv" }, proofView(ctx, root)));
  return root;
}

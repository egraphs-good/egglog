// egglog proof viewer: an interactive view of a proof printed by egglog's
// `prove` command. Dependency-free ES module.
//
//   import { mount } from "./egglog-proof-viewer.mjs";
//   mount(elementOrId, proofText, { renderTerm });
//
// `proofText` is the output of one `prove` command. The view shows the chain of
// rewrites from the left-hand side to the right-hand side; clicking a step
// expands its justification, one level of sub-proofs at a time.
//
// `renderTerm(term, { highlight })` is optional. It receives a parsed term,
// `{ kind: "app", op, args }` or `{ kind: "lit", type, text }`, and returns a
// DOM node or a plain-text string. `highlight` is the path of child indices to
// the subterm a step rewrote, or null. The default renders s-expressions.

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

class ProofBuilder {
  constructor(env) {
    this.env = env;
    this.termMemo = new Map();
    this.proofMemo = new Map();
    this.proofsBySig = new Map();
  }

  // Follows let-bound names; generated names never clash with literals.
  deref(s) {
    while (s && s.atom !== undefined && this.env.has(s.atom)) s = this.env.get(s.atom);
    return s;
  }

  expectList(s, head, what) {
    s = this.deref(s);
    if (!Array.isArray(s) || (head !== undefined && (s.length === 0 || s[0].atom !== head))) {
      throw new Error(`expected ${what ?? `(${head} ...)`}`);
    }
    return s;
  }

  term(s) {
    s = this.deref(s);
    const memo = this.termMemo.get(s);
    if (memo) return memo;
    let term;
    if (Array.isArray(s)) {
      if (s.length === 0) {
        term = lit("unit", "()");
      } else {
        if (s[0].atom === undefined) throw new Error("expected a constructor name");
        term = app(
          s[0].atom,
          s.slice(1).map((child) => this.term(child)),
        );
      }
    } else if (s.str !== undefined) {
      term = { ...lit("string", quote(s.str)), value: s.str };
    } else {
      term = atomLiteral(s.atom);
    }
    this.termMemo.set(s, term);
    return term;
  }

  prop(s) {
    const list = this.expectList(s, "=", "an equality (= lhs rhs)");
    if (list.length !== 3) throw new Error("expected an equality (= lhs rhs)");
    return { lhs: this.term(list[1]), rhs: this.term(list[2]) };
  }

  proof(s) {
    s = this.deref(s);
    const memo = this.proofMemo.get(s);
    if (memo) return memo;
    const list = this.expectList(s, undefined, "a proof");
    const kind = list[0]?.atom;
    const child = (i) => this.proof(list[i]);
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
          premises: this.expectList(list[3], "premises").slice(1).map((p) => this.proof(p)),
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
    proof = this.proofsBySig.get(sig) ?? proof;
    this.proofsBySig.set(sig, proof);
    this.proofMemo.set(s, proof);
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

// Labels every proof the view can show as its own unit (rule, given, and merge
// steps, and premises), breadth-first so labels are stable and siblings get
// consecutive numbers. `uses` counts how many times the proof is referenced.
function labelProofs(root) {
  let next = 1;
  const unit = (p) => p.kind === "Rule" || p.kind === "Fiat" || p.kind === "Merge";
  const reference = (p, isPremise) => {
    p.uses = (p.uses ?? 0) + 1;
    if ((isPremise || unit(p)) && p.kind !== "Eval" && p.label === undefined) p.label = `P${next++}`;
  };
  reference(root, false);
  const queue = [root];
  const seen = new Set(queue);
  for (let i = 0; i < queue.length; i++) {
    const p = queue[i];
    const premises = p.kind === "Rule" || p.kind === "Merge";
    for (const sub of subproofs(p)) {
      reference(sub, premises);
      if (!seen.has(sub)) {
        seen.add(sub);
        queue.push(sub);
      }
    }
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
// Flattening proofs into chains of rewrites

function replaceChild(term, index, child) {
  if (term.kind !== "app" || index >= term.args.length) {
    throw new Error(`congruence at child ${index} of ${term.key}`);
  }
  return app(
    term.op,
    term.args.map((arg, i) => (i === index ? child : arg)),
  );
}

function flip(event) {
  if (event.type !== "step") return event;
  return { ...event, from: event.to, to: event.from, backwards: !event.backwards };
}

const eventsMemo = new WeakMap();

// A proof as a sequence of events: `step`s rewriting the whole term (with the
// path to the rewritten subterm) and `exists` notes for proofs that a term
// exists (`t = t`), which egglog needs because it does not assume reflexivity.
function events(p) {
  const memo = eventsMemo.get(p);
  if (memo) return memo;
  let result;
  switch (p.kind) {
    case "Trans":
      result = events(p.left).concat(events(p.right));
      break;
    case "Sym":
      result = events(p.inner).slice().reverse().map(flip);
      break;
    case "Congr": {
      const context = p.base.rhs;
      const lifted = events(p.child).map((e) =>
        e.type === "step"
          ? {
              ...e,
              from: replaceChild(context, p.index, e.from),
              to: replaceChild(context, p.index, e.to),
              path: [p.index, ...e.path],
            }
          : e,
      );
      result = events(p.base).concat(lifted);
      break;
    }
    case "ContainerNormalize":
      result = events(p.inner);
      if (p.inner.rhs.key !== p.rhs.key) {
        result = result.concat([{ type: "step", from: p.inner.rhs, to: p.rhs, path: [], proof: p, backwards: false }]);
      }
      break;
    case "Eval":
      result = [];
      break;
    default:
      result =
        p.lhs.key === p.rhs.key
          ? [{ type: "exists", proof: p }]
          : [{ type: "step", from: p.lhs, to: p.rhs, path: [], proof: p, backwards: false }];
  }
  eventsMemo.set(p, result);
  return result;
}

/**
 * Flattens a proof of `lhs = rhs` into the terms `lhs = t1 = ... = rhs`.
 * `steps[i]` rewrites `terms[i]` into `terms[i + 1]`; `notes[i]` lists proofs
 * that (sub)terms of `terms[i]` exist. `connected` is false if the steps do not
 * line up, which means the proof is malformed.
 */
export function flatten(p) {
  const terms = [p.lhs];
  const steps = [];
  const notes = [[]];
  let connected = true;
  for (const event of events(p)) {
    if (event.type === "exists") {
      const here = notes[notes.length - 1];
      if (!here.includes(event.proof)) here.push(event.proof);
    } else {
      if (event.from.key !== terms[terms.length - 1].key) connected = false;
      steps.push(event);
      terms.push(event.to);
      notes.push([]);
    }
  }
  if (terms[terms.length - 1].key !== p.rhs.key) connected = false;
  return { terms, steps, notes, connected };
}

// ---------------------------------------------------------------------------
// Rendering

const QUERY_RULE = "@prove_exists_rule";

const STYLE = `
.epv { line-height: 1.5; }
.epv-sexp { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.92em; white-space: pre-wrap; overflow-wrap: anywhere; }
.epv-hl { background: rgba(250, 204, 21, 0.45); border-radius: 3px; }
.epv-row { display: grid; grid-template-columns: 1.5em minmax(0, 1fr) minmax(0, max-content); gap: 0.75em; align-items: baseline; padding: 1px 4px; }
.epv-step > summary { cursor: pointer; list-style: none; }
.epv-step > summary::-webkit-details-marker { display: none; }
.epv-step > summary:hover, .epv-premise > summary:hover { background: rgba(127, 127, 127, 0.1); }
.epv-rel { opacity: 0.6; text-align: center; }
.epv-why { opacity: 0.75; font-size: 0.85em; max-width: 45ch; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.epv-step > summary .epv-why::before { content: "\\25B8  "; }
.epv-step[open] > summary .epv-why::before { content: "\\25BE  "; }
.epv-label { display: inline-block; font-size: 0.75em; padding: 0 4px; margin-right: 6px; border: 1px solid rgba(127, 127, 127, 0.5); border-radius: 3px; opacity: 0.8; }
.epv-body { margin: 2px 0 8px 2em; padding-left: 0.75em; border-left: 2px solid rgba(127, 127, 127, 0.3); }
.epv-premise > summary, .epv-exists > summary { cursor: pointer; padding: 1px 4px; }
.epv-exists > summary { opacity: 0.7; font-size: 0.85em; margin-left: 2.25em; }
.epv-muted { opacity: 0.7; }
.epv-error { color: #c00; }
.epv-rule { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.9em; white-space: pre-wrap; margin: 2px 0; }
.epv-subst td { padding: 0 0.75em 0 0; vertical-align: baseline; }
.epv-fact { margin: 0.5em 0; }
.epv-line { padding: 1px 4px; }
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

function appendSexp(parent, term, path) {
  if (path === null) {
    parent.append(term.key);
  } else if (path.length === 0) {
    parent.append(h("span", { class: "epv-hl" }, term.key));
  } else {
    parent.append(`(${term.op}`);
    term.args.forEach((arg, i) => {
      parent.append(" ");
      appendSexp(parent, arg, i === path[0] ? path.slice(1) : null);
    });
    parent.append(")");
  }
}

/** The default term renderer: an s-expression with the rewritten subterm highlighted. */
export function renderTermDefault(term, { highlight = null } = {}) {
  const span = h("span", { class: "epv-sexp" });
  appendSexp(span, term, highlight);
  return span;
}

function renderTerm(ctx, term, highlight = null) {
  const rendered = ctx.renderTerm(term, { highlight });
  return typeof rendered === "string" ? document.createTextNode(rendered) : rendered;
}

function labelBadge(p) {
  if (!p.label) return null;
  const title = p.uses > 1 ? `${p.label} is referenced ${p.uses} times in this proof` : null;
  return h("span", { class: "epv-label", title }, p.label);
}

function oneLine(s) {
  return s.replace(/\s+/g, " ").trim();
}

function isPrimitiveFact(p) {
  return p.kind === "Fiat" && p.lhs.kind === "lit" && p.lhs.key === p.rhs.key;
}

/** A short description of why a step or existence holds. */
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

function hasDetails(p) {
  return p.kind === "Rule" || p.kind === "Merge";
}

// A single rule, given fact, or merge proving that a term exists.
function isExistenceLeaf(p) {
  return (p.kind === "Rule" || p.kind === "Fiat" || p.kind === "Merge") && p.lhs.key === p.rhs.key;
}

// Builds the content of a <details> element when it is first opened.
function lazyDetails(attrs, summary, build) {
  const details = h("details", attrs, summary);
  let built = false;
  details.addEventListener("toggle", () => {
    if (details.open && !built) {
      built = true;
      details.append(build());
    }
  });
  return details;
}

// The premises, substitution, and full name of a rule (or a merge's inputs).
function justification(ctx, p) {
  const body = h("div", { class: "epv-body" });
  if (p.kind === "Rule") {
    if (p.name.includes("\n") || p.name.length > 45) body.append(h("div", { class: "epv-rule" }, p.name));
    const substitution = p.substitution.filter((e) => !e.variable.startsWith("@"));
    if (substitution.length > 0) {
      const table = h("table", { class: "epv-subst" });
      for (const { variable, term } of substitution) {
        table.append(h("tr", {}, h("td", { class: "epv-sexp" }, variable), h("td", {}, "↦"), h("td", {}, renderTerm(ctx, term))));
      }
      body.append(table);
    }
    if (p.premises.length > 0) {
      body.append(h("div", { class: "epv-muted" }, p.premises.length === 1 ? "premise:" : "premises:"));
      for (const premise of p.premises) body.append(premiseView(ctx, premise));
    }
  } else if (p.kind === "Merge") {
    body.append(h("div", { class: "epv-muted" }, "old value:"), premiseView(ctx, p.old));
    body.append(h("div", { class: "epv-muted" }, "new value:"), premiseView(ctx, p.new));
  }
  return body;
}

function statement(ctx, p) {
  const span = h("span", {});
  if (p.lhs.key === p.rhs.key) {
    span.append(renderTerm(ctx, p.lhs));
  } else {
    span.append(renderTerm(ctx, p.lhs), " = ", renderTerm(ctx, p.rhs));
  }
  return span;
}

// A sub-proof shown as one collapsed line: what it proves and, for a single
// rule or given fact, why.
function premiseView(ctx, p) {
  if (p.kind === "Eval") return h("div", { class: "epv-muted" }, "side condition, checked by evaluation");
  if (isPrimitiveFact(p)) return h("div", { class: "epv-muted" }, renderTerm(ctx, p.lhs), " (primitive)");
  const existence = isExistenceLeaf(p);
  const line = (tag, attrs) =>
    h(tag, attrs, labelBadge(p), statement(ctx, p), existence ? h("span", { class: "epv-muted" }, ` \u2014 ${describe(p)}`) : null);
  if (existence && !hasDetails(p)) return line("div", { class: "epv-line" });
  return lazyDetails({ class: "epv-premise" }, line("summary", {}), () =>
    existence ? justification(ctx, p) : h("div", { class: "epv-body" }, chainView(ctx, p)),
  );
}

function row(ctx, term, step) {
  if (!step) return [h("span", { class: "epv-rel" }), h("span", {}, renderTerm(ctx, term))];
  const title = describe(step.proof) + (step.backwards ? " (applied right to left)" : "");
  // Highlight the rewritten subterm, unless the step rewrote the whole term.
  const highlight = step.path.length > 0 ? step.path : null;
  return [
    h("span", { class: "epv-rel" }, "="),
    h("span", {}, renderTerm(ctx, term, highlight)),
    h("span", { class: "epv-why", title }, labelBadge(step.proof), step.backwards ? "\u2190 " : "", oneLine(describe(step.proof))),
  ];
}

// The chain of rewrites proving `p`, one row per term.
function chainView(ctx, p) {
  const chain = flatten(p);
  const view = h("div", { class: "epv-chain" });
  if (!chain.connected) view.append(h("div", { class: "epv-error" }, "Warning: the steps of this proof do not connect."));
  if (chain.steps.length === 0) {
    // The proof only shows that a term exists: show how it was derived.
    for (const note of chain.notes[0]) {
      const derivation = premiseView(ctx, note);
      if (derivation.tagName === "DETAILS") derivation.open = true;
      view.append(derivation);
    }
    return view;
  }
  chain.terms.forEach((term, i) => {
    const step = i === 0 ? null : chain.steps[i - 1];
    if (step && hasDetails(step.proof)) {
      const summary = h("summary", { class: "epv-row" }, ...row(ctx, term, step));
      view.append(lazyDetails({ class: "epv-step" }, summary, () => justification(ctx, step.proof)));
    } else {
      view.append(h("div", { class: "epv-row" }, ...row(ctx, term, step)));
    }
    const notes = chain.notes[i];
    if (notes.length === 0) return;
    const summary = h("summary", {}, notes.length === 1 ? "why this term exists" : "why these terms exist");
    view.append(
      lazyDetails({ class: "epv-exists" }, summary, () => {
        const body = h("div", { class: "epv-body" });
        for (const note of notes) body.append(premiseView(ctx, note));
        return body;
      }),
    );
  });
  return view;
}

function proofView(ctx, root) {
  // `prove` wraps queries that are not a single equality in a rule whose
  // premises are the query's facts.
  if (root.kind === "Rule" && root.name === QUERY_RULE) {
    const view = h("div", {}, h("div", { class: "epv-muted" }, "The query holds:"));
    const facts = root.premises.filter((premise, i) => premise.kind !== "Eval" && !isPrimitiveFact(premise) && root.premises.indexOf(premise) === i);
    for (const fact of facts) view.append(h("div", { class: "epv-fact" }, chainView(ctx, fact)));
    return view;
  }
  return chainView(ctx, root);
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
  el.replaceChildren(h("div", { class: "epv" }, proofView({ renderTerm }, root)));
  return root;
}

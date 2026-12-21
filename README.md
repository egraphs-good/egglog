# egglog: The Next-Generation Equality Saturation Engine

<a href="https://egraphs-good.github.io/egglog-demo/">
    <img alt="Web Demo" src="https://img.shields.io/badge/-web demo-blue"></a>
<a href="https://egraphs-good.github.io/egglog/docs/egglog">
    <img alt="Main Branch Documentation" src="https://img.shields.io/badge/docs-main-blue"></a>
<a href="https://codspeed.io/egraphs-good/egglog">
    <img src="https://img.shields.io/endpoint?url=https://codspeed.io/badge.json" alt="CodSpeed Badge"/></a>
<a href="https://egraphs.zulipchat.com/#narrow/stream/375765-egglog">
    <img src="https://img.shields.io/badge/zulip-join%20chat-blue" alt="Zulip Chat"/></a>
<a href="https://codecov.io/gh/egraphs-good/egglog" >
    <img src="https://codecov.io/gh/egraphs-good/egglog/graph/badge.svg?token=7FWFBSKLQE"/></a>

This is the repo for the core of the [`egglog` engine](https://egraphs-good.github.io/egglog/), which combines the power of equality saturation and Datalog.

For getting started, try out the [egglog tutorial](https://egraphs-good.github.io/egglog-tutorial)!

You can also [run egglog in your web browser](https://egraphs-good.github.io/egglog-demo/) or check out [the documentation](https://egraphs-good.github.io/egglog/docs/egglog).

For a "battery-included" experience, we recommend [egglog-experimental](https://github.com/egraphs-good/egglog-experimental). It provides more features through additional `egglog` plugins.

If you want to cite `egglog`, please use [this citation](./CITATION.bib).

---

The following instructions are for using/developing the core directly.

## Prerequisites & compilation

Install [Cargo](https://doc.rust-lang.org/cargo/getting-started/installation.html).

```
git clone git@github.com:egraphs-good/egglog.git
cargo install --path=egglog
```

## Usage

The core can be used in REPL mode with:

```
cargo run --release
```

The standard mode processes an input file:

```
cargo run --release [-f fact-directory] [--to-json] [--to-dot] [--to-svg] [-j --threads <THREADS>] <files.egg>
```

* The `--to-dot` command will save a graphviz dot file at the end of the program, replacing the `.egg` extension with `.dot`.
* The `--to-svg`, which requires [Graphviz to be installed](https://graphviz.org/download/), will save a graphviz svg file at the end of the program, replacing the `.egg` extension with `.svg`.
* The `--to-json` command will save the serialized e-graph as JSON, replacing the `.egg` extension with `.json`.
* The serialized outputs hold the whole e-graph by default. `--max-functions` and `--max-calls-per-function` limit all of them, which keeps Graphviz layout fast on large e-graphs.
* Set `RUST_LOG=INFO` to see more logging messages, as we use [env-logger](https://docs.rs/env_logger/latest/env_logger/) defaulting to `warn`.
* The `-j` option specifies the number of threads to use for parallel execution. The default value is `1`, which runs everything in a single thread. Passing `0` will use the maximum inferred parallelism available on the current system.

With `--extract-dag`, each `extract` prints one JSON object. For example,
`(Pair (A) (A))` prints `{"nodes":[["app","A",[]],["app","Pair",[0,0]]],"roots":[1]}`.
Children index earlier nodes. Variants share one table and keep their root order.
Variables and strings use `["var",name]` and `["string",value]`; booleans use
`["bool",value]` and unit uses `["unit"]`. Numeric payloads in `["int",text]`
and `["float",text]` are strings to preserve large integers and non-finite floats.
Other commands keep their usual output.

A leaf followed by `d` pairs that each reuse the previous term twice needs
`d + 1` nodes and `2d` child indices. Expanding it would print `2^d` leaves.
The JSON writer visits each arena node once. Output bytes also depend on
the lengths of names, literals and decimal indices.

One can also use `egglog` as a Rust library by adding the following to your `Cargo.toml`:

```
[dependencies]
egglog = "3.0.0"
```

See also the [Python binding](https://github.com/egraphs-good/egglog-python) for using `egglog` in Python.

Egglog can also be compiled to WebAssembly, see [./wasm-example](./wasm-example) for more information.

## Community extensions

The community has maintained egglog extensions for IDEs. However, they are outdated at the time of writing.

* [@hatoo](https://github.com/hatoo) maintains an [egglog-language extension](https://marketplace.visualstudio.com/items?itemName=hatookov.egglog-language) in VS Code (just search for "egglog" in VS Code). (Outdated)
* [@segeljakt](https://github.com/segeljakt) maintains a [Neovim plugin](https://github.com/segeljakt/tree-sitter-egg) for egglog using tree-sitter. (Outdated)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development, testing, benchmarking, and issue guidance.

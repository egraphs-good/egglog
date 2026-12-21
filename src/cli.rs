use crate::*;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};

use clap::Parser;
use egglog_ast::span::SrcFile;
use env_logger::Env;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Node count above which `--to-svg` warns that Graphviz layout will be slow.
const SVG_SLOW_NODES: usize = 1000;

#[derive(Debug, Parser)]
#[command(version = env!("FULL_VERSION"), about = env!("CARGO_PKG_DESCRIPTION"))]
struct Args {
    /// Directory for files when using `input` and `output` commands
    #[clap(short = 'F', long)]
    fact_directory: Option<PathBuf>,
    /// Turns off the seminaive optimization
    #[clap(long)]
    naive: bool,
    /// Skips tree-decomposition during query planning. Tree decomposition
    /// tries to decompose complex queries into smaller independent subqueries,
    /// and evaluate them separately. It has a better theoretical guarantee,
    /// but sometimes the decomposed subqueries (called "bags") can be much larger
    /// than the final output, which leads to worse performance sometimes.
    ///
    /// Setting this flag forces the query planner to skip tree decomposition and
    /// evaluate the query as a single bag.
    ///
    /// You can also disable tree decomposition on a per-rule basis with the `:no-decomp` label
    /// on rules.
    #[clap(long)]
    no_decomp: bool,
    /// Prints extra information, which can be useful for debugging
    #[clap(long, default_value_t = RunMode::Normal)]
    mode: RunMode,
    /// The file names for the egglog files to run
    inputs: Vec<PathBuf>,
    /// Print each extraction as a JSON DAG with shared child indices
    #[clap(long)]
    extract_dag: bool,
    /// Serializes the egraph for each egglog file as JSON
    #[clap(long)]
    to_json: bool,
    /// Serializes the egraph for each egglog file as a dot file
    #[clap(long)]
    to_dot: bool,
    /// Serializes the egraph for each egglog file as an SVG
    #[clap(long)]
    to_svg: bool,
    /// Splits the serialized egraph into primitives and non-primitives
    #[clap(long)]
    serialize_split_primitive_outputs: bool,
    /// Maximum number of functions to keep in the JSON, dot, and SVG output (unlimited by default)
    #[clap(long)]
    max_functions: Option<usize>,
    /// Maximum number of calls per function to keep in the JSON, dot, and SVG output (unlimited by default)
    #[clap(long)]
    max_calls_per_function: Option<usize>,
    /// Number of times to inline leaves
    #[clap(long, default_value = "0")]
    serialize_n_inline_leaves: usize,
    #[clap(short = 'j', long, default_value = "1")]
    /// Number of threads to use for parallel execution. Passing `0` will use the maximum
    /// inferred parallelism available on the current system.
    threads: usize,
    #[arg(value_enum)]
    #[clap(long, default_value_t = ReportLevel::TimeOnly)]
    report_level: ReportLevel,
    #[clap(long)]
    save_report: Option<PathBuf>,
    /// Treat missing `$` prefixes on globals as errors instead of warnings
    #[clap(long = "strict-mode")]
    strict_mode: bool,
    /// Run the terms encoding of equality saturation
    #[clap(long)]
    term_encoding: bool,
    /// Run with proof generation enabled
    #[clap(long)]
    proofs: bool,
    /// Enable proof testing, turning all `check` statements into `prove` statements
    #[clap(long)]
    proof_testing: bool,
    /// Writes each proof as a web page that renders it with egglog's proof
    /// viewer, to `DIR/<file stem>-<n>.html` for the file's `n`th proof.
    /// Implies `--proofs`.
    #[clap(short = 'P', long, value_name = "DIR", requires = "inputs")]
    visualize_proofs: Option<PathBuf>,
}

/// Start a command-line interface for the E-graph.
///
/// This is what vanilla egglog uses, and custom egglog builds (i.e., "egglog batteries included")
/// should also call this function.
#[allow(clippy::disallowed_macros)]
pub fn cli(mut egraph: EGraph) {
    env_logger::Builder::from_env(Env::default().default_filter_or("warn"))
        .format_timestamp(None)
        .format_target(false)
        .parse_default_env()
        .init();

    let args = Args::parse();

    egraph.set_num_threads(args.threads);

    if args.term_encoding {
        egraph = egraph.with_term_encoding_enabled();
    }

    if args.proofs || args.visualize_proofs.is_some() {
        egraph = egraph.with_proofs_enabled();
    }

    if args.proof_testing {
        egraph = egraph.with_proofs_enabled();
        egraph = egraph.with_proof_testing();
    }

    egraph.fact_directory.clone_from(&args.fact_directory);
    egraph.seminaive = !args.naive;
    egraph.no_decomp = args.no_decomp;
    egraph.set_report_level(args.report_level);
    if args.strict_mode {
        egraph.set_strict_mode(true);
    }
    if args.inputs.is_empty() {
        match egraph.repl_with_format(
            io::stdin(),
            io::stdout(),
            args.mode,
            io::stdin().is_terminal(),
            args.extract_dag,
        ) {
            Ok(()) => std::process::exit(0),
            Err(err) => {
                log::error!("{err}");
                std::process::exit(1)
            }
        }
    } else {
        for input in &args.inputs {
            let program = match std::fs::read_to_string(input) {
                Ok(program) => program,
                Err(e) => {
                    let arg = input.to_string_lossy();
                    log::error!("Failed to read file {arg}: {e}");
                    std::process::exit(1)
                }
            };

            let outputs = match run_commands(
                &mut egraph,
                Some(input.to_string_lossy().into_owned()),
                &program,
                io::stdout(),
                args.mode,
                args.extract_dag,
            ) {
                Ok(Some(outputs)) => outputs,
                _ => std::process::exit(1),
            };

            if let Some(dir) = &args.visualize_proofs {
                write_proof_pages(&egraph, dir, input, &outputs);
            }

            if args.to_json || args.to_dot || args.to_svg {
                let serialized_output = egraph.serialize(SerializeConfig {
                    max_functions: args.max_functions,
                    max_calls_per_function: args.max_calls_per_function,
                    ..SerializeConfig::default()
                });
                if !serialized_output.is_complete() {
                    log::warn!("{}", serialized_output.omitted_description());
                }
                let mut serialized = serialized_output.egraph;
                if args.serialize_split_primitive_outputs {
                    serialized.split_classes(|id, _| egraph.from_node_id(id).is_primitive())
                }
                for _ in 0..args.serialize_n_inline_leaves {
                    serialized.inline_leaves();
                }

                // if we are splitting primitive outputs, add `-split` to the end of the file name
                let serialize_filename = if args.serialize_split_primitive_outputs {
                    input.with_file_name(format!(
                        "{}-split",
                        input
                            .file_stem()
                            .map(|s| s.to_string_lossy())
                            .unwrap_or_default()
                    ))
                } else {
                    input.clone()
                };
                if args.to_dot {
                    let dot_path = serialize_filename.with_extension("dot");
                    if let Err(e) = serialized.to_dot_file(dot_path.clone()) {
                        log::error!("Failed to write dot file to {dot_path:?}: {e}");
                        std::process::exit(1)
                    }
                }
                if args.to_svg {
                    let n_nodes = serialized.nodes.len();
                    if n_nodes > SVG_SLOW_NODES {
                        log::warn!(
                            "Laying out {n_nodes} nodes as SVG may take a long time. Pass --max-functions and --max-calls-per-function to render a smaller graph."
                        );
                    }
                    let svg_path = serialize_filename.with_extension("svg");
                    if let Err(e) = serialized.to_svg_file(svg_path.clone()) {
                        log::error!(
                            "Failed to write svg file to {svg_path:?}: {e}. Make sure you have the `dot` executable installed"
                        );
                        std::process::exit(1)
                    }
                }
                if args.to_json {
                    let json_path = serialize_filename.with_extension("json");
                    if let Err(e) = serialized.to_json_file(json_path.clone()) {
                        log::error!("Failed to write json file to {json_path:?}: {e}");
                        std::process::exit(1)
                    }
                }
            }
        }
    }

    if let Some(report_path) = args.save_report {
        let report = egraph.get_overall_run_report();
        let file = match std::fs::File::create(&report_path) {
            Ok(file) => file,
            Err(e) => {
                log::error!("Failed to create report file at {report_path:?}: {e}");
                std::process::exit(1)
            }
        };
        if let Err(e) = serde_json::to_writer(file, &report) {
            log::error!("Failed to serialize report: {e}");
            std::process::exit(1)
        }
        log::info!("Saved report to {report_path:?}");
    }

    // no need to drop the egraph if we are going to exit
    std::mem::forget(egraph)
}

impl EGraph {
    /// Start a Read-Eval-Print Loop with standard I/O.
    pub fn repl(&mut self, mode: RunMode) -> io::Result<()> {
        self.repl_with(io::stdin(), io::stdout(), mode, io::stdin().is_terminal())
    }

    /// Start a Read-Eval-Print Loop with the given input and output channel.
    pub fn repl_with<R, W>(
        &mut self,
        input: R,
        output: W,
        mode: RunMode,
        is_terminal: bool,
    ) -> io::Result<()>
    where
        R: Read,
        W: Write,
    {
        self.repl_with_format(input, output, mode, is_terminal, false)
    }

    fn repl_with_format<R: Read, W: Write>(
        &mut self,
        input: R,
        mut output: W,
        mode: RunMode,
        is_terminal: bool,
        extract_dag: bool,
    ) -> io::Result<()> {
        // https://doc.rust-lang.org/beta/std/io/trait.IsTerminal.html#examples
        if is_terminal {
            output.write_all(welcome_prompt().as_bytes())?;
            output.write_all(b"\n> ")?;
            output.flush()?;
        }
        let mut cmd_buffer = String::new();

        for line in BufReader::new(input).lines() {
            let line_str = line?;
            cmd_buffer.push_str(&line_str);
            cmd_buffer.push('\n');
            // handles multi-line commands
            if should_eval(&cmd_buffer) {
                run_commands(self, None, &cmd_buffer, &mut output, mode, extract_dag)?;
                cmd_buffer = String::new();
                if is_terminal {
                    output.write_all(b"> ")?;
                    output.flush()?;
                }
            }
        }

        if !cmd_buffer.is_empty() {
            run_commands(self, None, &cmd_buffer, &mut output, mode, extract_dag)?;
        }

        Ok(())
    }
}

/// Writes each proof in `outputs`, the outputs of running `input`, as a page in `dir`.
fn write_proof_pages(egraph: &EGraph, dir: &Path, input: &Path, outputs: &[CommandOutput]) {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    let program = program_source(egraph);
    let proofs = outputs.iter().filter_map(|output| match output {
        CommandOutput::ProveExists {
            proof_store,
            proof_id,
        } => Some(proof_store.proof_to_string(*proof_id)),
        _ => None,
    });
    for (i, proof) in proofs.enumerate() {
        let path = dir.join(format!("{stem}-{}.html", i + 1));
        let page = proofs::proof_viewer::proof_html(&proof, &program);
        if let Err(e) = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&path, page)) {
            log::error!("Failed to write proof to {path:?}: {e}");
            std::process::exit(1)
        }
        log::info!("Wrote proof to {path:?}");
    }
}

/// The source files the program's rules and functions were written in, for the
/// proof viewer to show them as written.
fn program_source(egraph: &EGraph) -> String {
    let mut files: Vec<&Arc<SrcFile>> = vec![];
    for command in &egraph.proof_check_program {
        let span = match command {
            ResolvedNCommand::NormRule { rule } => &rule.span,
            ResolvedNCommand::Function(decl) => &decl.span,
            _ => continue,
        };
        if let Span::Egglog(span) = span
            && !files.iter().any(|file| Arc::ptr_eq(file, &span.file))
        {
            files.push(&span.file);
        }
    }
    files
        .iter()
        .map(|file| file.contents.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn welcome_prompt() -> String {
    format!("Welcome to Egglog REPL! (build: {})", env!("FULL_VERSION"))
}

fn should_eval(curr_cmd: &str) -> bool {
    all_sexps(SexpParser::new(None, curr_cmd)).is_ok()
}

/// Runs `command`, printing its outputs. Returns the outputs, or `None` if it
/// failed (after logging the error).
fn run_commands<W>(
    egraph: &mut EGraph,
    filename: Option<String>,
    command: &str,
    mut output: W,
    mode: RunMode,
    extract_dag: bool,
) -> io::Result<Option<Vec<CommandOutput>>>
where
    W: Write,
{
    if mode == RunMode::ShowDesugaredEgglog {
        return Ok(match egraph.resolve_program(filename, command) {
            Ok(resolved) => {
                let sanitized = sanitize_internal_names(&resolved);

                for line in sanitized {
                    writeln!(output, "{line}")?;
                }
                Some(vec![])
            }
            Err(err) => {
                log::error!("{err}");
                None
            }
        });
    };

    Ok(match egraph.parse_and_run_program(filename, command) {
        Ok(msgs) => {
            if mode != RunMode::NoMessages {
                for msg in &msgs {
                    match msg {
                        CommandOutput::ExtractBest(dag, _, root) if extract_dag => {
                            write_term_dag(&mut output, dag, std::slice::from_ref(root))?;
                        }
                        CommandOutput::ExtractVariants(dag, roots) if extract_dag => {
                            write_term_dag(&mut output, dag, roots)?;
                        }
                        _ => write!(output, "{msg}")?,
                    }
                }
            }
            if mode == RunMode::Interactive {
                writeln!(output, "(done)")?;
            }
            Some(msgs)
        }
        Err(err) => {
            log::error!("{err}");
            if mode == RunMode::Interactive {
                writeln!(output, "(error)")?;
            }
            None
        }
    })
}

// Batch the small JSON writes for one extraction, never across REPL commands.
fn write_term_dag(out: impl Write, dag: &TermDag, roots: &[TermId]) -> io::Result<()> {
    let mut buf = io::BufWriter::new(out);
    let result = write_dag_json(&mut buf, dag, roots).and_then(|()| buf.flush());
    // Dropping a BufWriter after a failed flush can retry the failed write.
    drop(buf.into_parts());
    result
}

/// Write the extraction's arena in insertion order. Children already have
/// indices when an application is interned, so readers can decode in one pass.
fn write_dag_json(mut out: impl Write, dag: &TermDag, roots: &[TermId]) -> io::Result<()> {
    write!(out, "{{\"nodes\":[")?;
    for id in 0..dag.size() {
        if id > 0 {
            write!(out, ",")?;
        }
        match dag.get(id) {
            Term::App(head, children) => serde_json::to_writer(&mut out, &("app", head, children))?,
            Term::Lit(lit) => match lit {
                Literal::Int(i) => serde_json::to_writer(&mut out, &("int", i.to_string()))?,
                Literal::Float(x) => serde_json::to_writer(&mut out, &("float", x.to_string()))?,
                Literal::String(s) => serde_json::to_writer(&mut out, &("string", s))?,
                Literal::Bool(b) => serde_json::to_writer(&mut out, &("bool", b))?,
                Literal::Unit => serde_json::to_writer(&mut out, &["unit"])?,
            },
            Term::Var(name) => serde_json::to_writer(&mut out, &("var", name))?,
        }
    }
    write!(out, "],\"roots\":")?;
    serde_json::to_writer(&mut out, roots)?;
    writeln!(out, "}}")
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Copy)]
pub enum RunMode {
    Normal,
    ShowDesugaredEgglog,
    Interactive,
    NoMessages,
}

impl Display for RunMode {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            RunMode::Normal => write!(f, "normal"),
            RunMode::ShowDesugaredEgglog => write!(f, "desugar"),
            RunMode::Interactive => write!(f, "interactive"),
            RunMode::NoMessages => write!(f, "no-messages"),
        }
    }
}

impl FromStr for RunMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "normal" => Ok(RunMode::Normal),
            "desugar" => Ok(RunMode::ShowDesugaredEgglog),
            "interactive" => Ok(RunMode::Interactive),
            "no-messages" => Ok(RunMode::NoMessages),
            _ => Err(format!("Unknown run mode: {s}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_dag_preserves_shared_children_and_variant_order() {
        let mut dag = TermDag::default();
        let leaf = dag.lit(Literal::String("a\"b\n".into()));
        let x = dag.var("x".into());
        let pair = dag.app("Pair".into(), vec![leaf, x, leaf]);
        let mut bytes = Vec::new();
        write_term_dag(&mut bytes, &dag, &[pair, x, pair]).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
            serde_json::json!({
                "nodes": [["string","a\"b\n"], ["var","x"], ["app","Pair",[0,1,0]]],
                "roots": [2,1,2]
            })
        );
    }

    #[test]
    fn extract_dag_does_not_retry_a_failed_record() {
        struct FailOnce(bool);
        impl Write for FailOnce {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                assert!(!self.0, "retried a failed write");
                self.0 = true;
                Err(io::ErrorKind::BrokenPipe.into())
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let err = write_term_dag(FailOnce(false), &TermDag::default(), &[]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
    }

    #[test]
    fn extract_dag_from_repl() {
        let program = "(datatype T (A) (Pair T T)) (extract (Pair (A) (A)))";
        let mut buf = Vec::new();
        EGraph::default()
            .repl_with_format(
                program.as_bytes(),
                &mut buf,
                RunMode::Interactive,
                false,
                true,
            )
            .unwrap();
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "{\"nodes\":[[\"app\",\"A\",[]],[\"app\",\"Pair\",[0,0]]],\"roots\":[1]}\n(done)\n"
        );
    }

    #[test]
    fn test_should_eval() {
        #[rustfmt::skip]
        let test_cases = vec![
            vec![
                "(extract",
                "\"1",
                ")",
                "(",
                ")))",
                "\"",
                ";; )",
                ")"
            ],
            vec![
                "(extract 1) (extract",
                "2) (",
                "extract 3) (extract 4) ;;;; ("
            ],
            vec![
                "(extract \"\\\")\")"
            ]];
        for test in test_cases {
            let mut cmd_buffer = String::new();
            for (i, line) in test.iter().enumerate() {
                cmd_buffer.push_str(line);
                cmd_buffer.push('\n');
                assert_eq!(should_eval(&cmd_buffer), i == test.len() - 1);
            }
        }
    }

    #[test]
    fn test_repl() {
        let mut egraph = EGraph::default();

        let input = "(extract 1)";
        let mut output = Vec::new();
        egraph
            .repl_with(input.as_bytes(), &mut output, RunMode::Normal, false)
            .unwrap();
        assert_eq!(String::from_utf8(output).unwrap(), "1\n");

        let input = "\n\n\n";
        let mut output = Vec::new();
        egraph
            .repl_with(input.as_bytes(), &mut output, RunMode::Normal, false)
            .unwrap();
        assert_eq!(String::from_utf8(output).unwrap(), "");

        let input = "(extract 1)";
        let mut output = Vec::new();
        egraph
            .repl_with(input.as_bytes(), &mut output, RunMode::Interactive, false)
            .unwrap();
        assert_eq!(String::from_utf8(output).unwrap(), "1\n(done)\n");

        let input = "xyz";
        let mut output: Vec<u8> = Vec::new();
        egraph
            .repl_with(input.as_bytes(), &mut output, RunMode::Interactive, false)
            .unwrap();
        assert_eq!(String::from_utf8(output).unwrap(), "(error)\n");

        let missing_include = std::env::temp_dir().join(format!(
            "egglog_missing_include_{}_{}.egg",
            std::process::id(),
            "repl_test"
        ));
        let input = format!(
            "(include \"{}\")",
            missing_include.to_string_lossy().replace('\\', "/")
        );
        let mut output = Vec::new();
        egraph
            .repl_with(input.as_bytes(), &mut output, RunMode::Interactive, false)
            .unwrap();
        assert_eq!(String::from_utf8(output).unwrap(), "(error)\n");

        let input = "(extract 1)";
        let mut output = Vec::new();
        egraph
            .repl_with(
                input.as_bytes(),
                &mut output,
                RunMode::ShowDesugaredEgglog,
                false,
            )
            .unwrap();
        assert_eq!(String::from_utf8(output).unwrap(), "(extract 1 0)\n");

        let input = "(extract 1)";
        let mut output = Vec::new();
        egraph
            .repl_with(input.as_bytes(), &mut output, RunMode::NoMessages, false)
            .unwrap();
        assert_eq!(String::from_utf8(output).unwrap(), "");

        let input = "(extract 1)";
        let mut output = Vec::new();
        egraph
            .repl_with(input.as_bytes(), &mut output, RunMode::Normal, true)
            .unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            format!("{}\n> 1\n> ", welcome_prompt())
        );
    }
}

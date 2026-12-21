//! Core free join execution.
//!
//! The probe layer in `probe.rs` adapts every physical representation of an
//! atom's current rows to the two operations needed by join execution: look up
//! one key, or enumerate all keys. A probe may read a persistent table index, a
//! tiny residual index, or an arena-allocated packed trie shared across plans
//! when their roots match. It returns the matching rows in a representation
//! that later stages can refine without copying them. This separation keeps the
//! stage executor independent of the storage strategy selected for each access.
//!
//! The join-tail layer in `join_tail.rs` manages the state needed after
//! execution enters the recursive portion of a plan. Its helpers determine
//! which atom rows and materializations remain live, reorder the remaining
//! stages with dynamic variable ordering (DVO), identify results that can stay
//! factorized until action execution, and clone only the live state when work
//! moves to another task. Index selection and probing remain in the probe
//! layer; the join-tail layer decides their order and lifetime.

use std::{cell::RefCell, cmp, mem, sync::Arc};

use dashmap::mapref::{entry::Entry, one::RefMut};
use egglog_concurrency::{Scope, SharedArena};
use egglog_reports::{ReportLevel, RuleReport, RuleSetReport};
use smallvec::SmallVec;
use web_time::Instant;

use crate::{
    Constraint, OffsetRange, Pool, SubsetRef,
    action::{Bindings, ExecutionState, ExecutionStateSeed, ExternalContext},
    common::{DashMap, HashMap, IndexMap, Value},
    numeric_id::{DenseIdMap, NumericId},
    offsets::{Offsets, RowId, SortedOffsetVector, Subset},
    parallel_heuristics::{
        MIN_TOP_INDEX_KEYS_PER_WORKER, action_batch_size, free_join_can_fork,
        free_join_fork_min_frames, parallelize_db_level_op, top_index_shape_is_eligible,
    },
    query::{Atom, RuleSet},
    row_buffer::{RowBuffer, TaggedRowBuffer},
    table_spec::{ColumnId, Offset, WrappedTableRef},
};

use super::{
    ActionId, AtomId, ColumnIds, Database, TableId, Variable,
    frame_update::{FrameUpdates, UpdateInstr},
    join_tail::{
        BindingInfo, BindingSet, BorrowedLocalState, InstrOrder, LeafScans, LocalState,
        MatchCounter, RetiredLocalStates, SubsetClonePlan, atom_tail_use, estimate_size,
        is_reorder_barrier, materialization_is_live_in_tail, select_next_stage,
    },
    packed_cache::{FilteredRootCatalog, OwnedAtomRows, TrieCache, canonical_constraints},
    packed_trie::{ChildShape, TrieNode},
    plan::{JoinHeader, JoinStage, JoinStages, MatId, MatScanMode, MatSpec, Plan},
    prepared_index::{
        PreparedIndexRef, PreparedJoinIndexes, PreparedPlanIndexes, StageMask,
        columns_are_cacheable,
    },
    probe::{
        AtomRows, AtomRowsKind, CatalogFilter, Descent, LazyArenaHandle, PackedProbe, ProbeIndex,
        ProbeRequest, Prober, SortedScalarProbe, seek_sorted_key,
    },
    residual_index::{SMALL_RESIDUAL, SmallColumnIndex, SmallExactProbe},
    with_pool_set,
};

const TOP_COVER_PARTITIONS_PER_WORKER: usize = 4;
const MIN_TOP_COVER_ROWS_PER_PARTITION: usize = 256;
const TOP_INDEX_RANGES_PER_WORKER: usize = 32;

/// Split a cover subset into bounded ordinal ranges without materializing its
/// row IDs. Keeping several ranges per worker gives work stealing room to
/// absorb join-selectivity skew while the minimum size keeps handoff coarse.
fn top_cover_partitions(
    cover_rows: usize,
    workers: usize,
    min_rows_per_partition: usize,
) -> Option<Vec<TopLevelPartition>> {
    if workers <= 1 || cover_rows < min_rows_per_partition.saturating_mul(workers) {
        return None;
    }

    let target_partitions = workers.saturating_mul(TOP_COVER_PARTITIONS_PER_WORKER);
    let rows_per_partition = cover_rows
        .div_ceil(target_partitions)
        .max(min_rows_per_partition);
    let mut partitions = Vec::with_capacity(cover_rows.div_ceil(rows_per_partition));
    for start in (0..cover_rows).step_by(rows_per_partition) {
        partitions.push(TopLevelPartition::CoverRange {
            start,
            scan_size: cmp::min(rows_per_partition, cover_rows - start),
        });
    }
    Some(partitions)
}

/// Split an unsharded scalar index into disjoint key-ordinal ranges.
///
/// Unlike scan-and-project partitioning, this borrows the scalar index that
/// normal join execution has already built for the filtered root. It therefore
/// adds no row-ID copy or second sort for seminaive and constrained subsets.
/// The aggressive overpartitioning leaves enough independent work to absorb
/// skew in the number of join results produced by each leading key.
fn top_index_range_partitions(
    leader_keys: usize,
    workers: usize,
    min_keys_per_worker: usize,
) -> Option<Vec<TopLevelPartition>> {
    if workers <= 1 || leader_keys < min_keys_per_worker.saturating_mul(workers) {
        return None;
    }

    let target_partitions = workers.saturating_mul(TOP_INDEX_RANGES_PER_WORKER);
    let keys_per_partition = leader_keys
        .div_ceil(target_partitions)
        .max(min_keys_per_worker);
    let mut partitions = Vec::with_capacity(leader_keys.div_ceil(keys_per_partition));
    for start in (0..leader_keys).step_by(keys_per_partition) {
        partitions.push(TopLevelPartition::IndexRange {
            start,
            scan_size: cmp::min(keys_per_partition, leader_keys - start),
        });
    }
    Some(partitions)
}

/// One coarse, disjoint partition used to drive the top join level.
///
/// Cached scalar intersections naturally partition by physical index shard.
/// Filtered scalar indexes use borrowed key-ordinal ranges, and fused
/// intersections use ordinal ranges of their cover subset. The range forms
/// work for dense, sparse, whole-table, and seminaive subsets without copying
/// row IDs. `scan_size` is the number of leader keys or cover rows in the
/// partition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TopLevelPartition {
    IndexShard { shard: usize, scan_size: usize },
    IndexRange { start: usize, scan_size: usize },
    CoverRange { start: usize, scan_size: usize },
}

impl TopLevelPartition {
    fn scan_size(self) -> usize {
        match self {
            Self::IndexShard { scan_size, .. }
            | Self::IndexRange { scan_size, .. }
            | Self::CoverRange { scan_size, .. } => scan_size,
        }
    }
}

fn cover_scan_bounds(partition: Option<TopLevelPartition>, cover_rows: usize) -> (Offset, usize) {
    match partition {
        Some(TopLevelPartition::CoverRange { start, scan_size }) => {
            debug_assert!(start <= cover_rows);
            debug_assert!(scan_size <= cover_rows - start);
            (Offset::from_usize(start), scan_size)
        }
        None => (Offset::new(0), cover_rows),
        Some(TopLevelPartition::IndexShard { .. } | TopLevelPartition::IndexRange { .. }) => {
            unreachable!("an index partition can only drive a scalar intersection")
        }
    }
}

impl Database {
    /// Run `rule_set` to completion.
    ///
    /// `context` is visible to any external function the rules reach; pass
    /// `None` if there is nothing to share.
    pub fn run_rule_set(
        &mut self,
        rule_set: &RuleSet,
        report_level: ReportLevel,
        context: ExternalContext<'_>,
    ) -> RuleSetReport {
        if rule_set.plans.is_empty() {
            return RuleSetReport::default();
        }
        let match_counter = Arc::new(MatchCounter::new(rule_set.actions.n_ids()));
        // Every packed trie node of this run lives in one arena. Nodes below a
        // shared root are published to every plan, so they must outlive the
        // plan that built them; the arena is dropped with the trie cache
        // after all plans finish and before catalog indexes reset.
        let arena = SharedArena::new();
        // Trie roots and everything built below them are shared across all
        // plans in this run. Tables are frozen for the duration, so a given
        // root key always denotes the same subset; the cache is scoped to (and
        // dropped at the end of) this call. Only roots used by more than one
        // plan are shared: `None` means `root_node` builds fresh per-plan roots
        // with zero added work — no signature machinery and (crucially on
        // many-core hosts) no DashMap allocation. The pre-pass is a cheap scan
        // of the plans' atoms; the shard count is matched to the thread count
        // (see `with_shared`).
        let trie_cache: Option<Arc<TrieCache>> = {
            let shared =
                TrieCache::compute_shared(rule_set.plans.values().map(|(plan, _, _)| plan));
            (!shared.is_empty()).then(|| Arc::new(TrieCache::with_shared(shared)))
        };

        let search_and_apply_timer = Instant::now();
        // let mut rule_reports: HashMap<String, Vec<RuleReport>>;
        let mut rule_reports: HashMap<Arc<str>, Vec<RuleReport>>;
        let exec_state = ExecutionState::new(self.read_only_view_with(context), Default::default());
        if parallelize_db_level_op(self.total_size_estimate) {
            let dash_rule_reports: Arc<DashMap<Arc<str>, Vec<RuleReport>>> =
                Arc::new(DashMap::default());
            let db: &Database = self;
            egglog_concurrency::scope(|scope| {
                for (plan, desc, symbol_map) in rule_set.plans.values() {
                    let report_plan = match report_level {
                        ReportLevel::TimeOnly => None,
                        ReportLevel::WithPlan | ReportLevel::StageInfo => {
                            Some(plan.to_report(symbol_map))
                        }
                    };

                    let dash_rule_reports = dash_rule_reports.clone();
                    let desc = desc.clone();
                    let exec_state = exec_state.seed();
                    let match_counter = match_counter.clone();
                    let trie_cache = trie_cache.clone();
                    let arena = &arena;
                    scope.spawn(move |_| {
                        let search_and_apply_timer = Instant::now();
                        let join_state = JoinState::new(db, exec_state, trie_cache, arena);
                        let mut binding_info = BindingInfo::default();
                        let mut roots_ready = true;
                        for (id, info) in plan.atoms().iter() {
                            let headers: SmallVec<[&JoinHeader; 2]> =
                                plan.header().iter().filter(|h| h.atom == id).collect();
                            match join_state.root_node(info.table, &headers) {
                                Some(node) => binding_info.insert_node(id, node),
                                None => {
                                    roots_ready = false;
                                    break;
                                }
                            }
                        }

                        // Prepared slots are execution-local and can be large.
                        // Empty roots are common in fixpoint confirmation
                        // passes, so do not construct the sidecar until the
                        // query can actually run.
                        let prepared_index =
                            roots_ready.then(|| PreparedPlanIndexes::new(db, plan));
                        let search_and_apply_time = egglog_concurrency::scope(|query_scope| {
                            let mut action_buf = ScopedActionBuffer::new(
                                query_scope,
                                rule_set,
                                match_counter.clone(),
                            );

                            'eval: {
                                let Some(prepared_index) = prepared_index.as_ref() else {
                                    break 'eval;
                                };
                                match (plan, prepared_index) {
                                    (
                                        Plan::SinglePlan(plan),
                                        PreparedPlanIndexes::Single(prepared),
                                    ) => {
                                        join_state.run_join_stages(
                                            &plan.stages,
                                            prepared,
                                            &plan.atoms,
                                            plan.actions,
                                            &mut binding_info,
                                            &mut action_buf,
                                        );
                                    }
                                    (
                                        Plan::DecomposedPlan(plan),
                                        PreparedPlanIndexes::Decomposed {
                                            blocks: prepared_blocks,
                                            result: prepared_result,
                                        },
                                    ) => {
                                        let mut materializations: DenseIdMap<
                                            MatId,
                                            Arc<DashMap<Vec<Value>, RowBuffer>>,
                                        > = DenseIdMap::with_capacity(plan.stages.blocks.len());
                                        for i in 0..plan.stages.blocks.len() {
                                            materializations.insert(
                                                MatId::from_usize(i),
                                                Arc::new(Default::default()),
                                            );
                                        }
                                        let specs: Arc<DenseIdMap<MatId, MatSpec>> = Arc::new(
                                            plan.stages
                                                .blocks
                                                .iter()
                                                .enumerate()
                                                .map(|(i, block)| {
                                                    (MatId::from_usize(i), block.1.clone())
                                                })
                                                .collect(),
                                        );
                                        let mut materializations = Arc::new(materializations);

                                        for (mat_id, (stage_block, prepared_block)) in plan
                                            .stages
                                            .blocks
                                            .iter()
                                            .zip(prepared_blocks)
                                            .enumerate()
                                        {
                                            let mat_id = MatId::from_usize(mat_id);
                                            // Keep task-local join state alive until the stage has
                                            // quiesced. Besides making destruction deterministic,
                                            // this prevents many workers from concurrently decrementing
                                            // the same plan-state Arc counters as their tasks finish.
                                            let retired_states = RetiredLocalStates::default();
                                            egglog_concurrency::scope(|stage_scope| {
                                                let mut materializer = ScopedMaterializer {
                                                    scope: stage_scope,
                                                    retired_states: &retired_states,
                                                    specs: specs.clone(),
                                                    materializations: materializations.clone(),
                                                    scratch_key: Default::default(),
                                                    scratch_val: Default::default(),
                                                };
                                                join_state.run_join_stages(
                                                    &stage_block.0,
                                                    prepared_block,
                                                    &plan.atoms,
                                                    mat_id,
                                                    &mut binding_info,
                                                    &mut materializer,
                                                );
                                            });
                                            if materializations[mat_id].is_empty() {
                                                break 'eval;
                                            }
                                            assert_eq!(Arc::strong_count(&materializations), 1);
                                            let mut materializations_dearc =
                                                Arc::unwrap_or_clone(materializations);
                                            let materialization = mem::take(
                                                Arc::get_mut(&mut materializations_dearc[mat_id])
                                                    .unwrap(),
                                            )
                                            .into_iter()
                                            .collect::<IndexMap<_, _>>();
                                            binding_info
                                                .materializations
                                                .insert(mat_id, Arc::new(materialization));
                                            materializations = Arc::new(materializations_dearc);
                                        }
                                        join_state.run_join_stages(
                                            &plan.result_block,
                                            prepared_result,
                                            &plan.atoms,
                                            plan.actions,
                                            &mut binding_info,
                                            &mut action_buf,
                                        );
                                    }
                                    _ => {
                                        unreachable!("prepared plan shape must match logical plan")
                                    }
                                }
                            }
                            // Preserve the historical per-rule timing boundary: the
                            // ruleset-wide timer includes this final flush, but the
                            // individual rule report does not.
                            let search_and_apply_time = search_and_apply_timer.elapsed();
                            if action_buf.needs_flush {
                                action_buf.flush(&mut exec_state.to_execution_state());
                            }
                            search_and_apply_time
                        });

                        drop(binding_info);
                        drop(prepared_index);
                        drop(join_state);

                        let mut rule_report: RefMut<'_, Arc<str>, Vec<RuleReport>> =
                            dash_rule_reports.entry(desc).or_default();
                        rule_report.value_mut().push(RuleReport {
                            plan: report_plan,
                            search_and_apply_time,
                            num_matches: usize::MAX,
                        });
                    });
                }
            });
            rule_reports = dash_rule_reports
                .iter()
                .map(|entry| (entry.key().clone(), entry.value().clone()))
                .collect();
        } else {
            rule_reports = HashMap::default();
            // Serial plans share the worker's scratch and arena handle, as in
            // the original executor. Bindings and prepared index handles stay
            // plan-local; packed nodes already live for the entire ruleset.
            let join_state = JoinState::new(self, exec_state.seed(), trie_cache.clone(), &arena);
            // Just run all of the plans in order with a single in-place action
            // buffer.
            let mut action_buf = InPlaceActionBuffer {
                rule_set,
                match_counter: match_counter.as_ref(),
                batches: Default::default(),
            };
            for (plan, desc, symbol_map) in rule_set.plans.values() {
                let report_plan = match report_level {
                    ReportLevel::TimeOnly => None,
                    ReportLevel::WithPlan | ReportLevel::StageInfo => {
                        Some(plan.to_report(symbol_map))
                    }
                };

                let search_and_apply_timer = Instant::now();
                {
                    let mut binding_info = BindingInfo::default();
                    'eval: {
                        for (id, info) in plan.atoms().iter() {
                            let headers: SmallVec<[&JoinHeader; 2]> =
                                plan.header().iter().filter(|h| h.atom == id).collect();
                            match join_state.root_node(info.table, &headers) {
                                Some(node) => binding_info.insert_node(id, node),
                                None => break 'eval,
                            }
                        }
                        // See the parallel path above.
                        let prepared_index = PreparedPlanIndexes::new(self, plan);
                        match (plan, &prepared_index) {
                            (Plan::SinglePlan(plan), PreparedPlanIndexes::Single(prepared)) => {
                                join_state.run_join_stages(
                                    &plan.stages,
                                    prepared,
                                    &plan.atoms,
                                    plan.actions,
                                    &mut binding_info,
                                    &mut action_buf,
                                );
                            }
                            (
                                Plan::DecomposedPlan(plan),
                                PreparedPlanIndexes::Decomposed {
                                    blocks: prepared_blocks,
                                    result: prepared_result,
                                },
                            ) => {
                                let mut materializations =
                                    DenseIdMap::with_capacity(plan.stages.blocks.len());
                                for i in 0..plan.stages.blocks.len() {
                                    materializations
                                        .insert(MatId::from_usize(i), Default::default());
                                }
                                let mut materializer = InPlaceMaterializer {
                                    specs: &plan
                                        .stages
                                        .blocks
                                        .iter()
                                        .enumerate()
                                        .map(|(i, block)| (MatId::from_usize(i), block.1.clone()))
                                        .collect(),
                                    materializations,
                                    scratch_key: Default::default(),
                                    scratch_val: Default::default(),
                                };

                                for (mat_id, (stage_block, prepared_block)) in
                                    plan.stages.blocks.iter().zip(prepared_blocks).enumerate()
                                {
                                    let mat_id = MatId::from_usize(mat_id);
                                    join_state.run_join_stages(
                                        &stage_block.0,
                                        prepared_block,
                                        &plan.atoms,
                                        mat_id,
                                        &mut binding_info,
                                        &mut materializer,
                                    );
                                    if materializer.materializations[mat_id].is_empty() {
                                        break 'eval;
                                    }
                                    binding_info.materializations.insert(
                                        mat_id,
                                        Arc::new(
                                            materializer.materializations.take(mat_id).unwrap(),
                                        ),
                                    );
                                }
                                join_state.run_join_stages(
                                    &plan.result_block,
                                    prepared_result,
                                    &plan.atoms,
                                    plan.actions,
                                    &mut binding_info,
                                    &mut action_buf,
                                );
                            }
                            _ => unreachable!("prepared plan shape must match logical plan"),
                        }
                    }
                }
                let search_and_apply_time = search_and_apply_timer.elapsed();

                // TODO: unnecessary cloning in many cases
                let rule_report = rule_reports.entry(desc.clone()).or_default();
                rule_report.push(RuleReport {
                    plan: report_plan,
                    search_and_apply_time,
                    num_matches: usize::MAX,
                });
            }
            action_buf.flush(&mut exec_state.clone());
        }

        for (plan, desc, _symbol_map) in rule_set.plans.values() {
            let reports = rule_reports.get_mut(desc).unwrap();
            let i = reports
                .iter()
                // HACK: Since the order of visiting queries is fixed and # matches need to be obtained
                // seperately from rule execution, we first set all # matches to be usize::MAX and then fill
                // them in one by one.
                .position(|r| r.num_matches == usize::MAX)
                .unwrap();
            // NB: This requires each action ID correspond to only one query.
            // If an action is used by multiple queries, then we can't tell how many matches are
            // caused by individual queries.
            reports[i].num_matches = match_counter.read_matches(plan.actions());
        }
        // No query can use the shared tries after the execution scopes above
        // have joined. Release them before merging table updates so the two
        // allocation peaks do not overlap and no arena address outlives its
        // catalog index.
        drop(trie_cache);
        drop(arena);
        let search_and_apply_time = search_and_apply_timer.elapsed();

        let merge_timer = Instant::now();
        let changed = self.merge_all();
        let merge_time = merge_timer.elapsed();

        RuleSetReport {
            changed,
            rule_reports,
            search_and_apply_time,
            merge_time,
        }
    }
}

struct ActionState {
    n_runs: usize,
    len: usize,
    bindings: Bindings,
}

impl ActionState {
    fn new(batch_size: usize) -> Self {
        Self {
            n_runs: 0,
            len: 0,
            bindings: Bindings::new(batch_size),
        }
    }
}

/// Worker-local resources for joins in one ruleset run.
///
/// Serial plans and recursive calls to [`JoinState::run_plan`] reuse the frozen
/// database view, early-stop state, allocation handle, and scan/sort scratch.
/// Parallel tasks construct their own `JoinState`, sharing the database,
/// cross-plan root cache, and query arena while retaining independent handles
/// and scratch storage.
///
/// The current variable bindings and atom row subsets are deliberately not
/// stored here: they describe one recursive branch and live in `BindingInfo`.
/// Likewise, the logical stages and their current physical order are explicit
/// arguments to `run_plan`.
struct JoinState<'db, 'state, 'exec> {
    /// Database owning the frozen tables queried by this plan.
    db: &'db Database,
    /// Copyable query-side database view and shared early-stop flag.
    exec_state: ExecutionStateSeed<'db, 'state>,
    /// Cached thread-local pool for SortedOffsetVector allocations.
    /// Stored here to avoid a per-call `with_pool_set` TLS access in `get_index`.
    pool: Pool<SortedOffsetVector>,
    /// Cross-plan trie cache for the current `run_rule_set`, or `None` when
    /// nothing is reused across plans.
    trie_cache: Option<Arc<TrieCache>>,
    /// Run-scoped arena holding every packed trie node of this `run_rule_set`.
    arena: &'exec SharedArena,
    /// This worker's lazily initialized allocation handle into `arena`.
    handle: LazyArenaHandle<'exec>,
    /// Reused `(value, row)` workspace for constructing packed trie nodes.
    packed_scratch: RefCell<Vec<(Value, RowId)>>,
}

impl<'a, 'state, 'exec> JoinState<'a, 'state, 'exec> {
    fn new(
        db: &'a Database,
        exec_state: ExecutionStateSeed<'a, 'state>,
        trie_cache: Option<Arc<TrieCache>>,
        arena: &'exec SharedArena,
    ) -> Self {
        Self {
            db,
            exec_state,
            pool: with_pool_set(|ps| ps.get_pool()),
            trie_cache,
            arena,
            handle: LazyArenaHandle::new(arena),
            packed_scratch: RefCell::new(Vec::new()),
        }
    }

    /// Look up (or create) the root trie node for `atom` given all of its
    /// headers.
    ///
    /// An atom may carry more than one header (e.g. seminaive adds a timestamp
    /// constraint on top of the plan's original fast constraints); the root
    /// subset is the whole table intersected with every header subset. Returns
    /// `None` when that subset is empty.
    ///
    /// Roots whose signature is used by more than one plan (see
    /// [`TrieCache::shared`]) are shared through the cache; the rest are built
    /// fresh per plan so the pool can recycle them.
    fn root_node(&self, table_id: TableId, headers: &[&JoinHeader]) -> Option<Arc<OwnedAtomRows>> {
        let build = |shared| {
            let subset = self.build_root_subset(table_id, headers)?;
            let filtered_catalog = if !subset.is_dense() && subset.size() > SMALL_RESIDUAL {
                self.filtered_root_catalog(table_id, headers).map(Box::new)
            } else {
                None
            };
            let mut root = if shared {
                OwnedAtomRows::new_shared(subset)
            } else {
                OwnedAtomRows::new(subset)
            };
            root.filtered_catalog = filtered_catalog;
            Some(Arc::new(root))
        };
        // Fast path: when sharing is disabled this run (small database, or no
        // root reused across plans), skip the root-signature machinery entirely
        // and build a fresh per-plan root.
        let Some(trie_cache) = self.trie_cache.as_ref() else {
            return build(false);
        };
        // The base identity is the union of all fast constraints on this atom.
        let mut fast: SmallVec<[Constraint; 2]> = SmallVec::new();
        for h in headers {
            fast.extend(h.constraints.iter().cloned());
        }
        fast.sort_unstable();
        let sig = (table_id, fast);

        if !trie_cache.shared.contains(&sig) {
            // Not reused across plans: build a fresh, unshared root.
            return build(false);
        }

        let header = trie_cache.header_id(&sig.1);
        let key = (table_id, header);
        if let Some(node) = trie_cache.roots.get(&key) {
            return (!node.subset.is_empty()).then(|| node.clone());
        }
        let root = build(true)?;
        let node = match trie_cache.roots.entry(key) {
            Entry::Occupied(o) => o.get().clone(),
            Entry::Vacant(v) => {
                v.insert(root.clone());
                root
            }
        };
        (!node.subset.is_empty()).then_some(node)
    }

    /// The root subset for `table_id`: the whole table intersected with every
    /// header subset. Returns `None` if the result is empty.
    fn build_root_subset(&self, table_id: TableId, headers: &[&JoinHeader]) -> Option<Subset> {
        let mut subset = self.db.get_table(table_id).all();
        for h in headers {
            if h.subset.is_empty() {
                return None;
            }
            subset.intersect(h.subset.as_ref(), &self.pool);
            if subset.is_empty() {
                return None;
            }
        }
        Some(subset)
    }

    /// Choose the persistent index, if any, that serves a sparse root.
    ///
    /// Fast predicates on ordinary columns, such as `subsumed = false`, select
    /// a stable fraction of the table, so they form the catalog key and the
    /// index is refreshed incrementally as the table grows. Bounds on the sort
    /// column (the seminaive timestamp constraints) are never part of the key:
    /// they change every round, so keying on them would build an index per
    /// round that is never reused. They fold into one dense row range that
    /// clips each probe result instead, so every round of a rule reuses the
    /// same predicate index. Narrow ranges (at most half the table) skip the
    /// catalog and stay on the dynamic path, as dense roots do.
    fn filtered_root_catalog(
        &self,
        table_id: TableId,
        headers: &[&JoinHeader],
    ) -> Option<FilteredRootCatalog> {
        let info = &self.db.tables[table_id];
        let Subset::Dense(whole) = info.table.all() else {
            return None;
        };
        let mut range = whole;
        let mut constraints = SmallVec::<[Constraint; 2]>::new();
        for constraint in headers.iter().flat_map(|h| h.constraints.iter()) {
            if let Some(Subset::Dense(dense)) = info.table.fast_subset(constraint) {
                range.start = range.start.max(dense.start);
                range.end = range.end.min(dense.end).max(range.start);
                continue;
            }
            let cacheable = match constraint {
                Constraint::Eq { l_col, r_col } => columns_are_cacheable(info, &[*l_col, *r_col]),
                Constraint::EqConst { col, .. }
                | Constraint::LtConst { col, .. }
                | Constraint::GtConst { col, .. }
                | Constraint::LeConst { col, .. }
                | Constraint::GeConst { col, .. } => columns_are_cacheable(info, &[*col]),
            };
            if !cacheable {
                return None;
            }
            constraints.push(constraint.clone());
        }
        // Keep small timestamp deltas on the dynamic path, as for dense roots.
        if constraints.is_empty() || range.size() <= whole.size() / 2 {
            return None;
        }
        Some(FilteredRootCatalog {
            constraints: canonical_constraints(&constraints),
            intersect_outer: (range != whole).then_some(range),
        })
    }

    /// Build a packed index for one column of `subset` after applying the slow
    /// `constraints`. `shared` marks a node published to every plan of the run.
    ///
    /// `subset_may_contain_stale_rows` describes the source subset, not the
    /// resulting node. Physical root ranges, dense ranges, and persistent
    /// catalog groups can contain tombstoned row ids, whereas packed child
    /// subsets and filtered residuals already contain only live rows. When
    /// constraints require materializing a filtered subset, potentially stale
    /// inputs are refined to live rows first. With no constraints, the table
    /// scan used by `TrieNode::build_from_subset` already skips stale rows.
    #[allow(clippy::too_many_arguments)]
    fn build_packed_node(
        &self,
        table: WrappedTableRef<'_>,
        subset: SubsetRef<'_>,
        subset_may_contain_stale_rows: bool,
        constraints: &[Constraint],
        column: ColumnId,
        child_shape: ChildShape,
        shared: bool,
    ) -> &'exec TrieNode<'exec> {
        if constraints.is_empty() {
            // Table scans already omit stale SortedWritesTable rows, so a
            // separate live-subset pass would only scan the same root twice.
            return TrieNode::build_from_subset(
                self.handle.get(),
                table,
                subset,
                column,
                child_shape,
                shared,
                &mut self.packed_scratch.borrow_mut(),
            );
        }
        let mut filtered = subset.to_owned(&self.pool);
        if subset_may_contain_stale_rows && table.has_stale_rows() {
            filtered = table.refine_live(filtered);
        }
        filtered = table.refine(filtered, constraints);
        TrieNode::build_from_subset(
            self.handle.get(),
            table,
            filtered.as_ref(),
            column,
            child_shape,
            shared,
            &mut self.packed_scratch.borrow_mut(),
        )
    }

    /// `shared_child_shape` is the table's child storage for shared nodes
    /// (see `TableInfo::shared_child_shape`).
    #[allow(clippy::too_many_arguments)]
    fn packed_index_for_rows<'rows>(
        &self,
        rows: &AtomRows<'rows, 'exec>,
        table: WrappedTableRef<'_>,
        constraints: &[Constraint],
        column: ColumnId,
        child_shape: ChildShape,
        shared_child_shape: ChildShape,
        prepared: PreparedIndexRef<'rows>,
    ) -> &'exec TrieNode<'exec>
    where
        'exec: 'rows,
    {
        // Below a shared node or continuation cache, the child is published
        // under this access's table-wide family with the table's shared shape, so every
        // plan reaching these rows finds the same node. Otherwise the child is
        // plan-local, keyed by access id with the plan's own tail shape.
        let shared_child = |shared: bool| {
            if shared {
                (prepared.families[0].index(), shared_child_shape)
            } else {
                (prepared.access.index(), child_shape)
            }
        };
        match rows.kind() {
            AtomRowsKind::Owned(root) if !root.is_plan_root() => self.build_packed_node(
                table,
                root.subset.as_ref(),
                false,
                constraints,
                column,
                child_shape,
                false,
            ),
            AtomRowsKind::Owned(root) => {
                let shared = root.is_shared();
                let child_shape = if shared {
                    shared_child_shape
                } else {
                    child_shape
                };
                let address = prepared.packed_root(|| {
                    let build = || {
                        self.build_packed_node(
                            table,
                            root.subset.as_ref(),
                            true,
                            constraints,
                            column,
                            child_shape,
                            shared,
                        ) as *const TrieNode<'exec> as usize
                    };
                    if shared {
                        let ChildShape::Dynamic { families } = shared_child_shape else {
                            unreachable!("an indexed shared root has successor families")
                        };
                        *root
                            .packed_root_slot(prepared.families[0], families)
                            .unwrap()
                            .get_or_init(build)
                    } else {
                        build()
                    }
                });
                // SAFETY: the slot is plan-execution scoped and can only be
                // initialized with a node from the run's SharedArena.
                let node = unsafe { &*(address as *const TrieNode<'exec>) };
                assert_eq!(node.child_shape(), child_shape);
                node
            }
            AtomRowsKind::Catalog {
                subset,
                continuation,
            } => {
                let continuation = continuation
                    .expect("catalog rows needed a continuation slot for a later atom probe");
                let shared = continuation.cache.is_shared();
                let (family, child_shape) = shared_child(shared);
                let slot = continuation.cache.slot(continuation.position, family);
                let address = *slot.get_or_init(|| {
                    self.build_packed_node(
                        table,
                        *subset,
                        true,
                        constraints,
                        column,
                        child_shape,
                        shared,
                    ) as *const TrieNode<'exec> as usize
                });
                // SAFETY: root continuation slots only publish nodes from the
                // run's SharedArena.
                let node = unsafe { &*(address as *const TrieNode<'exec>) };
                assert_eq!(node.child_shape(), child_shape);
                node
            }
            AtomRowsKind::Packed(cursor) => {
                let shared = cursor.node().is_shared();
                let (family, child_shape) = shared_child(shared);
                cursor.child_index_with(self.handle.get(), family, child_shape, || {
                    self.build_packed_node(
                        table,
                        cursor.subset(),
                        false,
                        constraints,
                        column,
                        child_shape,
                        shared,
                    )
                })
            }
            AtomRowsKind::Inline(..) => {
                unreachable!("inline residuals must use a stack-owned probe")
            }
            AtomRowsKind::Dense(range) => self.build_packed_node(
                table,
                SubsetRef::Dense(*range),
                true,
                constraints,
                column,
                child_shape,
                false,
            ),
        }
    }

    fn get_index<'ctx, 'rows>(
        &'ctx self,
        atoms: &Arc<DenseIdMap<AtomId, Atom>>,
        binding_info: &mut BindingInfo<'rows, 'exec>,
        request: ProbeRequest<'ctx, 'rows>,
    ) -> Prober<'ctx, 'rows, 'exec>
    where
        'exec: 'rows,
    {
        let ProbeRequest {
            atom,
            columns: cols,
            constraints,
            keep_rows,
            terminal_child_shape,
            prepared,
        } = request;
        assert!(
            !cols.is_empty(),
            "a join index must project at least one column"
        );
        let source = binding_info.subsets.unwrap_val(atom);

        let table_id = atoms[atom].table;
        let info = &self.db.tables[table_id];
        // Match the original executor's ordering: residual probes do not
        // consult table-wide catalog metadata or obtain the whole-table range.
        // A tiny source is cheaper to index on the stack than as a packed
        // node, unless it has a publication slot: the same packed cursor or
        // continuation key is typically probed many times per run, so the
        // packed node built once is reused from the slot.
        let has_slot = matches!(
            source.kind(),
            AtomRowsKind::Packed(_)
                | AtomRowsKind::Catalog {
                    continuation: Some(_),
                    ..
                }
        );
        if cols.len() == 1 && source.size() <= SMALL_RESIDUAL && !has_slot {
            let ix = ProbeIndex::SmallColumn(SmallColumnIndex::new(
                info.table.as_ref(),
                source.subset(),
                constraints,
                cols[0],
            ));
            return Prober {
                source,
                ix,
                keep_rows,
            };
        }
        if let AtomRowsKind::Inline(rows) = source.kind() {
            let ix = ProbeIndex::SmallExact(SmallExactProbe::new(
                info.table.as_ref(),
                *rows,
                cols,
                constraints,
            ));
            return Prober {
                source,
                ix,
                keep_rows,
            };
        }
        let shared_child_shape = info.shared_child_shape();
        // Dense roots use the whole-table catalog; sparse roots can use a
        // catalog restricted to their fast predicates. Residual packed
        // cursors already select their continuation index, so do not repeat
        // whole-table metadata work for them (including tiny cached groups).
        let catalog = match source.kind() {
            AtomRowsKind::Owned(root)
                if (constraints.is_empty() || !root.is_shared())
                    && columns_are_cacheable(info, &cols) =>
            {
                if let Subset::Dense(range) = &root.subset {
                    let whole_table = info.table.all();
                    (whole_table.size() / 2 < source.size()).then(|| {
                        let needs_intersect = !(whole_table.is_dense()
                            && root.subset.bounds() == whole_table.bounds());
                        (&[][..], needs_intersect.then_some(*range))
                    })
                } else {
                    root.filtered_catalog
                        .as_ref()
                        .map(|catalog| (catalog.constraints.as_slice(), catalog.intersect_outer))
                }
            }
            _ => None,
        };

        let ix = if let Some((fast_constraints, intersect_outer)) = catalog {
            // Below a shared root, the catalog key positions identify the same
            // rows for every plan, so the continuation cache is shared too. A
            // terminal probe never continues, so it skips the lookup.
            let shared_continuations = match source.kind() {
                AtomRowsKind::Owned(root)
                    if terminal_child_shape != ChildShape::Leaf && self.trie_cache.is_some() =>
                {
                    prepared.shared_catalog_continuations(root, &cols)
                }
                _ => None,
            };
            let (continuations, continuation_shape) = if terminal_child_shape == ChildShape::Leaf {
                (None, ChildShape::Leaf)
            } else {
                match shared_continuations {
                    Some(continuations) => (Some(continuations), shared_child_shape),
                    None => (Some(prepared.local_continuations()), terminal_child_shape),
                }
            };
            let filter = CatalogFilter {
                table: info.table.as_ref(),
                constraints,
                check_live: info.table.has_stale_rows(),
            };
            if cols.len() == 1 {
                let index = prepared.column_index(info, cols[0], fast_constraints);
                if let Some(continuations) = continuations {
                    continuations.prepare(continuation_shape, index.shard_count(), |shard| {
                        index.shard_len(shard)
                    });
                }
                ProbeIndex::CachedColumn {
                    intersect_outer,
                    table: index,
                    continuations,
                    child_shape: terminal_child_shape,
                    filter,
                }
            } else {
                let index = prepared.tuple_index(info, cols.as_slice(), fast_constraints);
                if let Some(continuations) = continuations {
                    continuations.prepare(continuation_shape, index.shard_count(), |shard| {
                        index.shard_len(shard)
                    });
                }
                ProbeIndex::CachedTuple {
                    intersect_outer,
                    table: index,
                    continuations,
                    child_shape: terminal_child_shape,
                    filter,
                }
            }
        } else {
            let first_child_shape = if cols.len() > 1 {
                ChildShape::Direct
            } else {
                terminal_child_shape
            };
            let first = self.packed_index_for_rows(
                &source,
                info.table.as_ref(),
                constraints,
                cols[0],
                first_child_shape,
                shared_child_shape,
                prepared,
            );
            if cols.len() == 1 {
                ProbeIndex::PackedColumn(first)
            } else {
                let descent = if first.is_shared() {
                    Descent::Shared {
                        child_shape: shared_child_shape,
                        families: prepared.families,
                    }
                } else {
                    Descent::Local {
                        terminal_child_shape,
                    }
                };
                ProbeIndex::Packed(PackedProbe {
                    first,
                    columns: cols,
                    table: info.table.as_ref(),
                    handle: &self.handle,
                    scratch: &self.packed_scratch,
                    descent,
                })
            }
        };
        Prober {
            source,
            ix,
            keep_rows,
        }
    }

    /// Describe an eligible scalar index that could drive a top-level
    /// generic-join intersection.
    ///
    /// This mirrors leader selection and child-index shape in
    /// [`Self::run_plan`]. Probers move trie nodes out of `binding_info`, so
    /// restore every node before returning. Persistent catalog indexes use
    /// their physical hash shards, including when a dense timestamp range is
    /// intersected at probe time. Packed filtered roots use
    /// disjoint ordinal ranges of the already-built scalar index, avoiding a
    /// scan-and-project handoff copy. Tiny leaders stay on the existing path.
    #[allow(clippy::too_many_arguments)]
    fn top_index_partitions<'rows, M: StageMask>(
        &self,
        stages: &JoinStages,
        stage_index: usize,
        prepared: &'rows PreparedJoinIndexes,
        atoms: &Arc<DenseIdMap<AtomId, Atom>>,
        order: &InstrOrder,
        binding_info: &mut BindingInfo<'rows, 'exec>,
        workers: usize,
    ) -> Option<Vec<TopLevelPartition>>
    where
        'exec: 'rows,
    {
        let JoinStage::Intersect { scans, .. } = &stages.instrs[stage_index] else {
            return None;
        };
        if scans.is_empty()
            || workers <= 1
            || estimate_size(&stages.instrs[stage_index], binding_info)
                < MIN_TOP_INDEX_KEYS_PER_WORKER.saturating_mul(workers)
        {
            return None;
        }
        let stage_prepared = prepared.stage(stage_index);
        debug_assert_eq!(scans.len(), stage_prepared.len());
        let remaining_after_current = prepared
            .all_stage_mask::<M>()
            .map(|remaining| remaining & !M::stage_bit(stage_index));

        let mut leader = 0;
        let mut leader_size = usize::MAX;
        let mut probers = Vec::with_capacity(scans.len());
        for (i, (scan, prepared_slot)) in scans.iter().zip(stage_prepared).enumerate() {
            let tail = atom_tail_use(
                scan.atom,
                &stages.instrs,
                prepared,
                remaining_after_current,
                order,
                1,
            );
            let prober = self.get_index(
                atoms,
                binding_info,
                ProbeRequest::column(
                    scan,
                    false,
                    tail.child_shape,
                    prepared.resolve(prepared_slot),
                ),
            );
            let size = prober.len();
            if size < leader_size {
                leader = i;
                leader_size = size;
            }
            probers.push(prober);
        }
        let partitions = if let Some(shard_count) = probers[leader].shard_count() {
            let shards = (0..shard_count)
                .filter_map(|shard| {
                    let scan_size = probers[leader].shard_len(shard).unwrap_or(0);
                    (scan_size != 0).then_some(TopLevelPartition::IndexShard { shard, scan_size })
                })
                .collect::<Vec<_>>();
            top_index_shape_is_eligible(
                workers,
                leader_size,
                shards.len(),
                MIN_TOP_INDEX_KEYS_PER_WORKER,
            )
            .then_some(shards)
        } else {
            top_index_range_partitions(leader_size, workers, MIN_TOP_INDEX_KEYS_PER_WORKER)
        };
        for (scan, prober) in scans.iter().zip(probers) {
            binding_info.move_back(scan.atom, prober);
        }
        partitions
    }

    /// Return coarse partitions for the stage already sorted to the top of the
    /// join. Cached scalar intersections use physical index shards, while
    /// fused intersections use ordinal ranges of their cover subset. Later
    /// stages are deliberately not promoted.
    fn select_top_partitions<'rows, M: StageMask>(
        &self,
        stages: &JoinStages,
        prepared: &'rows PreparedJoinIndexes,
        atoms: &Arc<DenseIdMap<AtomId, Atom>>,
        order: &InstrOrder,
        binding_info: &mut BindingInfo<'rows, 'exec>,
    ) -> Option<Vec<TopLevelPartition>>
    where
        'exec: 'rows,
    {
        if order.len() == 0 {
            return None;
        }

        let stage_index = order.get(0);
        let workers = crate::parallel::current_num_threads();
        let stage = &stages.instrs[stage_index];
        match stage {
            JoinStage::Intersect { .. } => self.top_index_partitions::<M>(
                stages,
                stage_index,
                prepared,
                atoms,
                order,
                binding_info,
                workers,
            ),
            JoinStage::FusedIntersect { cover, .. } => top_cover_partitions(
                binding_info.subsets[cover.to_index.atom].size(),
                workers,
                MIN_TOP_COVER_ROWS_PER_PARTITION,
            ),
            JoinStage::FusedIntersectMat { .. } => None,
        }
    }

    /// Runs the free join plan, starting with the header.
    ///
    /// A bit about the `instr_order` parameter: This defines the order in which the [`JoinStage`]
    /// instructions will run. We want to support cached [`SinglePlan`]s that may be based on stale
    /// ordering information. `instr_order` allows us to specify a new ordering of the instructions
    /// without mutating the plan itself: `run_plan` simply executes
    /// `plan.stages.instrs[instr_order[i]]` at stage `i`.
    ///
    /// This provides execution-local dynamic variable ordering while leaving
    /// the cached plan immutable.
    ///
    /// The [`StageMask`] width is chosen here, once per plan.
    fn run_join_stages<
        'plan,
        'rows,
        'scope,
        A: NumericId + 'scope,
        BUF: ActionBuffer<'scope, 'exec, A>,
    >(
        &self,
        stages: &'plan JoinStages,
        prepared: &'rows PreparedJoinIndexes,
        atoms: &'plan Arc<DenseIdMap<AtomId, Atom>>,
        action: A,
        binding_info: &mut BindingInfo<'rows, 'exec>,
        action_buf: &mut BUF,
    ) where
        'a: 'scope,
        'state: 'scope,
        'exec: 'rows,
        'rows: 'scope,
        'plan: 'scope,
    {
        if prepared.uses_wide_stage_mask() {
            self.run_join_stages_with::<_, _, u128>(
                stages,
                prepared,
                atoms,
                action,
                binding_info,
                action_buf,
            )
        } else {
            self.run_join_stages_with::<_, _, u64>(
                stages,
                prepared,
                atoms,
                action,
                binding_info,
                action_buf,
            )
        }
    }

    fn run_join_stages_with<
        'plan,
        'rows,
        'scope,
        A: NumericId + 'scope,
        BUF: ActionBuffer<'scope, 'exec, A>,
        M: StageMask,
    >(
        &self,
        stages: &'plan JoinStages,
        prepared: &'rows PreparedJoinIndexes,
        atoms: &'plan Arc<DenseIdMap<AtomId, Atom>>,
        action: A,
        binding_info: &mut BindingInfo<'rows, 'exec>,
        action_buf: &mut BUF,
    ) where
        'a: 'scope,
        'state: 'scope,
        'exec: 'rows,
        'rows: 'scope,
        'plan: 'scope,
    {
        if log::log_enabled!(log::Level::Trace) {
            log::trace!("Starting running query stages:\n{stages:#?}");
        }
        for (_, node) in binding_info.subsets.iter() {
            if node.is_empty() {
                return;
            }
        }
        let mut order = InstrOrder::from_iter(0..stages.instrs.len());
        let mut leaf_scans: LeafScans = smallvec::smallvec![false; stages.instrs.len()];
        select_next_stage(&mut order, &mut leaf_scans, 0, &stages.instrs, binding_info);
        let all_stages = prepared.all_stage_mask::<M>();
        debug_assert!(
            all_stages.is_some()
                || (prepared.tail_masks::<u64>().is_none()
                    && prepared.tail_masks::<u128>().is_none()),
            "the join must run at the width its tail masks were prepared at"
        );

        // Schedule each coarse top partition as a global job and run its
        // complete subtree inline: `recur_global_serial` supplies a serial
        // buffer whose recursive work stays inline. Cached scalar indexes
        // provide physical hash shards; filtered scalar indexes and fused
        // covers use borrowed ordinal ranges, avoiding row-ID copies. Buffers
        // that cannot construct an independent partition decline this path.
        if !stages.instrs.is_empty()
            && action_buf.supports_global_partition()
            && let Some(partitions) =
                self.select_top_partitions::<M>(stages, prepared, atoms, &order, binding_info)
        {
            log::debug!(
                "free join action={} stages={} root_rows={} top_partitions={}",
                action.index(),
                order.len(),
                estimate_size(&stages.instrs[order.get(0)], binding_info),
                partitions.len(),
            );
            let mut updates = FrameUpdates::default();
            for partition in partitions {
                let db = self.db;
                let exec_state_for_factory = self.exec_state;
                let exec_state_for_work = self.exec_state;
                let trie_cache = self.trie_cache.clone();
                let arena = self.arena;
                action_buf.recur_global_serial(
                    BorrowedLocalState {
                        binding_info,
                        instr_order: &mut order,
                        leaf_scans: &mut leaf_scans,
                        updates: &mut updates,
                    },
                    SubsetClonePlan {
                        stages: &stages.instrs,
                        resume_pos: 0,
                    },
                    move || exec_state_for_factory.to_execution_state(),
                    move |BorrowedLocalState {
                              binding_info,
                              instr_order,
                              leaf_scans,
                              ..
                          },
                          buf| {
                        let join_state: JoinState<'a, 'state, 'exec> =
                            JoinState::new(db, exec_state_for_work, trie_cache, arena);
                        join_state.run_plan(
                            stages,
                            prepared,
                            atoms,
                            action,
                            instr_order,
                            leaf_scans,
                            0,
                            Some(partition),
                            all_stages,
                            binding_info,
                            buf,
                        );
                    },
                );
            }
            return;
        }
        log::debug!(
            "free join action={} stages={} root_rows={} top_partitions=0",
            action.index(),
            order.len(),
            if order.len() == 0 {
                0
            } else {
                estimate_size(&stages.instrs[order.get(0)], binding_info)
            },
        );
        self.run_plan(
            stages,
            prepared,
            atoms,
            action,
            &mut order,
            &mut leaf_scans,
            0,
            None,
            all_stages,
            binding_info,
            action_buf,
        );
    }

    /// Recursively execute the remaining stages of a free-join plan.
    ///
    /// The `JoinState` supplies the frozen database view, query arena, caches,
    /// and early-stop flag. The parameters describe the plan and the current
    /// recursive branch:
    ///
    /// - `stages` is the immutable logical join program being executed.
    /// - `prepared` contains execution-local cache slots and liveness metadata
    ///   aligned with the logical stages.
    /// - `atoms` maps the atom ids referenced by the stages to their tables and
    ///   column metadata.
    /// - `action` identifies the rule action to run for each complete binding.
    /// - `instr_order` maps each physical execution position to a logical stage;
    ///   dynamic ordering may reorder its unexecuted suffix.
    /// - `leaf_scans` is aligned with physical execution positions and records
    ///   which stages may produce factorized leaf bindings. It is updated when
    ///   `instr_order` changes.
    /// - `cur` is the physical position to execute next. Reaching the end sends
    ///   the completed binding to `action_buf`.
    /// - `top_partition` optionally restricts the first intersection or fused
    ///   cover scan to a disjoint shard or ordinal range. Recursive calls clear
    ///   it; the action buffer determines whether later work can run in parallel.
    /// - `remaining_stages` is a bit set of logical stages in the unexecuted
    ///   suffix. It enables constant-time child-shape and value-liveness checks;
    ///   plans with more than `M::BITS` stages use `None` and scan the suffix
    ///   instead.
    /// - `binding_info` owns the partial scalar and factorized bindings, current
    ///   row subsets for each atom, and branch-local materializations.
    /// - `action_buf` receives complete bindings and controls whether recursive
    ///   work is run inline or divided into parallel morsels.
    #[allow(clippy::too_many_arguments)]
    fn run_plan<
        'plan,
        'rows,
        'scope,
        A: NumericId + 'scope,
        BUF: ActionBuffer<'scope, 'exec, A>,
        M: StageMask,
    >(
        &self,
        stages: &'plan JoinStages,
        prepared: &'rows PreparedJoinIndexes,
        atoms: &'plan Arc<DenseIdMap<AtomId, Atom>>,
        action: A,
        instr_order: &mut InstrOrder,
        leaf_scans: &mut LeafScans,
        cur: usize,
        top_partition: Option<TopLevelPartition>,
        remaining_stages: Option<M>,
        binding_info: &mut BindingInfo<'rows, 'exec>,
        action_buf: &mut BUF,
    ) where
        'a: 'scope,
        'state: 'scope,
        'exec: 'rows,
        'rows: 'scope,
        'plan: 'scope,
    {
        if self.exec_state.should_stop() {
            return;
        }

        #[cfg(debug_assertions)]
        if let Some(remaining_stages) = remaining_stages {
            debug_assert_eq!(
                remaining_stages,
                super::join_tail::suffix_stage_mask::<M>(instr_order, cur),
                "the remaining-stage mask must describe the current physical suffix"
            );
        }

        if cur >= instr_order.len() {
            action_buf.push_bindings_factorized(
                action,
                &mut binding_info.bindings,
                &binding_info.binding_sets,
                &self.exec_state,
            );
            return;
        }
        let mut cur_size = top_partition.map_or_else(
            || estimate_size(&stages.instrs[instr_order.get(cur)], binding_info),
            TopLevelPartition::scan_size,
        );
        let mut chunk_size = action_buf.morsel_size(cur, instr_order.len());
        if action_buf.supports_parallel_drain() {
            // Even root morsels must accumulate enough successful frames to
            // amortize a handoff into a wide join tail.
            chunk_size = chunk_size.max(free_join_fork_min_frames());
        }
        // For very small residuals, keep the existing schedule instead of
        // paying for another candidate scan.
        if cur_size > 1
            && cur > 0
            && cur < instr_order.len() - 1
            && !is_reorder_barrier(&stages.instrs[instr_order.get(cur)])
            && !is_reorder_barrier(&stages.instrs[instr_order.get(cur + 1)])
        {
            // A barrier or the sole stage before one has no alternative.
            // Leaving its order unchanged also preserves the leaf flags.
            // Select only the next stage from fresh residual sizes.
            // Leave later choices until their inputs exist.
            // Keep cur=0 fixed: top-level partitions describe that first
            // stage's scan, so changing it would invalidate their boundaries.
            // Packed child families support each new successor choice.
            select_next_stage(instr_order, leaf_scans, cur, &stages.instrs, binding_info);
            cur_size = estimate_size(&stages.instrs[instr_order.get(cur)], binding_info);
        }

        let stage_index = instr_order.get(cur);
        let stage = &stages.instrs[stage_index];
        let prepared_indexes = prepared.stage(stage_index);
        let remaining_after_current = remaining_stages.map(|remaining| {
            let stage_bit = M::stage_bit(stage_index);
            debug_assert_ne!(
                remaining & stage_bit,
                M::EMPTY,
                "the current stage must still be present in the remaining-stage mask"
            );
            remaining & !stage_bit
        });

        macro_rules! drain_updates_parallel {
            ($updates:expr) => {{
                if self.exec_state.should_stop() {
                    return;
                }
                let db = self.db;
                let exec_state_for_factory = self.exec_state;
                let exec_state_for_work = self.exec_state;
                let trie_cache = self.trie_cache.clone();
                let arena = self.arena;
                action_buf.recur(
                    BorrowedLocalState {
                        binding_info,
                        instr_order,
                        leaf_scans,
                        updates: &mut $updates,
                    },
                    SubsetClonePlan {
                        stages: &stages.instrs,
                        resume_pos: cur + 1,
                    },
                    move || exec_state_for_factory.to_execution_state(),
                    move |BorrowedLocalState {
                              binding_info,
                              instr_order,
                              leaf_scans,
                              updates,
                          },
                          buf| {
                        let join_state: JoinState<'a, 'state, 'exec> =
                            JoinState::new(db, exec_state_for_work, trie_cache, arena);
                        updates.drain(|update| match update {
                            UpdateInstr::PushBinding(var, val) => {
                                binding_info.bindings.insert(var, val);
                            }
                            UpdateInstr::RefineAtom(atom, subset) => {
                                binding_info.insert_node(atom, subset);
                            }
                            UpdateInstr::RefineAtomDense(atom, range) => {
                                binding_info.insert_subset(atom, Subset::Dense(range));
                            }
                            UpdateInstr::EndFrame => {
                                join_state.run_plan(
                                    stages,
                                    prepared,
                                    atoms,
                                    action,
                                    instr_order,
                                    leaf_scans,
                                    cur + 1,
                                    None,
                                    remaining_after_current,
                                    binding_info,
                                    buf,
                                );
                            }
                        })
                    },
                );
                $updates.clear();
            }};
        }
        // Helper macros (not their own methods to appease the borrow checker).
        macro_rules! drain_updates_body {
            ($updates:expr) => {{
                if $updates.frames() == 0 {
                    $updates.clear();
                } else if self.exec_state.should_stop() {
                    return;
                } else if action_buf.supports_parallel_drain()
                    // Reject serial buffers first so coarse partition jobs avoid
                    // policy lookups as well as live-state cloning.
                    && free_join_can_fork(cur, instr_order.len(), cur_size, $updates.frames())
                    && action_buf.has_available_parallelism()
                {
                    drain_updates_parallel!($updates)
                } else {
                    $updates.drain(|update| match update {
                        UpdateInstr::PushBinding(var, val) => {
                            binding_info.bindings.insert(var, val);
                        }
                        UpdateInstr::RefineAtom(atom, subset) => {
                            binding_info.insert_node(atom, subset);
                        }
                        UpdateInstr::RefineAtomDense(atom, range) => {
                            binding_info.insert_subset(atom, Subset::Dense(range));
                        }
                        UpdateInstr::EndFrame => {
                            // Inline leaf-level: if cur+1 is the leaf (no more
                            // join stages), call push_bindings directly without
                            // a recursive run_plan call, avoiding function call
                            // overhead + an extra should_stop() check.
                            if cur + 1 >= instr_order.len() {
                                action_buf.push_bindings_factorized(
                                    action,
                                    &mut binding_info.bindings,
                                    &binding_info.binding_sets,
                                    &self.exec_state,
                                );
                            } else {
                                self.run_plan(
                                    stages,
                                    prepared,
                                    atoms,
                                    action,
                                    instr_order,
                                    leaf_scans,
                                    cur + 1,
                                    None,
                                    remaining_after_current,
                                    binding_info,
                                    action_buf,
                                );
                            }
                        }
                    })
                }
            }};
        }
        macro_rules! drain_updates {
            ($updates:expr) => {{
                drain_updates_body!($updates);
            }};
            ($updates:expr, false) => {{
                drain_updates_body!($updates);
            }};
        }

        // A leaf group has already supplied its bindings and can advance
        // directly. Keep early returns inside the closure so
        // the caller always restores its cover and factorized binding stack.
        macro_rules! advance_leaf {
            () => {{
                (|| {
                    if self.exec_state.should_stop() {
                        return;
                    }
                    if cur + 1 >= instr_order.len() {
                        action_buf.push_bindings_factorized(
                            action,
                            &mut binding_info.bindings,
                            &binding_info.binding_sets,
                            &self.exec_state,
                        );
                    } else {
                        self.run_plan(
                            stages,
                            prepared,
                            atoms,
                            action,
                            instr_order,
                            leaf_scans,
                            cur + 1,
                            None,
                            remaining_after_current,
                            binding_info,
                            action_buf,
                        );
                    }
                })();
            }};
        }

        // A singleton has no Cartesian product to defer. Store its values
        // directly to avoid an Arc and later expansion. Multirow groups
        // retain factorized execution.
        macro_rules! bind_leaf_rows {
            ($rows:expr, $bind:expr) => {{
                let singleton = $rows.len() == 1;
                if singleton {
                    let (_, row) = $rows.iter().next().unwrap();
                    for ((_, var), value) in $bind.iter().zip(row) {
                        binding_info.bindings.insert(*var, *value);
                    }
                } else {
                    let vars = $bind.iter().map(|(_, var)| *var).collect();
                    binding_info.binding_sets.push((vars, Arc::new($rows)));
                }
                advance_leaf!();
                if !singleton {
                    binding_info.binding_sets.pop();
                }
            }};
        }

        // A sharded top-level job enumerates only its assigned physical index
        // shard. Every recursive call clears `top_partition`, so this macro is
        // used only by the leading prober of the initial `Intersect` stage.
        macro_rules! for_each_leader {
            ($prober:expr, $callback:expr) => {
                match top_partition {
                    Some(TopLevelPartition::IndexShard { shard, .. }) => {
                        $prober.for_each_shard(shard, $callback)
                    }
                    Some(TopLevelPartition::IndexRange {
                        start, scan_size, ..
                    }) => $prober.for_each_range(start, scan_size, $callback),
                    None => $prober.for_each($callback),
                    Some(TopLevelPartition::CoverRange { .. }) => {
                        unreachable!("a cover range can only drive a fused intersection")
                    }
                }
            };
        }

        debug_assert_eq!(
            prepared_indexes.len(),
            match stage {
                JoinStage::Intersect { scans, .. } => scans.len(),
                JoinStage::FusedIntersect { to_intersect, .. }
                | JoinStage::FusedIntersectMat { to_intersect, .. } => to_intersect.len(),
            }
        );
        match stage {
            JoinStage::Intersect { var, scans } => match scans.as_slice() {
                [] => {}
                [a] => {
                    if binding_info.has_empty_subset(a.atom) {
                        return;
                    }
                    let tail = atom_tail_use(
                        a.atom,
                        &stages.instrs,
                        prepared,
                        remaining_after_current,
                        instr_order,
                        cur + 1,
                    );
                    let prober = self.get_index(
                        atoms,
                        binding_info,
                        ProbeRequest::column(
                            a,
                            tail.keep_rows,
                            tail.child_shape,
                            prepared.resolve(&prepared_indexes[0]),
                        ),
                    );
                    let mut updates = binding_info.take_frame_updates();
                    for_each_leader!(prober, |val, x| {
                        updates.push_binding(*var, val[0]);
                        x.refine(a.atom, &mut updates);
                        updates.finish_frame();
                        if updates.frames() >= chunk_size {
                            drain_updates!(updates);
                        }
                    });
                    drain_updates!(updates);
                    binding_info.recycle_frame_updates(updates);
                    binding_info.move_back(a.atom, prober);
                }
                [a, b] => {
                    let a_tail = atom_tail_use(
                        a.atom,
                        &stages.instrs,
                        prepared,
                        remaining_after_current,
                        instr_order,
                        cur + 1,
                    );
                    let a_prober = self.get_index(
                        atoms,
                        binding_info,
                        ProbeRequest::column(
                            a,
                            a_tail.keep_rows,
                            a_tail.child_shape,
                            prepared.resolve(&prepared_indexes[0]),
                        ),
                    );
                    let b_tail = atom_tail_use(
                        b.atom,
                        &stages.instrs,
                        prepared,
                        remaining_after_current,
                        instr_order,
                        cur + 1,
                    );
                    let b_prober = self.get_index(
                        atoms,
                        binding_info,
                        ProbeRequest::column(
                            b,
                            b_tail.keep_rows,
                            b_tail.child_shape,
                            prepared.resolve(&prepared_indexes[1]),
                        ),
                    );

                    let ((smaller, smaller_scan), (larger, larger_scan)) =
                        if a_prober.len() <= b_prober.len() {
                            ((&a_prober, a), (&b_prober, b))
                        } else {
                            ((&b_prober, b), (&a_prober, a))
                        };

                    let mut updates = binding_info.take_frame_updates();
                    if let (Some(smaller_keys), Some(larger_keys)) =
                        (smaller.sorted_scalar_probe(), larger.sorted_scalar_probe())
                    {
                        // Both sides expose sorted scalar arrays. Leapfrog through the larger
                        // side directly, preserving the selected leader and its top-level ordinal
                        // partition. Successful ordinals reconstruct the same ProbeMatch as a
                        // scalar lookup, including row-carrying continuations needed by the tail.
                        let leader_range = match top_partition {
                            Some(TopLevelPartition::IndexRange {
                                start, scan_size, ..
                            }) => start..start + scan_size,
                            None => 0..smaller_keys.len(),
                            Some(TopLevelPartition::IndexShard { .. }) => {
                                unreachable!("a sorted scalar leader is never hash-sharded")
                            }
                            Some(TopLevelPartition::CoverRange { .. }) => {
                                unreachable!("a cover range cannot drive an intersection")
                            }
                        };
                        debug_assert!(leader_range.end <= smaller_keys.len());
                        let both_tiny = matches!(smaller_keys, SortedScalarProbe::Small(..))
                            && matches!(larger_keys, SortedScalarProbe::Small(..));
                        let comparable_sizes =
                            larger_keys.len() <= leader_range.len().saturating_mul(4);
                        if both_tiny || comparable_sizes {
                            // A plain two-finger merge is cheaper for tiny recursive residuals
                            // and similarly sized packed arrays, where a linear pass has better
                            // locality than setting up galloping bounds for every key.
                            let mut leader_index = leader_range.start;
                            let mut target_index = 0;
                            if leader_index != 0 && leader_index < leader_range.end {
                                let first_key = smaller_keys.value_at(leader_index);
                                seek_sorted_key(
                                    first_key,
                                    larger_keys.len(),
                                    &mut target_index,
                                    |key_index| larger_keys.value_at(key_index),
                                );
                            }
                            while leader_index < leader_range.end
                                && target_index < larger_keys.len()
                            {
                                let leader_key = smaller_keys.value_at(leader_index);
                                let target_key = larger_keys.value_at(target_index);
                                match leader_key.cmp(&target_key) {
                                    cmp::Ordering::Less => leader_index += 1,
                                    cmp::Ordering::Greater => target_index += 1,
                                    cmp::Ordering::Equal => {
                                        updates.push_binding(*var, leader_key);
                                        smaller
                                            .sorted_match_at(leader_index)
                                            .refine(smaller_scan.atom, &mut updates);
                                        larger
                                            .sorted_match_at(target_index)
                                            .refine(larger_scan.atom, &mut updates);
                                        updates.finish_frame();
                                        if updates.frames() >= chunk_size {
                                            drain_updates!(updates);
                                        }
                                        leader_index += 1;
                                        target_index += 1;
                                    }
                                }
                            }
                        } else {
                            // Retain one target cursor, but gallop across gaps rather than
                            // scanning the larger side. This protects highly skewed joins where
                            // the smaller sorted side has only a few widely spaced keys.
                            let mut target_cursor = 0;
                            for leader_index in leader_range {
                                let key = smaller_keys.value_at(leader_index);
                                if seek_sorted_key(
                                    key,
                                    larger_keys.len(),
                                    &mut target_cursor,
                                    |key_index| larger_keys.value_at(key_index),
                                ) {
                                    updates.push_binding(*var, key);
                                    smaller
                                        .sorted_match_at(leader_index)
                                        .refine(smaller_scan.atom, &mut updates);
                                    larger
                                        .sorted_match_at(target_cursor)
                                        .refine(larger_scan.atom, &mut updates);
                                    updates.finish_frame();
                                    if updates.frames() >= chunk_size {
                                        drain_updates!(updates);
                                    }
                                    target_cursor += 1;
                                } else if target_cursor == larger_keys.len() {
                                    break;
                                }
                            }
                        }
                    } else {
                        // Catalog hash indexes and unsupported shapes retain the scalar path.
                        for_each_leader!(smaller, |val, small_sub| {
                            if let Some(large_sub) = larger.get_subset(val) {
                                updates.push_binding(*var, val[0]);
                                small_sub.refine(smaller_scan.atom, &mut updates);
                                large_sub.refine(larger_scan.atom, &mut updates);
                                updates.finish_frame();
                                if updates.frames() >= chunk_size {
                                    drain_updates!(updates);
                                }
                            }
                        });
                    }
                    drain_updates!(updates, false);
                    binding_info.recycle_frame_updates(updates);

                    binding_info.move_back(a.atom, a_prober);
                    binding_info.move_back(b.atom, b_prober);
                }
                rest => {
                    let mut smallest = 0;
                    let mut smallest_size = usize::MAX;
                    let mut probers = Vec::with_capacity(rest.len());
                    for (i, (scan, prepared_slot)) in rest.iter().zip(prepared_indexes).enumerate()
                    {
                        let tail = atom_tail_use(
                            scan.atom,
                            &stages.instrs,
                            prepared,
                            remaining_after_current,
                            instr_order,
                            cur + 1,
                        );
                        let prober = self.get_index(
                            atoms,
                            binding_info,
                            ProbeRequest::column(
                                scan,
                                tail.keep_rows,
                                tail.child_shape,
                                prepared.resolve(prepared_slot),
                            ),
                        );
                        let size = prober.len();
                        if size < smallest_size {
                            smallest = i;
                            smallest_size = size;
                        }
                        probers.push(prober);
                    }

                    let main_spec = &rest[smallest];

                    if smallest_size != 0 {
                        // Smallest leads the scan
                        let mut updates = binding_info.take_frame_updates();
                        for_each_leader!(probers[smallest], |key, sub| {
                            updates.push_binding(*var, key[0]);
                            for (i, scan) in rest.iter().enumerate() {
                                if i == smallest {
                                    continue;
                                }
                                if let Some(sub) = probers[i].get_subset(key) {
                                    sub.refine(scan.atom, &mut updates);
                                } else {
                                    updates.rollback();
                                    // Empty intersection.
                                    return;
                                }
                            }
                            sub.refine(main_spec.atom, &mut updates);
                            updates.finish_frame();
                            if updates.frames() >= chunk_size {
                                drain_updates!(updates);
                            }
                        });
                        drain_updates!(updates);
                        binding_info.recycle_frame_updates(updates);
                    }
                    for (spec, prober) in rest.iter().zip(probers.into_iter()) {
                        binding_info.move_back(spec.atom, prober);
                    }
                }
            },
            JoinStage::FusedIntersect {
                cover,
                bind,
                to_intersect,
            } if to_intersect.is_empty() => {
                let is_leaf_scan = leaf_scans[cur];
                let cover_atom = cover.to_index.atom;
                if binding_info.has_empty_subset(cover_atom) {
                    return;
                }
                if is_leaf_scan {
                    let table = self.db.tables[atoms[cover_atom].table].table.as_ref();
                    let cover_node = binding_info.unwrap_val(cover_atom);
                    let cover_subset = cover_node.subset();

                    let proj = ColumnIds::from_iter(bind.iter().map(|(col, _)| *col));
                    let mut buf = TaggedRowBuffer::new_inline(bind.len());
                    let (scan_start, scan_size) =
                        cover_scan_bounds(top_partition, cover_subset.size());
                    table.scan_project(
                        cover_subset,
                        &proj,
                        scan_start,
                        scan_size,
                        &cover.constraints,
                        &mut buf,
                    );

                    if buf.is_empty() {
                        binding_info.move_back_node(cover_atom, cover_node);
                        return;
                    }

                    bind_leaf_rows!(buf, bind);
                    binding_info.move_back_node(cover_atom, cover_node);
                } else {
                    let keep_cover = atom_tail_use(
                        cover_atom,
                        &stages.instrs,
                        prepared,
                        remaining_after_current,
                        instr_order,
                        cur + 1,
                    )
                    .keep_rows;
                    let proj = ColumnIds::from_iter(bind.iter().map(|(col, _)| *col));
                    let cover_node = binding_info.unwrap_val(cover_atom);
                    let cover_subset = cover_node.subset();
                    let (mut offset, mut scan_remaining) =
                        cover_scan_bounds(top_partition, cover_subset.size());
                    let mut buffer = TaggedRowBuffer::new(bind.len());
                    let mut updates = binding_info.take_frame_updates();
                    while scan_remaining != 0 {
                        buffer.clear();
                        let table = &self.db.tables[atoms[cover_atom].table].table;
                        let scan_size = cmp::min(chunk_size, scan_remaining);
                        let next = table.scan_project(
                            cover_subset,
                            &proj,
                            offset,
                            scan_size,
                            &cover.constraints,
                            &mut buffer,
                        );
                        scan_remaining -= scan_size;
                        for (row, key) in buffer.iter() {
                            if keep_cover {
                                updates.refine_atom_dense(
                                    cover_atom,
                                    OffsetRange::new(row, row.inc()),
                                );
                            }
                            // bind the values
                            for (i, (_, var)) in bind.iter().enumerate() {
                                updates.push_binding(*var, key[i]);
                            }
                            updates.finish_frame();
                            if updates.frames() >= chunk_size {
                                drain_updates!(updates);
                            }
                        }
                        if scan_remaining != 0 {
                            let Some(next) = next else {
                                break;
                            };
                            offset = next;
                        }
                    }
                    drain_updates!(updates);
                    binding_info.recycle_frame_updates(updates);
                    // Restore the subsets we swapped out.
                    binding_info.move_back_node(cover_atom, cover_node);
                }
            }
            JoinStage::FusedIntersect {
                cover,
                bind,
                to_intersect,
            } => {
                let cover_atom = cover.to_index.atom;
                let keep_cover = atom_tail_use(
                    cover_atom,
                    &stages.instrs,
                    prepared,
                    remaining_after_current,
                    instr_order,
                    cur + 1,
                )
                .keep_rows;
                if binding_info.has_empty_subset(cover_atom) {
                    return;
                }
                let index_probers = to_intersect
                    .iter()
                    .enumerate()
                    .map(|(i, (spec, _))| {
                        let tail = atom_tail_use(
                            spec.to_index.atom,
                            &stages.instrs,
                            prepared,
                            remaining_after_current,
                            instr_order,
                            cur + 1,
                        );
                        (
                            i,
                            spec.to_index.atom,
                            self.get_index(
                                atoms,
                                binding_info,
                                ProbeRequest::tuple(
                                    spec,
                                    tail.keep_rows,
                                    tail.child_shape,
                                    prepared.resolve(&prepared_indexes[i]),
                                ),
                            ),
                        )
                    })
                    .collect::<SmallVec<[(usize, AtomId, Prober<'_, 'rows, 'exec>); 4]>>();
                let proj = ColumnIds::from_iter(bind.iter().map(|(col, _)| *col));
                let cover_node = binding_info.unwrap_val(cover_atom);
                let cover_subset = cover_node.subset();
                let (mut scan_offset, mut scan_remaining) =
                    cover_scan_bounds(top_partition, cover_subset.size());
                let mut buffer = TaggedRowBuffer::new(bind.len());
                let mut updates = binding_info.take_frame_updates();
                while scan_remaining != 0 {
                    buffer.clear();
                    let table = &self.db.tables[atoms[cover_atom].table].table;
                    let scan_size = cmp::min(chunk_size, scan_remaining);
                    let next = table.scan_project(
                        cover_subset,
                        &proj,
                        scan_offset,
                        scan_size,
                        &cover.constraints,
                        &mut buffer,
                    );
                    scan_remaining -= scan_size;
                    'mid: for (row, key) in buffer.iter() {
                        if keep_cover {
                            updates.refine_atom_dense(cover_atom, OffsetRange::new(row, row.inc()));
                        }
                        // bind the values
                        for (i, (_, var)) in bind.iter().enumerate() {
                            updates.push_binding(*var, key[i]);
                        }
                        // now probe each remaining indexes
                        for (i, atom, prober) in &index_probers {
                            // create a key: to_intersect indexes into the key from the cover
                            let index_cols = &to_intersect[*i].1;
                            // Fast path for the common single-column case: avoid SmallVec collect.
                            let index_key_buf: SmallVec<[Value; 4]>;
                            let index_key: &[Value] = if let [col] = index_cols.as_slice() {
                                std::slice::from_ref(&key[col.index()])
                            } else {
                                index_key_buf =
                                    index_cols.iter().map(|col| key[col.index()]).collect();
                                &index_key_buf
                            };
                            let Some(subset) = prober.get_subset(index_key) else {
                                updates.rollback();
                                // There are no possible values for this subset
                                continue 'mid;
                            };
                            subset.refine(*atom, &mut updates);
                        }
                        updates.finish_frame();
                        if updates.frames() >= chunk_size {
                            drain_updates!(updates);
                        }
                    }
                    if scan_remaining != 0 {
                        let Some(next) = next else {
                            break;
                        };
                        scan_offset = next;
                    }
                }
                // TODO: special-case the scenario when the cover doesn't need
                // deduping (and hence we can do a straight scan: e.g. when the
                // cover is binding a superset of the primary key for the
                // table).
                drain_updates!(updates);
                binding_info.recycle_frame_updates(updates);
                // Restore the subsets we swapped out.
                binding_info.move_back_node(cover_atom, cover_node);
                for (_, atom, prober) in index_probers {
                    binding_info.move_back(atom, prober);
                }
            }
            JoinStage::FusedIntersectMat {
                cover,
                mode,
                bind,
                to_intersect,
            } if leaf_scans[cur]
                && to_intersect.is_empty()
                && matches!(
                    mode,
                    MatScanMode::Full | MatScanMode::KeyOnly | MatScanMode::Value(_)
                ) =>
            {
                // Leaf-scan factorization for FusedIntersectMat: flatten the materialization into
                // one `TaggedRowBuffer`, push it onto `binding_sets`, and recurse to the leaf once.
                let keep_for_tail =
                    materialization_is_live_in_tail(&stages.instrs, instr_order, cur + 1, *cover);
                let restore_materialization = !keep_for_tail;
                let cover_mat = if keep_for_tail {
                    Arc::clone(&binding_info.materializations[*cover])
                } else {
                    binding_info.materializations.unwrap_val(*cover)
                };
                (|| {
                    let mut buf = TaggedRowBuffer::new_inline(bind.len());
                    let mut row_scratch: SmallVec<[Value; 8]> = SmallVec::new();
                    match mode {
                        MatScanMode::Full => {
                            for group in cover_mat.iter() {
                                let group_key = group.0;
                                let group_key_len = group_key.len();
                                for non_keys in group.1.iter() {
                                    row_scratch.clear();
                                    for (col, _) in bind.iter() {
                                        let val = if col.index() < group_key_len {
                                            group_key[col.index()]
                                        } else {
                                            non_keys[col.index() - group_key_len]
                                        };
                                        row_scratch.push(val);
                                    }
                                    buf.add_row(RowId::new(0), &row_scratch);
                                }
                            }
                        }
                        MatScanMode::KeyOnly => {
                            for group in cover_mat.iter() {
                                let group_key = group.0;
                                row_scratch.clear();
                                for (col, _) in bind.iter() {
                                    debug_assert!(col.index() < group_key.len());
                                    row_scratch.push(group_key[col.index()]);
                                }
                                buf.add_row(RowId::new(0), &row_scratch);
                            }
                        }
                        MatScanMode::Value(index_vars) => {
                            binding_info.fill_mat_key(index_vars);
                            if let Some(group) = cover_mat.get(&binding_info.mat_key_scratch) {
                                for vals in group.iter() {
                                    debug_assert!(vals.len() == bind.len());
                                    row_scratch.clear();
                                    for (col, _) in bind.iter() {
                                        row_scratch.push(vals[col.index()]);
                                    }
                                    buf.add_row(RowId::new(0), &row_scratch);
                                }
                            }
                        }
                        MatScanMode::Lookup(_) => unreachable!("guarded above"),
                    }
                    if buf.is_empty() {
                        return;
                    }
                    bind_leaf_rows!(buf, bind);
                })();
                if restore_materialization {
                    let previous = binding_info.materializations.insert(*cover, cover_mat);
                    debug_assert!(previous.is_none());
                }
            }
            JoinStage::FusedIntersectMat {
                cover,
                mode,
                bind,
                to_intersect,
            } => {
                enum FusedMatWork {
                    Full,
                    KeyOnly,
                    Value(usize),
                }
                let work = match mode {
                    MatScanMode::Lookup(index_vars) => {
                        debug_assert_eq!(to_intersect.len(), 0);
                        debug_assert_eq!(bind.len(), 0);
                        binding_info.fill_mat_key(index_vars);
                        if binding_info.materializations[*cover]
                            .get(&binding_info.mat_key_scratch)
                            .is_some_and(|group| group.len() > 0)
                        {
                            advance_leaf!();
                        }
                        return;
                    }
                    MatScanMode::Value(index_vars) => {
                        binding_info.fill_mat_key(index_vars);
                        let Some((group_idx, _, group)) = binding_info.materializations[*cover]
                            .get_full(&binding_info.mat_key_scratch)
                            .filter(|(_, _, g)| g.len() > 0)
                        else {
                            return;
                        };
                        if to_intersect.is_empty() && group.len() == 1 {
                            let vals = group.iter().next().unwrap();
                            debug_assert!(vals.len() == bind.len());
                            for (col, var) in bind.iter() {
                                binding_info.bindings.insert(*var, vals[col.index()]);
                            }
                            advance_leaf!();
                            return;
                        }
                        FusedMatWork::Value(group_idx)
                    }
                    MatScanMode::Full => {
                        if binding_info.materializations[*cover].is_empty() {
                            return;
                        }
                        FusedMatWork::Full
                    }
                    MatScanMode::KeyOnly => {
                        if binding_info.materializations[*cover].is_empty() {
                            return;
                        }
                        FusedMatWork::KeyOnly
                    }
                };
                let keep_for_tail =
                    materialization_is_live_in_tail(&stages.instrs, instr_order, cur + 1, *cover);
                let restore_materialization = !keep_for_tail;
                let cover_mat = if keep_for_tail {
                    Arc::clone(&binding_info.materializations[*cover])
                } else {
                    binding_info.materializations.unwrap_val(*cover)
                };
                (|| {
                    let mut updates = binding_info.take_frame_updates();
                    let probers: SmallVec<[Prober<'_, 'rows, 'exec>; 4]> = to_intersect
                        .iter()
                        .zip(prepared_indexes)
                        .map(|((spec, _), prepared_slot)| {
                            let tail = atom_tail_use(
                                spec.to_index.atom,
                                &stages.instrs,
                                prepared,
                                remaining_after_current,
                                instr_order,
                                cur + 1,
                            );
                            self.get_index(
                                atoms,
                                binding_info,
                                ProbeRequest::tuple(
                                    spec,
                                    tail.keep_rows,
                                    tail.child_shape,
                                    prepared.resolve(prepared_slot),
                                ),
                            )
                        })
                        .collect();
                    debug_assert!(to_intersect.iter().enumerate().all(|(i, (spec, _))| {
                        to_intersect[..i]
                            .iter()
                            .all(|(prior, _)| prior.to_index.atom != spec.to_index.atom)
                    }));
                    let mut key: SmallVec<[Value; 8]> = SmallVec::new();
                    let mut prune_probers = |updates: &mut FrameUpdates<'rows, 'exec>,
                                             mat_key: Option<&[Value]>,
                                             mat_non_key: Option<&[Value]>|
                     -> bool {
                        for ((spec, cols), prober) in to_intersect.iter().zip(probers.iter()) {
                            key.clear();
                            for col in cols.iter() {
                                let val = match mat_key {
                                    Some(mat_key) => {
                                        if col.index() < mat_key.len() {
                                            mat_key[col.index()]
                                        } else {
                                            mat_non_key.unwrap()[col.index() - mat_key.len()]
                                        }
                                    }
                                    None => mat_non_key.unwrap()[col.index()],
                                };
                                key.push(val);
                            }
                            if let Some(subset) = prober.get_subset(&key) {
                                subset.refine(spec.to_index.atom, updates);
                            } else {
                                return false;
                            }
                        }
                        true
                    };

                    match work {
                        FusedMatWork::Full | FusedMatWork::KeyOnly => {
                            // enumerate keys
                            for group in cover_mat.iter() {
                                let group_key = group.0;
                                let group_val = group.1;
                                let group_key_len = group_key.len();
                                if matches!(work, FusedMatWork::Full) {
                                    // enumerate non-keys
                                    for non_keys in group_val.iter() {
                                        for (col, var) in bind.iter() {
                                            if col.index() < group_key_len {
                                                updates.push_binding(*var, group_key[col.index()]);
                                            }
                                        }

                                        // TODO: optimization that guaratees all keys come before non-keys
                                        for (col, var) in bind.iter() {
                                            if col.index() >= group_key_len {
                                                updates.push_binding(
                                                    *var,
                                                    non_keys[col.index() - group_key_len],
                                                );
                                            }
                                        }
                                        if prune_probers(
                                            &mut updates,
                                            Some(group_key),
                                            Some(non_keys),
                                        ) {
                                            updates.finish_frame();
                                        } else {
                                            updates.rollback();
                                        }
                                        if updates.frames() >= chunk_size {
                                            drain_updates!(updates);
                                        }
                                    }
                                } else {
                                    for (col, var) in bind.iter() {
                                        debug_assert!(col.index() < group_key_len);
                                        updates.push_binding(*var, group_key[col.index()]);
                                    }
                                    if prune_probers(&mut updates, Some(group_key), None) {
                                        updates.finish_frame();
                                    } else {
                                        updates.rollback();
                                    }
                                    if updates.frames() >= chunk_size {
                                        drain_updates!(updates);
                                    }
                                }
                            }
                        }
                        FusedMatWork::Value(group_idx) => {
                            let (_, group) = cover_mat
                                .get_index(group_idx)
                                .expect("validated group index");
                            for vals in group.iter() {
                                debug_assert!(vals.len() == bind.len()); // TODO: not true for non-full query
                                for (col, var) in bind.iter() {
                                    updates.push_binding(*var, vals[col.index()]);
                                }
                                if prune_probers(&mut updates, None, Some(vals)) {
                                    updates.finish_frame();
                                } else {
                                    updates.rollback();
                                }
                                if updates.frames() >= chunk_size {
                                    drain_updates!(updates);
                                }
                            }
                        }
                    }

                    drain_updates!(updates);
                    binding_info.recycle_frame_updates(updates);
                    for (spec, prober) in to_intersect.iter().zip(probers) {
                        binding_info.move_back(spec.0.to_index.atom, prober);
                    }
                })();
                if restore_materialization {
                    let previous = binding_info.materializations.insert(*cover, cover_mat);
                    debug_assert!(previous.is_none());
                }
            }
        }
    }
}

const LOCAL_ACTION_BATCH_SIZE: usize = 128;

/// A trait used to abstract over different ways of buffering actions together
/// before running them.
///
/// This trait exists as a fairly ad-hoc wrapper over its two implementations.
/// It allows us to avoid duplicating the (somewhat monstrous) `run_plan` method
/// for serial and parallel modes.
trait ActionBuffer<'scope, 'exec, A: NumericId>: Send
where
    'exec: 'scope,
{
    type AsLocal<'a>: ActionBuffer<'scope, 'exec, A>
    where
        'scope: 'a;
    type AsGlobalSerial<'a>: ActionBuffer<'scope, 'exec, A>
    where
        'scope: 'a;

    /// Expand the binding sets to individual bindings and
    /// call push_bindings
    fn push_bindings_factorized(
        &mut self,
        action: A,
        bindings: &mut DenseIdMap<Variable, Value>,
        binding_sets: &BindingSet,
        exec_state: &ExecutionStateSeed<'scope, '_>,
    ) {
        expand_binding_sets(self, action, bindings, binding_sets, 0, exec_state);
    }

    /// Push the given bindings to be executed for the specified action. If this
    /// buffer has built up a sufficient batch size, it may execute
    /// `to_exec_state` and then execute the action.
    ///
    /// NB: `push_bindings` makes module-specific assumptions on what values are passed to
    /// `bindings` for a common `action`. This is not a general-purpose trait for that reason and
    /// it should not, in general, be used outside of this module.
    fn push_bindings(
        &mut self,
        action: A,
        bindings: &DenseIdMap<Variable, Value>,
        to_exec_state: impl FnMut() -> ExecutionState<'scope>,
    );

    /// Execute any remaining actions associated with this buffer.
    fn flush(&mut self, exec_state: &mut ExecutionState);

    /// Execute `work`, potentially asynchronously, with a mutable reference to
    /// an action buffer, potentially handed off to a different thread.
    ///
    /// Callers [`BorrowedLocalState`] values that may be modified by work, or
    /// cloned first and then have a separate copy modified by `work`. Callers
    /// should assume that `local` _is_ modified synchronously.
    // NB: Earlier versions of this method had BorrowedLocalState be a generic instead, but this
    // ran into difficulties when we needed to pass multiple mutable references.
    fn recur<'local, 'rows>(
        &mut self,
        local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(BorrowedLocalState<'a, 'scope, 'exec>, &mut Self::AsLocal<'a>)
        + Send
        + 'scope,
    ) where
        'rows: 'scope;

    /// Run one coarse partition as a global pool job, using a buffer whose
    /// recursive work and action execution are both serial. Implementations
    /// that return `false` from [`Self::supports_global_partition`] execute the
    /// callback inline; the scoped implementations enqueue exactly one job.
    fn recur_global_serial<'local, 'rows>(
        &mut self,
        local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(BorrowedLocalState<'a, 'scope, 'exec>, &mut Self::AsGlobalSerial<'a>)
        + Send
        + 'scope,
    ) where
        'rows: 'scope;

    /// The unit at which you should batch updates passed to calls to `recur`,
    /// potentially depending on the current level of recursion.
    ///
    /// As of right now this is just a hard-coded value. We may change it in the
    /// future to fan out more at higher levels though.
    fn morsel_size(&mut self, _level: usize, _total: usize) -> usize {
        256
    }

    /// Whether this buffer supports parallel drain operations.
    ///
    /// When `false`, `drain_updates` uses the serial path at every depth,
    /// avoiding scheduling-policy checks and live-state cloning.
    fn supports_parallel_drain(&self) -> bool {
        true
    }

    /// Advisory pool pressure used only after a batch has enough join work to
    /// amortize cloning its live state.
    fn has_available_parallelism(&self) -> bool {
        false
    }

    /// Whether this buffer can enqueue independent top-level partitions.
    fn supports_global_partition(&self) -> bool {
        false
    }
}

/// The action buffer we use if we are executing in a single-threaded
/// environment. It builds up local batches and then flushes them inline.
struct InPlaceActionBuffer<'a> {
    rule_set: &'a RuleSet,
    match_counter: &'a MatchCounter,
    batches: DenseIdMap<ActionId, ActionState>,
}

impl<'scope, 'exec, 'outer: 'scope> ActionBuffer<'scope, 'exec, ActionId>
    for InPlaceActionBuffer<'outer>
where
    'exec: 'scope,
{
    type AsLocal<'b>
        = Self
    where
        'scope: 'b;
    type AsGlobalSerial<'b>
        = Self
    where
        'scope: 'b;

    fn push_bindings(
        &mut self,
        action: ActionId,
        bindings: &DenseIdMap<Variable, Value>,
        mut to_exec_state: impl FnMut() -> ExecutionState<'scope>,
    ) {
        let action_state = self
            .batches
            .get_or_insert(action, || ActionState::new(LOCAL_ACTION_BATCH_SIZE));
        action_state.n_runs += 1;
        action_state.len += 1;
        let action_info = &self.rule_set.actions[action];
        // SAFETY: `used_vars` is a constant per-rule. This module only ever calls it with
        // `bindings` produced by the same join.
        unsafe {
            action_state.bindings.push(bindings, &action_info.used_vars);
        }
        if action_state.len >= LOCAL_ACTION_BATCH_SIZE {
            let mut state = to_exec_state();
            let succeeded = state.run_instrs(&action_info.instrs, &mut action_state.bindings);
            action_state.bindings.clear();
            self.match_counter.inc_matches(action, succeeded);
            action_state.len = 0;
        }
    }

    fn flush(&mut self, exec_state: &mut ExecutionState) {
        flush_action_states(
            exec_state,
            &mut self.batches,
            self.rule_set,
            self.match_counter,
        );
    }

    fn recur<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'b> FnOnce(BorrowedLocalState<'b, 'scope, 'exec>, &mut Self) + Send + 'scope,
    ) where
        'rows: 'scope,
    {
        let mut inner: LocalState<'scope, 'exec> = local.clone_state(subset_clone_plan);
        work(inner.borrow_mut(), self)
    }

    fn recur_global_serial<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'b> FnOnce(BorrowedLocalState<'b, 'scope, 'exec>, &mut Self) + Send + 'scope,
    ) where
        'rows: 'scope,
    {
        let mut inner: LocalState<'scope, 'exec> = local.clone_state(subset_clone_plan);
        work(inner.borrow_mut(), self)
    }

    fn supports_parallel_drain(&self) -> bool {
        false
    }
}

/// Strictly serial action buffer used inside one globally scheduled top-index
/// shard. It shares the rule-set match counter with sibling shards, but executes
/// all recursive join and action work inline. It deliberately has no
/// `needs_flush` flag: its owner unconditionally flushes it once after the shard
/// callback returns, and recursive calls reuse the same buffer synchronously.
struct SerialScopedActionBuffer<'scope> {
    rule_set: &'scope RuleSet,
    match_counter: Arc<MatchCounter>,
    batches: DenseIdMap<ActionId, ActionState>,
}

impl<'scope> SerialScopedActionBuffer<'scope> {
    fn new(rule_set: &'scope RuleSet, match_counter: Arc<MatchCounter>) -> Self {
        Self {
            rule_set,
            match_counter,
            batches: Default::default(),
        }
    }
}

impl<'scope, 'exec> ActionBuffer<'scope, 'exec, ActionId> for SerialScopedActionBuffer<'scope>
where
    'exec: 'scope,
{
    type AsLocal<'a>
        = Self
    where
        'scope: 'a;
    type AsGlobalSerial<'a>
        = Self
    where
        'scope: 'a;

    fn push_bindings(
        &mut self,
        action: ActionId,
        bindings: &DenseIdMap<Variable, Value>,
        mut to_exec_state: impl FnMut() -> ExecutionState<'scope>,
    ) {
        let batch_size = action_batch_size();
        let action_state = self
            .batches
            .get_or_insert(action, || ActionState::new(batch_size));
        action_state.n_runs += 1;
        action_state.len += 1;
        let action_info = &self.rule_set.actions[action];
        // SAFETY: `used_vars` is constant for the rule and the bindings come
        // from this rule's join plan.
        unsafe {
            action_state.bindings.push(bindings, &action_info.used_vars);
        }
        if action_state.len >= batch_size {
            let succeeded =
                to_exec_state().run_instrs(&action_info.instrs, &mut action_state.bindings);
            action_state.bindings.clear();
            self.match_counter.inc_matches(action, succeeded);
            action_state.len = 0;
        }
    }

    fn flush(&mut self, exec_state: &mut ExecutionState) {
        flush_action_states(
            exec_state,
            &mut self.batches,
            self.rule_set,
            self.match_counter.as_ref(),
        );
    }

    fn recur<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(BorrowedLocalState<'a, 'scope, 'exec>, &mut Self) + Send + 'scope,
    ) where
        'rows: 'scope,
    {
        let mut inner: LocalState<'scope, 'exec> = local.clone_state(subset_clone_plan);
        work(inner.borrow_mut(), self);
    }

    fn recur_global_serial<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(BorrowedLocalState<'a, 'scope, 'exec>, &mut Self) + Send + 'scope,
    ) where
        'rows: 'scope,
    {
        let mut inner: LocalState<'scope, 'exec> = local.clone_state(subset_clone_plan);
        work(inner.borrow_mut(), self);
    }

    fn supports_parallel_drain(&self) -> bool {
        false
    }
}

/// An action buffer that hands off batches of actions to scoped worker tasks.
struct ScopedActionBuffer<'inner, 'scope> {
    scope: &'inner Scope<'scope>,
    rule_set: &'scope RuleSet,
    match_counter: Arc<MatchCounter>,
    batches: DenseIdMap<ActionId, ActionState>,
    needs_flush: bool,
}

impl<'inner, 'scope> ScopedActionBuffer<'inner, 'scope> {
    fn new(
        scope: &'inner Scope<'scope>,
        rule_set: &'scope RuleSet,
        match_counter: Arc<MatchCounter>,
    ) -> Self {
        Self {
            scope,
            rule_set,
            batches: Default::default(),
            match_counter,
            needs_flush: false,
        }
    }
}

impl<'scope, 'exec> ActionBuffer<'scope, 'exec, ActionId> for ScopedActionBuffer<'_, 'scope>
where
    'exec: 'scope,
{
    type AsLocal<'a>
        = ScopedActionBuffer<'a, 'scope>
    where
        'scope: 'a;
    type AsGlobalSerial<'a>
        = SerialScopedActionBuffer<'scope>
    where
        'scope: 'a;
    fn push_bindings(
        &mut self,
        action: ActionId,
        bindings: &DenseIdMap<Variable, Value>,
        mut to_exec_state: impl FnMut() -> ExecutionState<'scope>,
    ) {
        self.needs_flush = true;
        let batch_size = action_batch_size();
        let action_state = self
            .batches
            .get_or_insert(action, || ActionState::new(batch_size));
        action_state.n_runs += 1;
        action_state.len += 1;
        let action_info = &self.rule_set.actions[action];
        // SAFETY: `used_vars` is a constant per-rule. This module only ever calls it with
        // `bindings` produced by the same join.
        unsafe {
            action_state.bindings.push(bindings, &action_info.used_vars);
        }
        if action_state.len >= batch_size {
            let mut state = to_exec_state();
            let mut bindings = mem::replace(&mut action_state.bindings, Bindings::new(batch_size));
            action_state.len = 0;
            let match_counter = self.match_counter.clone();
            self.scope.spawn(move |_| {
                let succeeded = state.run_instrs(&action_info.instrs, &mut bindings);
                match_counter.inc_matches(action, succeeded);
            });
        }
    }

    fn flush(&mut self, exec_state: &mut ExecutionState) {
        flush_action_states(
            exec_state,
            &mut self.batches,
            self.rule_set,
            self.match_counter.as_ref(),
        );
        self.needs_flush = false;
    }
    fn recur<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        mut to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(
            BorrowedLocalState<'a, 'scope, 'exec>,
            &mut ScopedActionBuffer<'a, 'scope>,
        ) + Send
        + 'scope,
    ) where
        'rows: 'scope,
    {
        let rule_set = self.rule_set;
        let match_counter = self.match_counter.clone();
        let mut inner = local.clone_state(subset_clone_plan);
        // Keep recursive join work on the current worker when possible. If
        // coarse top-index partitioning was unavailable, stalled workers cause
        // the private deque to donate older siblings to the global queue.
        self.scope.spawn_local(move |scope| {
            let mut buf: ScopedActionBuffer<'_, 'scope> = ScopedActionBuffer {
                scope,
                rule_set,
                match_counter,
                needs_flush: false,
                batches: Default::default(),
            };
            work(inner.borrow_mut(), &mut buf);
            if buf.needs_flush {
                flush_action_states(
                    &mut to_exec_state(),
                    &mut buf.batches,
                    buf.rule_set,
                    buf.match_counter.as_ref(),
                );
            }
        });
    }

    fn recur_global_serial<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        mut to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(
            BorrowedLocalState<'a, 'scope, 'exec>,
            &mut SerialScopedActionBuffer<'scope>,
        ) + Send
        + 'scope,
    ) where
        'rows: 'scope,
    {
        let rule_set = self.rule_set;
        let match_counter = self.match_counter.clone();
        let mut inner = local.clone_state(subset_clone_plan);
        self.scope.spawn_global(move |_| {
            let mut buf = SerialScopedActionBuffer::new(rule_set, match_counter);
            work(inner.borrow_mut(), &mut buf);
            // Unlike a nested `ScopedActionBuffer`, this buffer is owned by the
            // one shard job and is always flushed exactly once before it exits.
            buf.flush(&mut to_exec_state());
        });
    }

    fn morsel_size(&mut self, _level: usize, _total: usize) -> usize {
        // Lower morsel size to increase parallelism.
        match _level {
            0 if _total > 2 => 32,
            _ => 256,
        }
    }

    fn supports_global_partition(&self) -> bool {
        true
    }

    fn has_available_parallelism(&self) -> bool {
        self.scope.has_available_parallelism()
    }
}

fn expand_binding_sets<'scope, 'exec, A: NumericId, BUF: ActionBuffer<'scope, 'exec, A> + ?Sized>(
    action_buf: &mut BUF,
    action: A,
    bindings: &mut DenseIdMap<Variable, Value>,
    binding_sets: &BindingSet,
    idx: usize,
    exec_state: &ExecutionStateSeed<'scope, '_>,
) where
    'exec: 'scope,
{
    if exec_state.should_stop() {
        return;
    }
    if idx >= binding_sets.len() {
        action_buf.push_bindings(action, bindings, || exec_state.to_execution_state());
        return;
    }
    if idx + 1 == binding_sets.len() {
        let (vars, buf) = &binding_sets[idx];
        for (_, row) in buf.iter() {
            if exec_state.should_stop() {
                return;
            }
            for (var, val) in vars.iter().zip(row.iter()) {
                bindings.insert(*var, *val);
            }
            action_buf.push_bindings(action, bindings, || exec_state.to_execution_state());
        }
        return;
    }
    let (vars, buf) = &binding_sets[idx];
    for (_, row) in buf.iter() {
        for (var, val) in vars.iter().zip(row.iter()) {
            bindings.insert(*var, *val);
        }
        expand_binding_sets(
            action_buf,
            action,
            bindings,
            binding_sets,
            idx + 1,
            exec_state,
        );
    }
}

fn flush_action_states(
    exec_state: &mut ExecutionState,
    actions: &mut DenseIdMap<ActionId, ActionState>,
    rule_set: &RuleSet,
    match_counter: &MatchCounter,
) {
    for (action, ActionState { bindings, len, .. }) in actions.iter_mut() {
        if *len > 0 {
            let succeeded = exec_state.run_instrs(&rule_set.actions[action].instrs, bindings);
            bindings.clear();
            match_counter.inc_matches(action, succeeded);
            *len = 0;
        }
    }
}

struct InPlaceMaterializer<'a> {
    specs: &'a DenseIdMap<MatId, MatSpec>,
    materializations: DenseIdMap<MatId, IndexMap<Vec<Value>, RowBuffer>>,
    scratch_key: Vec<Value>,
    scratch_val: Vec<Value>,
}

impl<'scope, 'exec, 'outer: 'scope> ActionBuffer<'scope, 'exec, MatId>
    for InPlaceMaterializer<'outer>
where
    'exec: 'scope,
{
    type AsLocal<'b>
        = Self
    where
        'scope: 'b;
    type AsGlobalSerial<'b>
        = Self
    where
        'scope: 'b;

    fn push_bindings(
        &mut self,
        mat_id: MatId,
        bindings: &DenseIdMap<Variable, Value>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope>,
    ) {
        let mat = self
            .materializations
            .get_mut(mat_id)
            .expect("invalid mat id");
        let spec = self.specs.get(mat_id).expect("invalid mat id");
        self.scratch_key.clear();
        for key in spec.msg_vars.iter().map(|var| bindings[*var]) {
            self.scratch_key.push(key);
        }
        self.scratch_val.clear();
        for val in spec.val_vars.iter().map(|var| bindings[*var]) {
            self.scratch_val.push(val);
        }
        if self.scratch_val.is_empty() {
            self.scratch_val.push(Value::stale());
        }
        if let Some(buffer) = mat.get_mut(&self.scratch_key) {
            buffer.add_row(&self.scratch_val);
        } else {
            let mut buffer = RowBuffer::new(usize::max(spec.val_vars.len(), 1));
            buffer.add_row(&self.scratch_val);
            mat.insert(self.scratch_key.clone(), buffer);
        }
    }

    fn flush(&mut self, _exec_state: &mut ExecutionState) {
        // No-op for in-place materializer.
    }

    fn recur<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'b> FnOnce(BorrowedLocalState<'b, 'scope, 'exec>, &mut Self) + Send + 'scope,
    ) where
        'rows: 'scope,
    {
        let mut inner: LocalState<'scope, 'exec> = local.clone_state(subset_clone_plan);
        work(inner.borrow_mut(), self)
    }

    fn recur_global_serial<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'b> FnOnce(BorrowedLocalState<'b, 'scope, 'exec>, &mut Self) + Send + 'scope,
    ) where
        'rows: 'scope,
    {
        let mut inner: LocalState<'scope, 'exec> = local.clone_state(subset_clone_plan);
        work(inner.borrow_mut(), self)
    }

    fn supports_parallel_drain(&self) -> bool {
        false
    }
}

/// Serial recursive view of a scoped materializer.  Sibling top-level shards
/// still share the concurrent output maps, but this buffer never schedules
/// deeper work itself.
struct SerialScopedMaterializer {
    specs: Arc<DenseIdMap<MatId, MatSpec>>,
    materializations: Arc<DenseIdMap<MatId, Arc<DashMap<Vec<Value>, RowBuffer>>>>,
    scratch_key: Vec<Value>,
    scratch_val: Vec<Value>,
}

impl SerialScopedMaterializer {
    fn new(
        specs: Arc<DenseIdMap<MatId, MatSpec>>,
        materializations: Arc<DenseIdMap<MatId, Arc<DashMap<Vec<Value>, RowBuffer>>>>,
    ) -> Self {
        Self {
            specs,
            materializations,
            scratch_key: Vec::new(),
            scratch_val: Vec::new(),
        }
    }
}

impl<'scope, 'exec> ActionBuffer<'scope, 'exec, MatId> for SerialScopedMaterializer
where
    'exec: 'scope,
{
    type AsLocal<'a>
        = Self
    where
        'scope: 'a;
    type AsGlobalSerial<'a>
        = Self
    where
        'scope: 'a;

    fn push_bindings(
        &mut self,
        mat_id: MatId,
        bindings: &DenseIdMap<Variable, Value>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope>,
    ) {
        let mat = self.materializations.get(mat_id).expect("invalid mat id");
        let spec = self.specs.get(mat_id).expect("invalid mat id");
        self.scratch_key.clear();
        self.scratch_key
            .extend(spec.msg_vars.iter().map(|var| bindings[*var]));
        self.scratch_val.clear();
        self.scratch_val
            .extend(spec.val_vars.iter().map(|var| bindings[*var]));
        if self.scratch_val.is_empty() {
            self.scratch_val.push(Value::stale());
        }
        match mat.entry(self.scratch_key.clone()) {
            Entry::Occupied(mut occupied) => {
                occupied.get_mut().add_row(&self.scratch_val);
            }
            Entry::Vacant(vacant) => {
                let mut buffer = RowBuffer::new(usize::max(spec.val_vars.len(), 1));
                buffer.add_row(&self.scratch_val);
                vacant.insert(buffer);
            }
        }
    }

    fn flush(&mut self, _exec_state: &mut ExecutionState) {}

    fn recur<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(BorrowedLocalState<'a, 'scope, 'exec>, &mut Self) + Send + 'scope,
    ) where
        'rows: 'scope,
    {
        let mut inner: LocalState<'scope, 'exec> = local.clone_state(subset_clone_plan);
        work(inner.borrow_mut(), self);
    }

    fn recur_global_serial<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(BorrowedLocalState<'a, 'scope, 'exec>, &mut Self) + Send + 'scope,
    ) where
        'rows: 'scope,
    {
        let mut inner: LocalState<'scope, 'exec> = local.clone_state(subset_clone_plan);
        work(inner.borrow_mut(), self);
    }

    fn supports_parallel_drain(&self) -> bool {
        false
    }
}

struct ScopedMaterializer<'inner, 'scope, 'exec> {
    scope: &'inner Scope<'scope>,
    retired_states: &'scope RetiredLocalStates<'scope, 'exec>,
    specs: Arc<DenseIdMap<MatId, MatSpec>>,
    materializations: Arc<DenseIdMap<MatId, Arc<DashMap<Vec<Value>, RowBuffer>>>>,
    scratch_key: Vec<Value>,
    scratch_val: Vec<Value>,
}
impl<'scope, 'exec> ActionBuffer<'scope, 'exec, MatId> for ScopedMaterializer<'_, 'scope, 'exec>
where
    'exec: 'scope,
{
    type AsLocal<'a>
        = ScopedMaterializer<'a, 'scope, 'exec>
    where
        'scope: 'a;
    type AsGlobalSerial<'a>
        = SerialScopedMaterializer
    where
        'scope: 'a;

    fn push_bindings(
        &mut self,
        mat_id: MatId,
        bindings: &DenseIdMap<Variable, Value>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope>,
    ) {
        let mat = self.materializations.get(mat_id).expect("invalid mat id");
        let spec = self.specs.get(mat_id).expect("invalid mat id");
        self.scratch_key.clear();
        for key in spec.msg_vars.iter().map(|var| bindings[*var]) {
            self.scratch_key.push(key);
        }
        self.scratch_val.clear();
        for val in spec.val_vars.iter().map(|var| bindings[*var]) {
            self.scratch_val.push(val);
        }
        if self.scratch_val.is_empty() {
            self.scratch_val.push(Value::stale());
        }
        let key = self.scratch_key.clone();
        match mat.entry(key) {
            Entry::Occupied(mut occ) => {
                occ.get_mut().add_row(&self.scratch_val);
            }
            Entry::Vacant(vac) => {
                let mut buffer = RowBuffer::new(usize::max(spec.val_vars.len(), 1));
                buffer.add_row(&self.scratch_val);
                vac.insert(buffer);
            }
        }
    }

    fn flush(&mut self, _exec_state: &mut ExecutionState) {
        // No-op for scoped materializer since we always write to the materialization in-place.
    }

    fn recur<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(
            BorrowedLocalState<'a, 'scope, 'exec>,
            &mut ScopedMaterializer<'a, 'scope, 'exec>,
        ) + Send
        + 'scope,
    ) where
        'rows: 'scope,
    {
        let scope = self.scope;
        let retired_states = self.retired_states;
        let specs = self.specs.clone();
        let materializations = self.materializations.clone();
        let mut inner = local.clone_state(subset_clone_plan);
        // Match the action path: preserve locality by default and rely on
        // private-deque donation when other workers need fallback work.
        scope.spawn_local(move |scope| {
            let mut buf: ScopedMaterializer<'_, 'scope, 'exec> = ScopedMaterializer {
                scope,
                retired_states,
                specs,
                materializations: materializations.clone(),
                scratch_key: Vec::new(),
                scratch_val: Vec::new(),
            };
            work(inner.borrow_mut(), &mut buf);
            retired_states.retire(inner);
        });
    }

    fn recur_global_serial<'local, 'rows>(
        &mut self,
        mut local: BorrowedLocalState<'local, 'rows, 'exec>,
        subset_clone_plan: SubsetClonePlan<'_>,
        _to_exec_state: impl FnMut() -> ExecutionState<'scope> + Send + 'scope,
        work: impl for<'a> FnOnce(BorrowedLocalState<'a, 'scope, 'exec>, &mut SerialScopedMaterializer)
        + Send
        + 'scope,
    ) where
        'rows: 'scope,
    {
        let specs = self.specs.clone();
        let materializations = self.materializations.clone();
        let retired_states = self.retired_states;
        let mut inner = local.clone_state(subset_clone_plan);
        self.scope.spawn_global(move |_| {
            let mut buf = SerialScopedMaterializer::new(specs, materializations);
            work(inner.borrow_mut(), &mut buf);
            retired_states.retire(inner);
        });
    }

    fn supports_global_partition(&self) -> bool {
        true
    }

    fn has_available_parallelism(&self) -> bool {
        self.scope.has_available_parallelism()
    }
}

#[cfg(test)]
#[path = "execute_tests.rs"]
mod top_index_tests;

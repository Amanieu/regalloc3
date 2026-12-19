//! Live range coalescing pass.
//!
//! This pass groups multiple [`Value`]s into a [`ValueSet`] which allows them
//! to be allocated as a single virtual register. The live ranges of `Value`s in
//! a `ValueSet` must not overlap.
//!
//! This allows eliminating moves which would otherwise be needed if two values
//! are allocated to different registers. Specifically we try to merge:
//! - Incoming and outgoing block parameters.
//! - Definitions which reuse an input register.
//! - Values which should be placed in the same register group.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::mem;
use core::ops::Bound;

use brie_tree::BTree;
use smallvec::SmallVec;

use super::live_range::{LiveRangePoint, LiveRangeSegment, ValueSegment};
use super::uses::{UseList, Uses};
use super::value_live_ranges::ValueLiveRanges;
use crate::Stats;
use crate::entity::packed_option::PackedOption;
use crate::entity::{SecondaryMap, SparseMap};
use crate::function::{Block, Function, OperandConstraint, OperandKind, Value, ValueGroup};
use crate::internal::value_live_ranges::ValueSet;
use crate::union_find::UnionFind;

/// Inserting into a sorted vector shifts the suffix on each merge. For long
/// lists this dominates coalescing, especially when merging block parameters.
const TREE_THRESHOLD: usize = 1024;

struct SegmentTree {
    /// Segments in sorted order, keyed by end point.
    segments: BTree<LiveRangePoint, ValueSegment>,

    /// BTree has no length field.
    len: usize,
}

impl SegmentTree {
    /// Checks for overlap with source segments in increasing live-range order.
    fn overlaps_any<'a>(&self, source: impl Iterator<Item = &'a ValueSegment>) -> bool {
        let mut candidate: Option<LiveRangeSegment> = None;
        for segment in source {
            let range = segment.live_range;
            let next = match candidate {
                // All earlier tree segments ended before or at the previous
                // query start, so this is still the first possible overlap.
                Some(next) if next.to > range.from => next,
                _ => {
                    let Some((_, next)) =
                        self.segments.iter_from(Bound::Excluded(range.from)).next()
                    else {
                        return false;
                    };
                    candidate = Some(next.live_range);
                    next.live_range
                }
            };
            if next.from < range.to {
                return true;
            }
        }
        false
    }
}

pub struct Coalescing {
    /// Promoted sets have an empty vector in ValueLiveRanges while this pass
    /// runs. Only promoted sets need a tree and a segment count.
    large_sets: SparseMap<ValueSet, SegmentTree>,

    /// Mapping of `Value` to `ValueSet`.
    ///
    /// Initially we start with a 1-to-1 mapping. As we unify sets, the
    /// index of the set leader in the union-find data structure represents the
    /// `ValueSet` containing all `Value`s in the set.
    set_for_value: UnionFind<Value>,

    /// Scratch space for computing the block ordering by priority.
    blocks_by_priority: Vec<Block>,

    /// For each value, the last `ValueGroup` that it was seen to be part of.
    ///
    /// This is used to merge values that are used together in groups.
    ///
    /// Consider this example:
    /// - inst Def(%0, %1, %2)
    /// - inst Use(%2) Def(%3)
    /// - inst Use(%0, %1, %3)
    ///
    /// We want to merge %2 and %3 so that the same virtual register group can
    /// be used for the 1st and 3rd instructions.
    last_group_for_value: SecondaryMap<Value, PackedOption<ValueGroup>>,
}

impl Coalescing {
    pub fn new() -> Self {
        Self {
            large_sets: SparseMap::new(),
            set_for_value: UnionFind::new(),
            blocks_by_priority: vec![],
            last_group_for_value: SecondaryMap::new(),
        }
    }

    /// Returns the `ValueSet` containing the given `Value`.
    pub fn set_for_value(&self, value: Value) -> ValueSet {
        let leader = self.set_for_value.find_flattened(value);
        ValueSet::new(leader.index())
    }

    /// Runs the coalescing pass to group values into `ValueSet`s.
    pub fn run(
        &mut self,
        func: &impl Function,
        uses: &Uses,
        value_live_ranges: &mut ValueLiveRanges,
        stats: &mut Stats,
    ) {
        self.set_for_value.reset(func.num_values());
        self.large_sets.grow_to(func.num_values());
        self.last_group_for_value
            .clear_and_resize(func.num_values());

        self.compute_block_order(func);

        for i in 0..self.blocks_by_priority.len() {
            self.coalesce_in_block(self.blocks_by_priority[i], func, value_live_ranges, stats);
        }

        // Flatten the table so that later lookups through set_for_value can use
        // the faster find_flattened API.
        self.set_for_value.flatten();

        // Convert any SegmentTree back to a vector.
        while let Some((set, tree)) = self.large_sets.pop() {
            value_live_ranges[set].reserve(tree.len);
            value_live_ranges[set].extend(tree.segments.into_iter().map(|(_, segment)| segment));
        }

        stat!(
            stats,
            value_sets,
            value_live_ranges.all_value_sets().count()
        );

        value_live_ranges.dump(uses);
    }

    /// Computes an ordering of blocks sorted by priority.
    ///
    /// Each merge eliminates the need for one move instruction in the final
    /// program. However a successful merge can cause a future merge to fail
    /// due to interference. Therefore we want to prioritize merges that have
    /// the highest impact:
    ///
    /// * We want to eliminate moves in loops that are executed many times.
    /// * We want to eliminate moves in split critical edge blocks, since it
    ///   allows the entire block to be eliminated with jump threading.
    ///
    /// The heuristic is based on `compareMBBPriority` from LLVM.
    fn compute_block_order(&mut self, func: &impl Function) {
        self.blocks_by_priority.clear();
        self.blocks_by_priority.extend(func.blocks());

        let cmp_freq = |a: Block, b: Block| {
            if func.block_frequency(a) < func.block_frequency(b) {
                Ordering::Less
            } else if func.block_frequency(a) > func.block_frequency(b) {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        };
        let num_connections =
            |block: Block| func.block_succs(block).len() + func.block_preds(block).len();

        self.blocks_by_priority.sort_by(|&a, &b| {
            // Prioritize hot blocks first.
            cmp_freq(a, b)
                .reverse()
                // Prioritize critical edges to enable jump threading.
                .then_with(|| {
                    func.block_is_critical_edge(a)
                        .cmp(&func.block_is_critical_edge(b))
                        .reverse()
                })
                // Prioritize blocks which are more connected in the CFG.
                .then_with(|| num_connections(a).cmp(&num_connections(b)).reverse())
            // Otherwise follow the original block order.
        });
    }

    /// Find pairs of values to merge in the given block.
    ///
    /// We merge pairs where allocating both values to the same register would
    /// eliminate the need for a move instruction.
    fn coalesce_in_block(
        &mut self,
        block: Block,
        func: &impl Function,
        value_live_ranges: &mut ValueLiveRanges,
        stats: &mut Stats,
    ) {
        trace!("Coalescing values in {block}...");

        // Find merge opportunities in instruction operands.
        for inst in func.block_insts(block).iter() {
            let operands = func.inst_operands(inst);
            for &op in operands {
                // Merge the values of output operands that reuse the allocation
                // of an input with that input value.
                if let OperandConstraint::Reuse(idx) = op.constraint() {
                    let use_op = operands[idx];
                    match (op.kind(), use_op.kind()) {
                        (
                            OperandKind::Def(def_value) | OperandKind::EarlyDef(def_value),
                            OperandKind::Use(use_value),
                        ) => {
                            trace!("Reused operand: {use_value} -> {def_value}");
                            if self.coalesce_values(use_value, def_value, value_live_ranges, stats)
                            {
                                stat!(stats, coalesced_tied);
                            } else {
                                stat!(stats, coalesced_failed_tied);
                            }
                        }
                        (
                            OperandKind::DefGroup(def_value_group)
                            | OperandKind::EarlyDefGroup(def_value_group),
                            OperandKind::UseGroup(use_value_group),
                        ) => {
                            for (&def_value, &use_value) in func
                                .value_group_members(def_value_group)
                                .iter()
                                .zip(func.value_group_members(use_value_group))
                            {
                                trace!("Reused group operand: {use_value} -> {def_value}");
                                if self.coalesce_values(
                                    use_value,
                                    def_value,
                                    value_live_ranges,
                                    stats,
                                ) {
                                    stat!(stats, coalesced_tied_group);
                                } else {
                                    stat!(stats, coalesced_failed_tied_group);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                } else if let OperandKind::DefGroup(value_group)
                | OperandKind::EarlyDefGroup(value_group)
                | OperandKind::UseGroup(value_group) = op.kind()
                {
                    // If a value is used in 2 separate group operands, try to
                    // merge all the other group members with each other.
                    let members = func.value_group_members(value_group);
                    for &value in members {
                        if let Some(prev_group) = self.last_group_for_value[value].expand() {
                            let prev_members = func.value_group_members(prev_group);
                            if members.len() != prev_members.len() {
                                continue;
                            }
                            trace!(
                                "Merging groups which both contain {value}: {prev_group} and \
                                 {value_group}"
                            );
                            for (idx, (&value, &prev_value)) in
                                members.iter().zip(prev_members).enumerate()
                            {
                                if value != prev_value {
                                    trace!(
                                        "Merging {prev_group}[{idx}]:{prev_value} and \
                                         {value_group}[{idx}]:{value}"
                                    );
                                    if self.coalesce_values(
                                        value,
                                        prev_value,
                                        value_live_ranges,
                                        stats,
                                    ) {
                                        stat!(stats, coalesced_group);
                                    } else {
                                        stat!(stats, coalesced_failed_group);
                                    }
                                }
                            }
                        }
                        self.last_group_for_value[value] = Some(value_group).into();
                    }
                }
            }
        }

        // Merge matching block parameters.
        if let &[succ] = func.block_succs(block) {
            for (&blockparam_out, &blockparam_in) in func
                .jump_blockparams(block)
                .iter()
                .zip(func.block_params(succ))
            {
                trace!("Block parameter: {blockparam_out} -> {blockparam_in}");
                if self.coalesce_values(blockparam_out, blockparam_in, value_live_ranges, stats) {
                    stat!(stats, coalesced_blockparam);
                } else {
                    stat!(stats, coalesced_failed_blockparam);
                }
            }
        }
    }

    /// Attempts to merge the two given values into the same `ValueSet`.
    ///
    /// Returns whether a merge was performed.
    fn coalesce_values(
        &mut self,
        a: Value,
        b: Value,
        value_live_ranges: &mut ValueLiveRanges,
        stats: &mut Stats,
    ) -> bool {
        trace!("Trying to merge {a} and {b} into the same value set...");

        let mut merged = false;
        self.set_for_value.try_union(a, b, |leader, follower| {
            let leader = ValueSet::new(leader.index());
            let follower = ValueSet::new(follower.index());

            // Check if any of the segments in both sets overlap. This can be
            // done efficiently since the segments are always sorted.
            let mut segments_a = &value_live_ranges[leader][..];
            let mut segments_b = &value_live_ranges[follower][..];

            // Use the vector merge only when both segment lists are nonempty and short.
            if segments_a.is_empty()
                || segments_b.is_empty()
                || segments_a.len() > TREE_THRESHOLD
                || segments_b.len() > TREE_THRESHOLD
            {
                merged =
                    merge_large_sets(&mut self.large_sets, value_live_ranges, leader, follower);
                if merged {
                    stat!(stats, coalesce_slow_path);
                }
                return merged;
            }

            // Fast path if one set of segments are all before/after the other.
            if segments_a[0].live_range.from >= segments_b.last().unwrap().live_range.to {
                trace!("-> fast-path merging {follower} into {leader}");
                stat!(stats, coalesce_fast_path);
                let mut segments = mem::take(&mut value_live_ranges[follower]);
                segments.extend_from_slice(&value_live_ranges[leader]);
                value_live_ranges[leader] = segments;
                merged = true;
                return true;
            } else if segments_b[0].live_range.from >= segments_a.last().unwrap().live_range.to {
                trace!("-> fast-path merging {follower} into {leader}");
                stat!(stats, coalesce_fast_path);
                let segments = mem::take(&mut value_live_ranges[follower]);
                value_live_ranges[leader].extend_from_slice(&segments[..]);
                merged = true;
                return true;
            }

            // Otherwise iterate through the segments in lockstep to figure out
            // if any segments overlap.
            while let (Some(seg_a), Some(seg_b)) = (segments_a.first(), segments_b.first()) {
                if seg_a.live_range.from >= seg_b.live_range.to {
                    segments_b = &segments_b[1..];
                } else if seg_a.live_range.to <= seg_b.live_range.from {
                    segments_a = &segments_a[1..];
                } else {
                    trace!(
                        "-> overlap between {leader} ({}) and {follower} ({})",
                        seg_a.live_range, seg_b.live_range
                    );
                    return false;
                }
            }

            // Move all segments to the unified ValueSet.
            trace!("-> merging {follower} into {leader}");
            stat!(stats, coalesce_slow_path);
            let mut segments_b = mem::take(&mut value_live_ranges[follower]);
            merge(&mut value_live_ranges[leader], &mut segments_b);
            merged = true;
            true
        });
        merged
    }
}

/// Merges the smaller set into the larger one and stores the result under the
/// union-find leader. Only the destination needs a tree.
fn merge_large_sets(
    trees: &mut SparseMap<ValueSet, SegmentTree>,
    ranges: &mut ValueLiveRanges,
    leader: ValueSet,
    follower: ValueSet,
) -> bool {
    // An empty vector indicates either that the segments are held in a
    // SegmentTree or that the set has an empty live range.
    let segment_count = |set: ValueSet| {
        let segments = &ranges[set];
        if segments.is_empty() {
            trees.get(set).map(|tree| tree.len)
        } else {
            Some(segments.len())
        }
    };
    let Some(leader_len) = segment_count(leader) else {
        return false;
    };
    let Some(follower_len) = segment_count(follower) else {
        return false;
    };

    // Use the set with the most segments as the destination.
    let (target, source) = if follower_len > leader_len
        || (follower_len == leader_len && ranges[follower].is_empty() && !ranges[leader].is_empty())
    {
        (follower, leader)
    } else {
        (leader, follower)
    };

    // Convert the destination into a SegmentTree. We leave its SmallVec empty,
    // which indicates the segments are found in the tree instead.
    let mut tree = match trees.remove(target) {
        Some(tree) => tree,
        None => {
            let segments = &mut ranges[target];
            let len = segments.len();
            debug_assert!(len > TREE_THRESHOLD);
            let tree = BTree::from_sorted_iter(segments.iter().map(|&s| (s.live_range.to, s)));
            segments.clear();
            SegmentTree {
                segments: tree,
                len,
            }
        }
    };

    let conflict = match trees.get(source) {
        Some(other) => tree.overlaps_any(other.segments.values()),
        None => tree.overlaps_any(ranges[source].iter()),
    };
    if conflict {
        // A rejected merge leaves the tree with its original set.
        trees.insert_unique(target, tree);
        false
    } else {
        if let Some(other) = trees.remove(source) {
            tree.len += other.len;
            tree.segments.extend(other.segments);
        } else {
            let segments = mem::take(&mut ranges[source]);
            tree.len += segments.len();
            tree.segments
                .extend(segments.into_iter().map(|s| (s.live_range.to, s)));
        }
        trees.insert_unique(leader, tree);
        true
    }
}

/// Merges two sorted segment lists into `a`, reusing the larger list's storage.
#[inline]
fn merge(a: &mut SmallVec<[ValueSegment; 4]>, b: &mut SmallVec<[ValueSegment; 4]>) {
    if a.len() < b.len() {
        mem::swap(a, b);
    }

    if let &[segment] = &b[..] {
        // Fast path if one list only has a single segment.
        let index = a.partition_point(|s| s.live_range.from < segment.live_range.from);
        a.insert(index, segment);
    } else {
        let mut a_len = a.len();

        // Grow the destination vector to be large enough to hold all segments.
        let empty = ValueSegment {
            live_range: LiveRangeSegment {
                from: LiveRangePoint { bits: 0 },
                to: LiveRangePoint { bits: 0 },
            },
            use_list: UseList::empty(),
            value: Value::new(0),
        };
        a.resize(a_len + b.len(), empty);

        // Iterate backwards over every element in b.
        for (index, &segment) in b.iter().enumerate().rev() {
            // Find where this element belongs in the remaining prefix of a.
            let insert =
                a[..a_len].partition_point(|s| s.live_range.from < segment.live_range.from);

            // Move the remaining elements of a at or after insert to their
            // final positions, leaving room for this element and the index
            // earlier elements of b.
            a.copy_within(insert..a_len, insert + index + 1);

            // Place this element after the insert earlier elements of a and the
            // index earlier elements of b.
            a[insert + index] = segment;

            // Only the prefix before insert remains to be merged.
            a_len = insert;
        }
    }

    debug_assert!(a.is_sorted_by_key(|seg| seg.live_range.from));
    debug_assert!(a.is_sorted_by_key(|seg| seg.live_range.to));
}

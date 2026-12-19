//! Dead spill elimination pass.
//!
//! Move optimization will modify instruction operands and edit to source values
//! from registers instead of spill slots, which may in turn cause writes to
//! these spill slots to become dead.
//!
//! This pass performs a backwards dataflow liveness analysis to find all
//! spill slots that are never read. Any edits writing to these locations are
//! then removed.

use alloc::collections::BinaryHeap;
use core::debug_assert_matches;

use super::allocations::Allocations;
use super::move_resolver::{Edit, MoveResolver};
use crate::Stats;
use crate::entity::{EntitySet, SecondaryMap};
use crate::function::{Block, Function, Inst, OperandKind};
use crate::output::{Allocation, AllocationKind, SpillSlot};

pub struct DeadSpillElimination {
    /// Whether the pass ran for the current function.
    ///
    /// If the pass is disabled then we know all spill slots are still live, and
    /// none of the fields below need to be updated.
    enabled: bool,

    /// Slots written by instructions or surviving edits in the final pass.
    used_spillslots: EntitySet<SpillSlot>,

    /// Spill slots that are live at the end of each block.
    block_live_out: SecondaryMap<Block, EntitySet<SpillSlot>>,

    /// Current liveness used by `process_block` as it scans backwards.
    live: EntitySet<SpillSlot>,

    /// Queue of blocks that need to be pre-processed.
    ///
    /// For faster convergence, we always pre-process the higher-index blocks
    /// first.
    blocks_to_process: BinaryHeap<Block>,

    /// Set of blocks in `blocks_to_process`.
    blocks_in_queue: EntitySet<Block>,
}

impl DeadSpillElimination {
    pub fn new() -> Self {
        Self {
            enabled: false,
            used_spillslots: EntitySet::new(),
            block_live_out: SecondaryMap::new(),
            blocks_to_process: BinaryHeap::new(),
            blocks_in_queue: EntitySet::new(),
            live: EntitySet::new(),
        }
    }

    /// Whether an allocated slot still needs storage.
    #[inline]
    pub fn is_spillslot_used(&self, slot: SpillSlot) -> bool {
        !self.enabled || self.used_spillslots.contains(slot)
    }

    pub fn run(
        &mut self,
        move_resolver: &mut MoveResolver,
        num_spillslots: usize,
        allocations: &Allocations,
        stats: &mut Stats,
        func: &impl Function,
        enabled: bool,
    ) {
        self.enabled = enabled;
        if !enabled {
            // Move optimization only eliminates redundant writes, so every
            // allocated slot still needs storage.
            stat!(stats, final_spillslots, num_spillslots);
            return;
        }

        self.used_spillslots.clear_and_resize(num_spillslots);
        if num_spillslots == 0 {
            return;
        }

        // Initialize all spillslots to dead while preserving existing
        // allocations if available.
        self.block_live_out
            .grow_to_with(func.num_blocks(), EntitySet::new);
        for live_out in self.block_live_out.values_mut().take(func.num_blocks()) {
            live_out.clear_and_resize(num_spillslots);
        }
        self.live.resize(num_spillslots);

        // Start by inserting all blocks into the queue.
        self.blocks_to_process.clear();
        self.blocks_in_queue.clear_and_resize(func.num_blocks());
        self.blocks_to_process.extend(func.blocks());
        self.blocks_in_queue.extend(func.blocks());

        // Propagate liveness through blocks until it converges.
        while let Some(block) = self.blocks_to_process.pop() {
            self.blocks_in_queue.remove(block);
            trace!("Pre-processing {block}...");
            self.process_block(block, move_resolver, allocations, stats, func, false);
            self.propagate_to_preds(block, func);
        }

        // Remove dead edits and record spill slots that still need storage.
        for block in func.blocks().rev() {
            trace!("Optimizing {block}...");
            self.process_block(block, move_resolver, allocations, stats, func, true);
        }
        stat!(stats, final_spillslots, self.used_spillslots.count());
    }

    /// Unions our live-in into predecessors' live-out and re-queues any blocks
    /// whose live-out has changed.
    fn propagate_to_preds(&mut self, block: Block, func: &impl Function) {
        let live_count = self.live.count();
        for &pred in func.block_preds(block) {
            if self.block_live_out[pred].union(&self.live) {
                trace!("Propagating {live_count} live spill slots from {block} to {pred}");
                if !self.blocks_in_queue.contains(pred) {
                    trace!("Queueing {pred} for dead spill liveness");
                    self.blocks_to_process.push(pred);
                    self.blocks_in_queue.insert(pred);
                }
            }
        }
    }

    fn process_block(
        &mut self,
        block: Block,
        move_resolver: &mut MoveResolver,
        allocations: &Allocations,
        stats: &mut Stats,
        func: &impl Function,
        final_pass: bool,
    ) {
        self.live.clone_from(&self.block_live_out[block]);
        trace!("Live-out at end of {block}: {:?}", self.live);

        let insts = func.block_insts(block);
        let mut edits = move_resolver.edits_to_mut(insts.to);

        // Process instructions within the block in reverse.
        for inst in insts.iter().rev() {
            self.process_inst(inst, allocations, func, final_pass);

            // Process any edits located before this instruction.
            while let Some(last) = edits.last_mut() {
                if last.0 < inst {
                    break;
                }

                if let Some(edit) = last.1 {
                    if !self.process_edit(edit, allocations, final_pass) && final_pass {
                        trace!("Eliminating dead spill at {}: {edit}", last.0);

                        // Edits are only removed on the final pass when we are
                        // sure of the liveness.
                        last.1 = None;

                        match edit {
                            Edit::Move { .. } => stat!(stats, eliminated_dead_spill),
                            Edit::EmergencySpill { .. } | Edit::EmergencyReload { .. } => {}
                            Edit::Rematerialize { .. } | Edit::IndirectRematerialize { .. } => {
                                stat!(stats, eliminated_dead_remat);
                            }
                        }
                    }
                }

                edits.split_off_last_mut();
            }
        }

        trace!("Live-in at start of {block}: {:?}", self.live);
    }

    fn process_inst(
        &mut self,
        inst: Inst,
        allocations: &Allocations,
        func: &impl Function,
        final_pass: bool,
    ) {
        trace!("Processing {inst}");
        let operands = func.inst_operands(inst);
        let operand_allocs = allocations.inst_allocations(inst);

        // Process definitions before uses in case they share an allocation.
        for (&op, &alloc) in operands.iter().zip(operand_allocs) {
            match op.kind() {
                OperandKind::Def(_) | OperandKind::EarlyDef(_) => {
                    self.handle_live_write(alloc, final_pass);
                }
                OperandKind::DefGroup(_) | OperandKind::EarlyDefGroup(_) => {
                    debug_assert_matches!(alloc.kind(), AllocationKind::PhysReg(_));
                }
                OperandKind::Use(_) | OperandKind::UseGroup(_) | OperandKind::NonAllocatable => {}
            }
        }

        for (&op, &alloc) in operands.iter().zip(operand_allocs) {
            match op.kind() {
                OperandKind::Use(_) => self.mark_live(alloc),
                OperandKind::UseGroup(_) => {
                    debug_assert_matches!(alloc.kind(), AllocationKind::PhysReg(_));
                }
                OperandKind::Def(_)
                | OperandKind::EarlyDef(_)
                | OperandKind::DefGroup(_)
                | OperandKind::EarlyDefGroup(_)
                | OperandKind::NonAllocatable => {}
            }
        }
    }

    /// Returns false if the edit is dead and can be removed.
    fn process_edit(&mut self, edit: Edit, allocations: &Allocations, final_pass: bool) -> bool {
        trace!("Processing edit {edit}");
        match edit {
            Edit::Move { to, from, value: _ } => {
                if !self.is_live(to) {
                    return false;
                }
                self.handle_live_write(to, final_pass);
                self.mark_live(from);
            }
            Edit::Rematerialize { to, value: _ } => {
                if !self.is_live(to) {
                    return false;
                }
                self.handle_live_write(to, final_pass);
            }
            Edit::IndirectRematerialize {
                to,
                value: _,
                inputs,
            } => {
                if !self.is_live(to) {
                    return false;
                }
                self.handle_live_write(to, final_pass);
                for &input in inputs.as_slice(&allocations.remat_inputs) {
                    // Inputs can only have Use/UseGroup/NonAllocatable inputs,
                    // and only the first can resolve to spillslots.
                    self.mark_live(input);
                }
            }
            Edit::EmergencyReload { to, from } => {
                self.handle_live_write(Allocation::reg(to), final_pass);
                self.mark_live(Allocation::spillslot(from));
            }
            Edit::EmergencySpill { to, from } => {
                self.handle_live_write(Allocation::spillslot(to), final_pass);
                self.mark_live(Allocation::reg(from));
            }
        }
        true
    }

    fn is_live(&self, alloc: Allocation) -> bool {
        match alloc.kind() {
            // We don't track register liveness in this pass.
            AllocationKind::PhysReg(_) => true,
            AllocationKind::SpillSlot(slot) => self.live.contains(slot),
        }
    }

    fn mark_live(&mut self, alloc: Allocation) {
        if let AllocationKind::SpillSlot(slot) = alloc.kind() {
            self.live.insert(slot);
        }
    }

    fn handle_live_write(&mut self, alloc: Allocation, final_pass: bool) {
        if let AllocationKind::SpillSlot(slot) = alloc.kind() {
            self.live.remove(slot);
            // Record all spillslots that are actually written to.
            if final_pass {
                self.used_spillslots.insert(slot);
            }
        }
    }
}

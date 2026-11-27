//! Hints for live ranges that are linked to a fixed-def or fixed-use.
//!
//! Fixed-def and fixed-use constraints are represented internally as a fixed
//! reservation which is connected to the rest of a value's live range with an
//! implicit copy. To minimize copies, we prefer allocating live ranges linked
//! to a fixed def/use to that fixed register.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use super::live_range::LiveRangeSegment;
use crate::RegAllocError;
use crate::function::{Function, Inst, TerminatorKind, Value};
use crate::reginfo::PhysReg;

/// Key used for sorting hints so that we can easily retrieve a range of keys
/// for a value.
///
/// This encodes whether the hint is from an incoming value or an outgoing one,
/// which is useful because at the start of a segment we only want to consider
/// incoming value and at the end only outgoing values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct HintKey {
    /// Bit-pack in 64 bits.
    ///
    /// value:32 inst:31 pos:1
    bits: u64,
}

impl fmt::Display for HintKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = self.value();
        let inst = Inst::new((self.bits >> 1) as usize & 0x7fffffff);
        let pos = if self.bits & 1 == 0 { "out" } else { "in" };
        write!(f, "{value} at {inst}-{pos}")
    }
}

impl HintKey {
    fn value(self) -> Value {
        Value::new((self.bits >> 32) as usize)
    }

    /// A hint about an incoming value at the given instruction boundary.
    pub fn incoming(value: Value, inst: Inst) -> Self {
        Self {
            bits: ((value.index() as u64) << 32) | ((inst.index() as u64) << 1) | 1,
        }
    }

    /// A hint about an outgoing value at the given instruction boundary.
    pub fn outgoing(value: Value, inst: Inst) -> Self {
        Self {
            bits: ((value.index() as u64) << 32) | ((inst.index() as u64) << 1),
        }
    }
}

#[derive(Debug)]
pub struct Hint {
    key: HintKey,
    pub reg: PhysReg,
    pub weight: f32,
}

impl fmt::Display for Hint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}) for {}", self.reg, self.weight, self.key)
    }
}

/// Fixed register hints.
pub struct Hints {
    hints: Vec<Hint>,
    /// Start offset in the sorted hints for each value.
    offsets: Vec<u32>,
}

impl Hints {
    pub fn new() -> Self {
        Self {
            hints: vec![],
            offsets: vec![],
        }
    }

    pub fn clear(&mut self) {
        self.hints.clear();
    }

    /// Records a fixed definition at the given instruction.
    ///
    /// This adds an incoming fixed register hint at all successor instructions.
    pub fn add_fixed_def(&mut self, value: Value, inst: Inst, reg: PhysReg, func: &impl Function) {
        let block = func.inst_block(inst);
        if let Some(kind) = func.terminator_kind(inst) {
            let succs = func.block_succs(block);
            for &succ in succs {
                self.hints.push(Hint {
                    key: HintKey::incoming(value, func.block_insts(succ).from),
                    reg,
                    weight: func.block_frequency(if kind == TerminatorKind::Jump {
                        block
                    } else {
                        succ
                    }),
                });
            }
        } else {
            self.hints.push(Hint {
                key: HintKey::incoming(value, inst.next()),
                reg,
                weight: func.block_frequency(block),
            });
        }
    }

    /// Records a fixed use at the given instruction.
    ///
    /// This adds an outgoing fixed register hint at all predecessor instructions.
    ///
    /// If this use is at the first instruction of a block then `blockparam_idx`
    /// should indicate whether this is a block parameter.
    pub fn add_fixed_use(
        &mut self,
        value: Value,
        inst: Inst,
        reg: PhysReg,
        blockparam_idx: Option<u32>,
        func: &impl Function,
    ) {
        let block = func.inst_block(inst);
        if inst == func.block_insts(block).from {
            let preds = func.block_preds(block);
            let is_jump = preds.len() > 1;
            for &pred in preds {
                let value = if let Some(idx) = blockparam_idx {
                    func.jump_blockparams(pred)[idx as usize]
                } else {
                    value
                };
                self.hints.push(Hint {
                    key: HintKey::outgoing(value, func.block_insts(pred).to),
                    reg,
                    weight: func.block_frequency(if is_jump { pred } else { block }),
                });
            }
        } else {
            self.hints.push(Hint {
                key: HintKey::outgoing(value, inst),
                reg,
                weight: func.block_frequency(block),
            });
        }
    }

    /// Sorts hints so that they can be efficiently queried by
    /// `hints_for_segment`.
    pub fn sort_hints(&mut self, num_values: usize) -> Result<(), RegAllocError> {
        let num_hints =
            u32::try_from(self.hints.len()).map_err(|_| RegAllocError::FunctionTooBig)?;
        self.hints.sort_unstable_by_key(|hint| hint.key);

        // Value is the high part of the key, so all hints for a value are
        // contiguous. Values skipped between runs get an empty slice.
        self.offsets.clear();
        self.offsets.reserve(num_values);
        for (i, hint) in self.hints.iter().enumerate() {
            let value = hint.key.value().index();
            if value >= self.offsets.len() {
                self.offsets.resize(value + 1, i as u32);
            }
        }
        self.offsets.resize(num_values, num_hints);

        trace!("Fixed register hints:");
        for hint in &self.hints {
            trace!("- {hint}");
        }
        Ok(())
    }

    pub fn hints_for_value(&self, value: Value) -> &[Hint] {
        let i = value.index();
        let start = self.offsets[i] as usize;
        let end = self
            .offsets
            .get(i + 1)
            .map(|&offset| offset as usize)
            .unwrap_or(self.hints.len());
        &self.hints[start..end]
    }

    /// Returns an iterator over all the fixed-register hints covered by the
    /// given live range segment.
    pub fn hints_for_segment(
        &self,
        value: Value,
        seg: LiveRangeSegment,
    ) -> impl Iterator<Item = &Hint> + '_ {
        hints_for_segment(self.hints_for_value(value), value, seg)
    }

    /// Given a live range split, returns whether the left and right sides of
    /// the split still have a fixed register hint.
    pub fn hints_for_split(
        &self,
        value: Value,
        seg: LiveRangeSegment,
        split_at: Inst,
    ) -> (bool, bool) {
        let start = HintKey::incoming(value, seg.from.inst());
        let end = HintKey::outgoing(value, seg.to.round_to_next_inst().inst());
        let mid_key = HintKey::incoming(value, split_at);
        let hints = self.hints_for_value(value);
        let mid = hints.partition_point(|hint| hint.key < mid_key);
        let first = mid != 0 && hints[mid - 1].key >= start;
        let second = hints.get(mid).is_some_and(|hint| hint.key <= end);
        (first, second)
    }
}

/// Filters a single value's sorted hints to the given segment.
pub fn hints_for_segment(
    hints: &[Hint],
    value: Value,
    seg: LiveRangeSegment,
) -> impl Iterator<Item = &Hint> {
    let start = HintKey::incoming(value, seg.from.inst());
    let end = HintKey::outgoing(value, seg.to.round_to_next_inst().inst());
    let from = hints.partition_point(|hint| hint.key < start);
    hints[from..].iter().take_while(move |hint| hint.key <= end)
}

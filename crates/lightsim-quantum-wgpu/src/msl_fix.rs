//! A rewrite of the naga IR before MSL is written from it.
//!
//! naga's MSL writer emits a loop's `continuing` block and its `break_if`
//! condition at the top of the next iteration (`if (!loop_init) { ... }`),
//! textually before the body. Expressions of the body that they refer to
//! are not declared at that point, so the writer re-emits them inline, and
//! an inlined load of a local variable reads its value after the
//! `continuing` block has stored to it. The SPIR-V frontend produces exactly
//! that shape for every loop rust-gpu emits (`break_if: !cond`, `cond`
//! computed in the body from the loop's phi variables), so every
//! `while` loop of the kernels exits one iteration late on Metal (measured:
//! wrong permanents, SLOS levels and recurrences on an M1 Pro, while the
//! same IR written back as SPIR-V runs correctly on Vulkan).
//!
//! A second rewrite moves `continuing` to the end of the body when the
//! body has no other `continue`, which drops the `loop_init` gate.
//!
//! The fix spills each body expression that a `continuing` block or a
//! `break_if` refers to into a fresh local variable, stored right after the
//! body evaluates it and loaded again at the start of `continuing`; the
//! condition is rebuilt on the loaded value. Semantics are unchanged.

use naga::{Block, Expression, Function, Handle, LocalVariable, Module, Span, Statement, Type};

/// Is `h` emitted somewhere inside `block` (nested blocks included)?
fn emitted_in(block: &Block, h: Handle<Expression>) -> bool {
    block.iter().any(|s| match s {
        Statement::Emit(r) => r.clone().any(|x| x == h),
        Statement::Block(b) => emitted_in(b, h),
        Statement::If { accept, reject, .. } => emitted_in(accept, h) || emitted_in(reject, h),
        Statement::Loop {
            body, continuing, ..
        } => emitted_in(body, h) || emitted_in(continuing, h),
        Statement::Switch { cases, .. } => cases.iter().any(|c| emitted_in(&c.body, h)),
        _ => false,
    })
}

/// Insert `stmt` right after the Emit statement of `block` (searched
/// recursively) that evaluates `h`. Returns whether it was placed.
fn insert_after_emit(block: &mut Block, h: Handle<Expression>, stmt: &Statement) -> bool {
    let mut at = None;
    for (i, s) in block.iter_mut().enumerate() {
        let placed = match s {
            Statement::Emit(r) => {
                if r.clone().any(|x| x == h) {
                    at = Some(i + 1);
                    break;
                }
                false
            }
            Statement::Block(b) => insert_after_emit(b, h, stmt),
            Statement::If { accept, reject, .. } => {
                insert_after_emit(accept, h, stmt) || insert_after_emit(reject, h, stmt)
            }
            Statement::Loop {
                body, continuing, ..
            } => insert_after_emit(body, h, stmt) || insert_after_emit(continuing, h, stmt),
            Statement::Switch { cases, .. } => cases
                .iter_mut()
                .any(|c| insert_after_emit(&mut c.body, h, stmt)),
            _ => false,
        };
        if placed {
            return true;
        }
    }
    if let Some(i) = at {
        block.splice(i..i, Block::from_vec(vec![stmt.clone()]));
        return true;
    }
    false
}

/// What a loop needs: the body expressions referred to from `continuing`
/// (Store values) and from `break_if` (directly or as the operand(s) of a
/// unary or binary expression emitted in `continuing`).
struct Plan {
    spills: Vec<Handle<Expression>>,
}

struct Ctx<'a> {
    types: &'a mut naga::UniqueArena<Type>,
    tys: &'a [naga::proc::TypeResolution],
}

impl Ctx<'_> {
    fn type_of(&mut self, h: Handle<Expression>) -> Handle<Type> {
        match &self.tys[h.index()] {
            naga::proc::TypeResolution::Handle(t) => *t,
            naga::proc::TypeResolution::Value(inner) => self.types.insert(
                Type {
                    name: None,
                    inner: inner.clone(),
                },
                Span::UNDEFINED,
            ),
        }
    }
}

fn fix_block(f: &mut Function, block: &mut Block, ctx: &mut Ctx, count: &mut usize) {
    for s in block.iter_mut() {
        match s {
            Statement::Block(b) => fix_block(f, b, ctx, count),
            Statement::If { accept, reject, .. } => {
                fix_block(f, accept, ctx, count);
                fix_block(f, reject, ctx, count);
            }
            Statement::Switch { cases, .. } => {
                for c in cases.iter_mut() {
                    fix_block(f, &mut c.body, ctx, count);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                fix_block(f, body, ctx, count);
                fix_block(f, continuing, ctx, count);
                fix_loop(f, body, continuing, break_if, ctx, count);
                inline_continuing(body, continuing, break_if);
            }
            _ => {}
        }
    }
}

fn fix_loop(
    f: &mut Function,
    body: &mut Block,
    continuing: &mut Block,
    break_if: &mut Option<Handle<Expression>>,
    ctx: &mut Ctx,
    count: &mut usize,
) {
    // what to spill
    let mut plan = Plan { spills: vec![] };
    let want = |h: Handle<Expression>, plan: &mut Plan| {
        if emitted_in(body, h) && !plan.spills.contains(&h) {
            plan.spills.push(h);
        }
    };
    for s in continuing.iter() {
        if let Statement::Store { value, .. } = s {
            want(*value, &mut plan);
        }
    }
    // the condition: emitted in the body, or a unary / binary expression of
    // the continuing block over body expressions
    enum Cond {
        None,
        Direct(Handle<Expression>),
        Unary(naga::UnaryOperator, Handle<Expression>),
        Binary(naga::BinaryOperator, Handle<Expression>, Handle<Expression>),
    }
    let mut cond = Cond::None;
    if let Some(b) = *break_if {
        if emitted_in(body, b) {
            want(b, &mut plan);
            cond = Cond::Direct(b);
        } else if emitted_in(continuing, b) {
            match f.expressions[b] {
                Expression::Unary { op, expr } if emitted_in(body, expr) => {
                    want(expr, &mut plan);
                    cond = Cond::Unary(op, expr);
                }
                Expression::Binary { op, left, right }
                    if emitted_in(body, left) || emitted_in(body, right) =>
                {
                    want(left, &mut plan);
                    want(right, &mut plan);
                    cond = Cond::Binary(op, left, right);
                }
                _ => {}
            }
        }
    }
    if plan.spills.is_empty() {
        return;
    }
    // locals and their pointer expressions, then the loads (contiguous)
    let mut ptrs = vec![];
    for &h in &plan.spills {
        let ty = ctx.type_of(h);
        let lv = f.local_variables.append(
            LocalVariable {
                name: Some(format!("spill_{}", *count)),
                ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        *count += 1;
        ptrs.push(
            f.expressions
                .append(Expression::LocalVariable(lv), Span::UNDEFINED),
        );
    }
    let mut loads = vec![];
    for &p in &ptrs {
        loads.push(
            f.expressions
                .append(Expression::Load { pointer: p }, Span::UNDEFINED),
        );
    }
    let load_of = |h: Handle<Expression>| -> Handle<Expression> {
        match plan.spills.iter().position(|&x| x == h) {
            Some(i) => loads[i],
            None => h,
        }
    };
    let new_cond = match cond {
        Cond::None => None,
        Cond::Direct(b) => Some(load_of(b)),
        Cond::Unary(op, e) => Some(f.expressions.append(
            Expression::Unary {
                op,
                expr: load_of(e),
            },
            Span::UNDEFINED,
        )),
        Cond::Binary(op, l, r) => Some(f.expressions.append(
            Expression::Binary {
                op,
                left: load_of(l),
                right: load_of(r),
            },
            Span::UNDEFINED,
        )),
    };
    let first = loads[0];
    let last = new_cond
        .filter(|&c| c.index() > loads[loads.len() - 1].index())
        .unwrap_or(loads[loads.len() - 1]);
    // stores after the body evaluates each spilled expression
    for (&h, &p) in plan.spills.iter().zip(&ptrs) {
        let st = Statement::Store {
            pointer: p,
            value: h,
        };
        let placed = insert_after_emit(body, h, &st);
        debug_assert!(placed, "a spilled expression is emitted in the body");
    }
    // continuing: the loads (and the rebuilt condition) first, Store values replaced
    for s in continuing.iter_mut() {
        if let Statement::Store { value, .. } = s {
            *value = load_of(*value);
        }
    }
    continuing.splice(
        0..0,
        Block::from_vec(vec![Statement::Emit(naga::Range::new_from_bounds(
            first, last,
        ))]),
    );
    if let Some(c) = new_cond {
        *break_if = Some(c);
    }
}

/// Does `block` hold a `continue` of the enclosing loop (nested loops'
/// own excluded)?
fn has_continue(block: &Block) -> bool {
    block.iter().any(|s| match s {
        Statement::Continue => true,
        Statement::Block(b) => has_continue(b),
        Statement::If { accept, reject, .. } => has_continue(accept) || has_continue(reject),
        Statement::Switch { cases, .. } => cases.iter().any(|c| has_continue(&c.body)),
        _ => false,
    })
}

/// When the body's only `continue` is its last statement, move the
/// `continuing` block and the `break_if` test to the end of the body
/// (`while (true) { body; continuing; if (c) break; }`): the same
/// semantics without the `loop_init` gate the MSL writer emits, which the
/// Metal compiler optimises poorly (measured: a loop of independent fused
/// multiply-adds at 0.57 Tflop/s gated, against 1.9 for the same loop
/// written by hand, on an M1 Pro).
fn inline_continuing(
    body: &mut Block,
    continuing: &mut Block,
    break_if: &mut Option<Handle<Expression>>,
) {
    if continuing.is_empty() && break_if.is_none() {
        return;
    }
    let n = body.len();
    if n == 0 || !matches!(body[n - 1], Statement::Continue) {
        return;
    }
    let mut head = std::mem::take(body);
    head.cull(n - 1..);
    if has_continue(&head) {
        head.push(Statement::Continue, Span::UNDEFINED);
        *body = head;
        return;
    }
    head.append(continuing);
    if let Some(c) = break_if.take() {
        head.push(
            Statement::If {
                condition: c,
                accept: Block::from_vec(vec![Statement::Break]),
                reject: Block::new(),
            },
            Span::UNDEFINED,
        );
    }
    *body = head;
}

/// Apply the rewrite to every function of `module` (types from `info`, the
/// validation of the unmodified module). Returns the number of spilled
/// expressions.
pub fn fix_loops(module: &mut Module, info: &naga::valid::ModuleInfo) -> usize {
    let mut count = 0;
    let handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    for h in handles {
        let tys: Vec<naga::proc::TypeResolution> = module.functions[h]
            .expressions
            .iter()
            .map(|(e, _)| info[h][e].ty.clone())
            .collect();
        let mut f = std::mem::take(&mut module.functions[h]);
        let mut body = std::mem::take(&mut f.body);
        let mut ctx = Ctx {
            types: &mut module.types,
            tys: &tys,
        };
        fix_block(&mut f, &mut body, &mut ctx, &mut count);
        f.body = body;
        module.functions[h] = f;
    }
    for i in 0..module.entry_points.len() {
        let fi = info.get_entry_point(i);
        let tys: Vec<naga::proc::TypeResolution> = module.entry_points[i]
            .function
            .expressions
            .iter()
            .map(|(e, _)| fi[e].ty.clone())
            .collect();
        let mut f = std::mem::take(&mut module.entry_points[i].function);
        let mut body = std::mem::take(&mut f.body);
        let mut ctx = Ctx {
            types: &mut module.types,
            tys: &tys,
        };
        fix_block(&mut f, &mut body, &mut ctx, &mut count);
        f.body = body;
        module.entry_points[i].function = f;
    }
    count
}

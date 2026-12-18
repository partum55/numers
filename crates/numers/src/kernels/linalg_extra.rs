//! Einstein summation parsing and contraction paths.

use std::collections::BTreeSet;

use crate::{Error, Result};

/// Matrix norm order for `matrix_norm` and `cond`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixNormOrd {
    Fro,
    Nuc,
    P1,
    Neg1,
    P2,
    Neg2,
    Inf,
    NegInf,
}

/// Contraction optimization strategy for `einsum` and [`einsum_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EinsumOptimize {
    None,
    Greedy,
    Optimal,
}

/// Contraction path and formatted report from [`einsum_path`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumPath {
    pub steps: Vec<Vec<usize>>,
    pub report: String,
}

/// Parsed Einstein summation specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EinsumSpec {
    pub inputs: Vec<Vec<usize>>,
    pub output: Vec<usize>,
    pub dim_sizes: Vec<usize>,
    pub label_chars: Vec<char>,
    pub input_strs: Vec<String>,
    pub output_str: String,
}

// =========================================================================
// Einstein summation (`einsum` and `einsum_path`)
// =========================================================================

/// The letters of `term` before and after its ellipsis; `place` ends the messages.
fn parse_term_chars(term: &str, place: &str) -> Result<(Vec<char>, Vec<char>, bool)> {
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut saw_ellipsis = false;
    let bytes = term.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c == ' ' || c == '\t' {
            i += 1;
            continue;
        }
        if c == '.' {
            if bytes.get(i..i + 3) != Some(b"...") || saw_ellipsis {
                return Err(Error::Value(format!(
                    "einstein sum subscripts string contains a '.' that is not part of an ellipsis \
                     ('...') {place}"
                )));
            }
            saw_ellipsis = true;
            i += 3;
            continue;
        }
        if !c.is_ascii_alphabetic() {
            return Err(Error::Value(format!(
                "invalid subscript '{c}' in einstein sum subscripts string, subscripts must be \
                 letters"
            )));
        }
        if saw_ellipsis {
            right.push(c);
        } else {
            left.push(c);
        }
        i += 1;
    }
    Ok((left, right, saw_ellipsis))
}

/// Parses an explicit or implicit subscript string against `shapes`.
pub fn parse_subscripts(subscripts: &str, shapes: &[&[usize]]) -> Result<EinsumSpec> {
    let (lhs, rhs_opt) = match subscripts.split_once("->") {
        Some((l, r)) => {
            if r.contains("->") {
                return Err(Error::value("Subscripts can only contain one '->'."));
            }
            (l, Some(r))
        }
        None => (subscripts, None),
    };
    let terms: Vec<&str> = lhs.split(',').collect();
    if shapes.is_empty() {
        return Err(Error::value(
            "must specify the einstein sum subscripts string and at least one operand",
        ));
    }
    if terms.len() != shapes.len() {
        let (what, than) = if terms.len() > shapes.len() {
            ("fewer", "than specified in the subscripts string")
        } else {
            ("more", "than specified in the subscripts string")
        };
        return Err(Error::Value(format!(
            "{what} operands provided to einstein sum function {than}"
        )));
    }

    let mut parsed_terms = Vec::with_capacity(terms.len());
    let mut ell_shapes: Vec<&[usize]> = Vec::new();
    let mut max_ell = 0usize;
    for (i, (t, &sh)) in terms.iter().zip(shapes).enumerate() {
        let (l, r, has_ell) = parse_term_chars(t, &format!("in operand {i}"))?;
        let explicit_len = l.len() + r.len();
        if sh.len() < explicit_len {
            return Err(Error::Value(format!(
                "einstein sum subscripts string contains too many subscripts for operand {i}"
            )));
        }
        if has_ell {
            let ell_nd = sh.len() - explicit_len;
            max_ell = max_ell.max(ell_nd);
            ell_shapes.push(&sh[l.len()..l.len() + ell_nd]);
        } else {
            if sh.len() != explicit_len {
                return Err(Error::Value(format!(
                    "operand has more dimensions than subscripts given in einstein sum, but no \
                     '...' ellipsis provided to broadcast the extra dimensions. (operand {i})"
                )));
            }
            ell_shapes.push(&[]);
        }
        parsed_terms.push((l, r, has_ell));
    }

    // Broadcast ellipsis dimensions across all terms with `...`.
    let mut ell_dims = vec![1usize; max_ell];
    for es in &ell_shapes {
        let lead = max_ell - es.len();
        for (d, &sz) in ell_dims[lead..].iter_mut().zip(*es) {
            if *d == 1 {
                *d = sz;
            } else if sz != 1 && sz != *d {
                return Err(Error::ShapeMismatch);
            }
        }
    }

    // Assign label IDs: first `max_ell` IDs for ellipsis dims, then ASCII letters in appearance order.
    let mut dim_sizes = ell_dims;
    let mut label_chars = vec!['.'; max_ell];
    let mut char_to_id = [usize::MAX; 128];
    let mut char_counts = [0usize; 128];
    let mut inputs = Vec::with_capacity(shapes.len());
    let mut input_strs = Vec::with_capacity(shapes.len());

    for (idx, ((l, r, has_ell), &sh)) in parsed_terms.iter().zip(shapes).enumerate() {
        let ell_nd = ell_shapes[idx].len();
        let ell_offset = max_ell - ell_nd;
        let mut ids = Vec::with_capacity(l.len() + ell_nd + r.len());
        let mut s = String::new();
        for (pos, &ch) in l.iter().enumerate() {
            let sz = sh[pos];
            let id = intern_char_label(ch, sz, &mut char_to_id, &mut dim_sizes, &mut label_chars)?;
            char_counts[ch as usize] += 1;
            ids.push(id);
            s.push(ch);
        }
        if *has_ell {
            s.push_str("...");
            for (d, &sz) in ell_shapes[idx].iter().enumerate().take(ell_nd) {
                let id = ell_offset + d;
                if sz != 1 && dim_sizes[id] != 1 && sz != dim_sizes[id] {
                    return Err(Error::ShapeMismatch);
                }
                ids.push(id);
            }
        }
        for (pos, &ch) in r.iter().enumerate() {
            let sz = sh[l.len() + ell_nd + pos];
            let id = intern_char_label(ch, sz, &mut char_to_id, &mut dim_sizes, &mut label_chars)?;
            char_counts[ch as usize] += 1;
            ids.push(id);
            s.push(ch);
        }
        for (i, id) in ids.iter().enumerate() {
            let first = ids.iter().position(|x| x == id).unwrap_or(i);
            if sh[first] != sh[i] {
                return Err(Error::Value(format!(
                    "dimensions in operand {idx} for collapsing index '{}' don't match ({} != {})",
                    label_chars[*id], sh[first], sh[i]
                )));
            }
        }
        inputs.push(ids);
        input_strs.push(s);
    }

    let mut output = Vec::new();
    let mut output_str = String::new();
    if let Some(rhs) = rhs_opt {
        let (rl, rr, r_ell) = parse_term_chars(rhs, "in the output")?;
        if !r_ell && max_ell > 0 {
            return Err(Error::value(
                "output has fewer dimensions than the broadcast of the operands: an ellipsis \
                 ('...') of the inputs is missing from the output subscripts",
            ));
        }
        let mut seen_out = vec![false; dim_sizes.len()];
        for &ch in &rl {
            let id = char_to_id[ch as usize];
            if id == usize::MAX {
                return Err(Error::Value(format!(
                    "einstein sum subscripts string included output subscript '{ch}' which never \
                     appeared in an input"
                )));
            }
            if std::mem::replace(&mut seen_out[id], true) {
                return Err(Error::Value(format!(
                    "einstein sum subscripts string includes output subscript '{ch}' multiple times"
                )));
            }
            output.push(id);
            output_str.push(ch);
        }
        if r_ell {
            output_str.push_str("...");
            for id in 0..max_ell {
                output.push(id);
            }
        }
        for &ch in &rr {
            let id = char_to_id[ch as usize];
            if id == usize::MAX {
                return Err(Error::Value(format!(
                    "einstein sum subscripts string included output subscript '{ch}' which never \
                     appeared in an input"
                )));
            }
            if std::mem::replace(&mut seen_out[id], true) {
                return Err(Error::Value(format!(
                    "einstein sum subscripts string includes output subscript '{ch}' multiple times"
                )));
            }
            output.push(id);
            output_str.push(ch);
        }
    } else {
        if max_ell > 0 {
            output_str.push_str("...");
            output.extend(0..max_ell);
        }
        for code in 0..128u8 {
            if char_counts[code as usize] == 1 {
                output.push(char_to_id[code as usize]);
                output_str.push(code as char);
            }
        }
    }

    Ok(EinsumSpec {
        inputs,
        output,
        dim_sizes,
        label_chars,
        input_strs,
        output_str,
    })
}

fn intern_char_label(
    ch: char,
    size: usize,
    char_to_id: &mut [usize; 128],
    dim_sizes: &mut Vec<usize>,
    label_chars: &mut Vec<char>,
) -> Result<usize> {
    let code = ch as usize;
    if code >= 128 {
        return Err(Error::InvalidValue);
    }
    let id = char_to_id[code];
    if id == usize::MAX {
        let new_id = dim_sizes.len();
        char_to_id[code] = new_id;
        dim_sizes.push(size);
        label_chars.push(ch);
        Ok(new_id)
    } else {
        // A length of 1 broadcasts, as between the operands of a ufunc.
        if dim_sizes[id] == 1 {
            dim_sizes[id] = size;
        } else if size != 1 && size != dim_sizes[id] {
            return Err(Error::ShapeMismatch);
        }
        Ok(id)
    }
}

/// Computes a contraction path and summary report for `spec`, as NumPy's `einsum_path` does.
pub fn einsum_path(spec: &EinsumSpec, optimize: EinsumOptimize) -> EinsumPath {
    let n = spec.inputs.len();
    let sets: Vec<Labels> = spec
        .inputs
        .iter()
        .map(|x| x.iter().copied().collect())
        .collect();
    let output: Labels = spec.output.iter().copied().collect();
    let all: Labels = sets.iter().flatten().copied().collect();
    // The largest operand or output, counting a repeated label each time, bounds intermediates.
    let limit = spec
        .inputs
        .iter()
        .chain([&spec.output])
        .map(|x| size_of_labels(x, &spec.dim_sizes))
        .max()
        .unwrap_or(1);
    let steps = if optimize == EinsumOptimize::None || n <= 2 || all == output {
        vec![(0..n).collect()]
    } else if optimize == EinsumOptimize::Optimal {
        optimal_path(sets, &output, &spec.dim_sizes, limit)
    } else {
        greedy_path(sets, &output, &spec.dim_sizes, limit)
    };
    let naive_flops = estimate_total_flops(&spec.inputs, &spec.dim_sizes);
    let (opt_flops, largest) = if steps.len() == 1 {
        (naive_flops, 1)
    } else {
        eval_path_cost(spec, &steps)
    };
    let report = format_path_report(spec, &steps, naive_flops, opt_flops, largest);
    EinsumPath { steps, report }
}

type Labels = BTreeSet<usize>;

fn size_of_labels<'a>(labels: impl IntoIterator<Item = &'a usize>, dims: &[usize]) -> u128 {
    labels
        .into_iter()
        .fold(1, |n, &x| n.saturating_mul(dims[x] as u128))
}

/// NumPy's `_flop_count`.
fn flop_count(contracted: &Labels, inner: bool, terms: usize, dims: &[usize]) -> u128 {
    let factor = terms.saturating_sub(1).max(1) as u128 + inner as u128;
    size_of_labels(contracted, dims).saturating_mul(factor)
}

/// NumPy's `_find_contraction`: the labels of the result, the operands left with the result at
/// the end, whether any label goes away, and all labels of the contracted operands.
fn find_contraction(
    positions: &[usize],
    sets: &[Labels],
    output: &Labels,
) -> (Labels, Vec<Labels>, bool, Labels) {
    let mut contracted = Labels::new();
    let mut remain = output.clone();
    let mut rest = Vec::with_capacity(sets.len() + 1 - positions.len());
    for (i, set) in sets.iter().enumerate() {
        if positions.contains(&i) {
            contracted.extend(set);
        } else {
            remain.extend(set);
            rest.push(set.clone());
        }
    }
    let result: Labels = contracted.intersection(&remain).copied().collect();
    let removed = result.len() < contracted.len();
    rest.push(result.clone());
    (result, rest, removed, contracted)
}

fn estimate_total_flops(inputs: &[Vec<usize>], dim_sizes: &[usize]) -> f64 {
    let mut all = BTreeSet::new();
    for inp in inputs {
        for &id in inp {
            all.insert(id);
        }
    }
    let prod: f64 = all.into_iter().map(|id| dim_sizes[id] as f64).product();
    let mult = if inputs.len() > 1 {
        inputs.len() as f64 - 1.0
    } else {
        1.0
    };
    prod * mult
}

fn pair_result_indices(active: &[Vec<usize>], output: &[usize], i: usize, j: usize) -> Vec<usize> {
    let mut keep: BTreeSet<usize> = BTreeSet::new();
    for (k, inp) in active.iter().enumerate() {
        if k != i && k != j {
            keep.extend(inp.iter().copied());
        }
    }
    keep.extend(output.iter().copied());
    let mut res = Vec::new();
    let mut seen = BTreeSet::new();
    for &id in active[i].iter().chain(active[j].iter()) {
        if keep.contains(&id) && seen.insert(id) {
            res.push(id);
        }
    }
    res
}

fn pair_cost(
    active: &[Vec<usize>],
    output: &[usize],
    dim_sizes: &[usize],
    i: usize,
    j: usize,
) -> (f64, usize, Vec<usize>) {
    let res = pair_result_indices(active, output, i, j);
    let mut union: BTreeSet<usize> = BTreeSet::new();
    union.extend(active[i].iter().copied());
    union.extend(active[j].iter().copied());
    let flops: f64 = union.into_iter().map(|id| dim_sizes[id] as f64).product();
    let size: usize = res.iter().map(|&id| dim_sizes[id]).product();
    (flops, size, res)
}

/// A pair that `greedy_path` may contract: its sort key, positions and the operands after it.
type Candidate = ((i128, u128), (usize, usize), Vec<Labels>);

/// NumPy's `_greedy_path`, step for step, so ties fall the same way.
fn greedy_path(
    mut sets: Vec<Labels>,
    output: &Labels,
    dims: &[usize],
    limit: u128,
) -> Vec<Vec<usize>> {
    let n = sets.len();
    let everything: Vec<usize> = (0..n).collect();
    let (_, _, removed, contracted) = find_contraction(&everything, &sets, output);
    let naive = flop_count(&contracted, removed, n, dims);
    let parse = |(x, y): (usize, usize), sets: &[Labels], path_cost: u128| -> Option<Candidate> {
        let (result, rest, removed, contracted) = find_contraction(&[x, y], sets, output);
        let new_size = size_of_labels(&result, dims);
        if new_size > limit {
            return None;
        }
        let old = size_of_labels(&sets[x], dims) + size_of_labels(&sets[y], dims);
        let cost = flop_count(&contracted, removed, 2, dims);
        if path_cost + cost > naive {
            return None;
        }
        Some(((new_size as i128 - old as i128, cost), (x, y), rest))
    };
    let pairs = |n: usize| (0..n).flat_map(move |x| (x + 1..n).map(move |y| (x, y)));
    let mut todo: Vec<(usize, usize)> = pairs(n).collect();
    let mut known: Vec<Candidate> = Vec::new();
    let (mut path, mut path_cost) = (Vec::new(), 0);
    for _ in 1..n {
        for &(x, y) in &todo {
            // Outer products only when nothing else is left.
            if !sets[x].is_disjoint(&sets[y])
                && let Some(c) = parse((x, y), &sets, path_cost)
            {
                known.push(c);
            }
        }
        if known.is_empty() {
            known.extend(pairs(sets.len()).filter_map(|p| parse(p, &sets, path_cost)));
            if known.is_empty() {
                path.push((0..sets.len()).collect());
                break;
            }
        }
        let best = known.iter().min_by_key(|c| c.0).expect("not empty").clone();
        let (bx, by) = best.1;
        let result = best.2.last().expect("has the result").clone();
        // Keep the other candidates, renumbered for the operands after `best`.
        known = known
            .into_iter()
            .filter(|c| ![bx, by].contains(&c.1.0) && ![bx, by].contains(&c.1.1))
            .map(|(key, (x, y), mut rest)| {
                let at = |b: usize| b - (b > x) as usize - (b > y) as usize;
                rest.remove(at(by));
                rest.remove(at(bx));
                rest.insert(rest.len() - 1, result.clone());
                let at = |p: usize| p - (p > bx) as usize - (p > by) as usize;
                (key, (at(x), at(y)), rest)
            })
            .collect();
        sets = best.2;
        let last = sets.len() - 1;
        todo = (0..last).map(|i| (i, last)).collect();
        path.push(vec![bx, by]);
        path_cost += best.0.1;
    }
    path
}

/// NumPy's `_optimal_path`: every order of pairs whose intermediates fit in `limit`.
fn optimal_path(
    sets: Vec<Labels>,
    output: &Labels,
    dims: &[usize],
    limit: u128,
) -> Vec<Vec<usize>> {
    let n = sets.len();
    let mut full: Vec<(u128, Vec<Vec<usize>>, Vec<Labels>)> = vec![(0, Vec::new(), sets)];
    for done in 0..n - 1 {
        let left = n - done;
        let mut next = Vec::new();
        for (cost, positions, rest) in &full {
            for x in 0..left {
                for y in x + 1..left {
                    let (result, after, removed, contracted) =
                        find_contraction(&[x, y], rest, output);
                    if size_of_labels(&result, dims) > limit {
                        continue;
                    }
                    let total = cost + flop_count(&contracted, removed, 2, dims);
                    let mut steps = positions.clone();
                    steps.push(vec![x, y]);
                    next.push((total, steps, after));
                }
            }
        }
        if next.is_empty() {
            let mut path = full.into_iter().min_by_key(|r| r.0).expect("not empty").1;
            path.push((0..left).collect());
            return path;
        }
        full = next;
    }
    full.into_iter().min_by_key(|r| r.0).expect("not empty").1
}

fn eval_path_cost(spec: &EinsumSpec, steps: &[Vec<usize>]) -> (f64, usize) {
    let mut active = spec.inputs.clone();
    let mut total = 0.0;
    let mut largest = 1usize;
    for step in steps {
        if step.len() == 2 {
            let (i, j) = (step[0].min(step[1]), step[0].max(step[1]));
            let (flops, size, res) = pair_cost(&active, &spec.output, &spec.dim_sizes, i, j);
            total += flops;
            largest = largest.max(size);
            active.remove(j);
            active.remove(i);
            active.push(res);
        }
    }
    (total, largest)
}

fn format_path_report(
    spec: &EinsumSpec,
    steps: &[Vec<usize>],
    naive_flops: f64,
    opt_flops: f64,
    largest: usize,
) -> String {
    let full = format!("{}->{}", spec.input_strs.join(","), spec.output_str);
    let speedup = if opt_flops > 0.0 {
        naive_flops / opt_flops
    } else {
        1.0
    };
    let mut out = format!(
        "  Complete contraction:  {full}\n     Optimized FLOP count:  {opt_flops:.3e}\n   Theoretical speedup:  {speedup:.3}\n  Largest intermediate:  {:.3e} elements",
        largest as f64
    );
    for (k, step) in steps.iter().enumerate() {
        out.push_str(&format!("\n  step {k}: {step:?}"));
    }
    out
}

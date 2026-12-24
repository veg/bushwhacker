//! Deterministic Multi-Start Perturbation & 128-bit XOR Clade-Hashed Tree Fusing.
//!
//! Provides:
//! 1. Deterministic `SplitMix64` PRNG and `Poisson(1)` site-bootstrap weight generators
//!    for constructing biologically grounded diverse starting trees (bit-identical across `-T`).
//! 2. Deterministic random SPR perturbation kicks when a bootstrap start collides with a
//!    previous starting topology or on ultra-large subquadratic trees.
//! 3. 128-bit XOR clade hashing and exact subtree splicing adapted from Goloboff (1999)
//!    tree fusing (and the 128-bit XOR split hashing of Zhu's `bmel`, 2026) so multiple
//!    refined starting trees can be fused under BUSHWHACKER's exact likelihood/MDL objective
//!    with a strict monotonicity guarantee (`MDL_fused <= min_k MDL_k`).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Structured telemetry for analytical difficulty-aware multi-start allocation (`--starts auto`),
/// 128-bit XOR clade fusing, and KH paired site-SE early stopping (`--early-stop` / `--fast`).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SearchHeuristicMeta {
    pub starts_mode: String,
    pub starts_requested: usize,
    pub starts_executed: usize,
    pub seed: u64,
    pub early_stop: bool,
    pub fast_mode: bool,
    pub initial_boot_nrf: f64,
    pub start0_resolvability: f64,
    pub difficulty_score: f64,
    pub difficulty_regime: String,
    pub clade_fuses_accepted: usize,
    pub kh_early_stops: usize,
}

/// Paired Kishino–Hasegawa (1989) site-likelihood difference statistic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KhTestResult {
    pub delta_ll: f64,
    pub se: f64,
    pub z_score: f64,
    pub n_sites_eff: f64,
}

/// Deterministic SplitMix64 PRNG (Vigna 2015).
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }

    /// Exact Knuth draw from `Poisson(1)`.
    #[inline]
    pub fn next_poisson_one(&mut self) -> u32 {
        const EXP_NEG1: f64 = 0.367_879_441_171_442_33;
        let mut k = 0u32;
        let mut p = 1.0_f64;
        loop {
            let u = self.next_f64().max(1e-16);
            p *= u;
            if p <= EXP_NEG1 {
                return k;
            }
            k += 1;
            if k >= 12 {
                return k;
            }
        }
    }
}

/// Deterministic `Poisson(1)` site-bootstrap weights for start `start_idx` (`>= 1`).
/// Guarantees at least one site has positive weight.
pub fn bootstrap_site_weights(l: usize, seed: u64, start_idx: usize) -> Vec<u32> {
    let mut rng = SplitMix64::new(
        seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ ((start_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
            ^ 0x243F_6A88_85A3_08D3,
    );
    let mut w = Vec::with_capacity(l);
    let mut sum = 0u64;
    for _ in 0..l {
        let wi = rng.next_poisson_one();
        sum += wi as u64;
        w.push(wi);
    }
    if sum == 0 && l > 0 {
        w[0] = 1;
    }
    w
}

#[inline]
pub fn canon_edge(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

#[inline]
fn mix128(a: u128, b: u128) -> u128 {
    let lo_a = a as u64;
    let hi_a = (a >> 64) as u64;
    let lo_b = b as u64;
    let hi_b = (b >> 64) as u64;
    let mut x = lo_a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ hi_b.rotate_left(17).wrapping_add(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;

    let mut y = hi_a
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ lo_b.rotate_left(29).wrapping_add(0xD1B5_4A32_D192_ED03);
    y = (y ^ (y >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    y = (y ^ (y >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    y ^= y >> 31;

    ((y as u128) << 64) | (x as u128)
}

/// Deterministic 128-bit leaf hash table for `0..n`.
pub fn leaf_hashes(n: usize) -> Vec<u128> {
    let mut rng = SplitMix64::new(0x6A09_E667_F3BC_C908);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let lo = rng.next_u64() as u128;
        let hi = rng.next_u64() as u128;
        out.push((hi << 64) | lo);
    }
    out
}

/// Rooted clade index of an unrooted strictly binary tree on leaves `0..n`,
/// canonically rooted at leaf `0`.
#[derive(Clone, Debug)]
pub struct CladeIndex {
    pub root_internal: usize,
    pub parent: HashMap<usize, usize>,
    pub children: HashMap<usize, [usize; 2]>,
    pub clade_hash: HashMap<usize, u128>,
    pub clade_size: HashMap<usize, usize>,
    pub topo_hash: HashMap<usize, u128>,
    /// Map from 128-bit clade XOR hash to internal node ID (for `3 <= size <= n - 2`).
    pub hash_to_node: HashMap<u128, usize>,
    /// Canonical 128-bit topology hash of the entire unrooted binary tree.
    pub tree_topo_hash: u128,
}

impl CladeIndex {
    /// Build a `CladeIndex` for an unrooted binary tree on `0..n` (`n >= 4`).
    /// Returns `None` if the tree is not strictly binary or disconnected.
    pub fn from_tree(
        adj: &BTreeMap<usize, Vec<usize>>,
        n: usize,
        l_hashes: &[u128],
    ) -> Option<Self> {
        if n < 4 || l_hashes.len() < n {
            return None;
        }
        let nbs0 = adj.get(&0)?;
        if nbs0.len() != 1 {
            return None;
        }
        let root_internal = nbs0[0];
        if root_internal < n {
            return None;
        }

        let mut parent: HashMap<usize, usize> = HashMap::with_capacity(2 * n);
        let mut children: HashMap<usize, [usize; 2]> = HashMap::with_capacity(n);
        let mut order: Vec<usize> = Vec::with_capacity(2 * n);
        parent.insert(root_internal, 0);
        order.push(root_internal);

        let mut head = 0usize;
        while head < order.len() {
            let u = order[head];
            head += 1;
            if u < n {
                continue;
            }
            let p = parent[&u];
            let nbs = adj.get(&u)?;
            if nbs.len() != 3 {
                return None;
            }
            let mut ch = [0usize; 2];
            let mut ci = 0usize;
            for &nb in nbs {
                if nb != p {
                    if ci >= 2 || parent.contains_key(&nb) {
                        return None;
                    }
                    ch[ci] = nb;
                    ci += 1;
                    parent.insert(nb, u);
                    order.push(nb);
                }
            }
            if ci != 2 {
                return None;
            }
            children.insert(u, ch);
        }

        if order.len() + 1 != adj.len() {
            return None;
        }

        let mut clade_hash: HashMap<usize, u128> = HashMap::with_capacity(2 * n);
        let mut clade_size: HashMap<usize, usize> = HashMap::with_capacity(2 * n);
        let mut topo_hash: HashMap<usize, u128> = HashMap::with_capacity(2 * n);
        let mut hash_to_node: HashMap<u128, usize> = HashMap::with_capacity(n);

        for &u in order.iter().rev() {
            if u < n {
                clade_hash.insert(u, l_hashes[u]);
                clade_size.insert(u, 1);
                topo_hash.insert(u, l_hashes[u]);
            } else {
                let [a, b] = children[&u];
                let ch_val = clade_hash[&a] ^ clade_hash[&b];
                let sz = clade_size[&a] + clade_size[&b];
                let ta = topo_hash[&a];
                let tb = topo_hash[&b];
                let th = if ta <= tb {
                    mix128(ta, tb)
                } else {
                    mix128(tb, ta)
                };
                clade_hash.insert(u, ch_val);
                clade_size.insert(u, sz);
                topo_hash.insert(u, th);
                if sz >= 3 && sz <= n.saturating_sub(2) {
                    hash_to_node.insert(ch_val, u);
                }
            }
        }

        let tree_topo_hash = topo_hash[&root_internal];
        Some(Self {
            root_internal,
            parent,
            children,
            clade_hash,
            clade_size,
            topo_hash,
            hash_to_node,
            tree_topo_hash,
        })
    }

    /// Collect all strict descendant internal nodes (excluding `root_u`) in deterministic preorder.
    fn strict_descendant_internals(&self, root_u: usize, n: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut stack = Vec::new();
        if let Some(&[a, b]) = self.children.get(&root_u) {
            stack.push(b);
            stack.push(a);
        }
        while let Some(u) = stack.pop() {
            if u >= n {
                out.push(u);
                if let Some(&[a, b]) = self.children.get(&u) {
                    stack.push(b);
                    stack.push(a);
                }
            }
        }
        out
    }

    /// Collect all leaves in the clade rooted at `root_u`.
    fn clade_leaves(&self, root_u: usize, n: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut stack = vec![root_u];
        while let Some(u) = stack.pop() {
            if u < n {
                out.push(u);
            } else if let Some(&[a, b]) = self.children.get(&u) {
                stack.push(b);
                stack.push(a);
            }
        }
        out.sort_unstable();
        out
    }
}

/// Find all shared clades between `target` and `donor` that have strictly different
/// internal topologies, sorted deterministically by `(clade_size, clade_hash)` (smallest first).
/// Returns `Vec<(target_node, donor_node, clade_size)>`.
pub fn find_differing_shared_clades(
    target: &CladeIndex,
    donor: &CladeIndex,
    n: usize,
) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, u128, usize, usize)> = Vec::new();
    for (&ch, &t_node) in &target.hash_to_node {
        if let Some(&d_node) = donor.hash_to_node.get(&ch) {
            if target.clade_size[&t_node] == donor.clade_size[&d_node]
                && target.topo_hash[&t_node] != donor.topo_hash[&d_node]
            {
                // Exact leaf-set verification guards against any hypothetical 128-bit collision.
                if target.clade_leaves(t_node, n) == donor.clade_leaves(d_node, n) {
                    out.push((target.clade_size[&t_node], ch, t_node, d_node));
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out.into_iter().map(|(sz, _, tn, dn)| (tn, dn, sz)).collect()
}

/// Splice the internal resolution of clade `donor_node` from `donor_adj` into `target_adj`
/// at `target_node` (which has the exact same leaf set).
///
/// Reuses the exact strict-descendant internal node IDs of `target_node` so the node ID
/// set and `node_labels` remain completely unchanged.
pub fn splice_donor_clade(
    target_adj: &BTreeMap<usize, Vec<usize>>,
    target_lens: &HashMap<(usize, usize), f64>,
    target_idx: &CladeIndex,
    target_node: usize,
    donor_lens: &HashMap<(usize, usize), f64>,
    donor_idx: &CladeIndex,
    donor_node: usize,
    n: usize,
) -> Option<(BTreeMap<usize, Vec<usize>>, HashMap<(usize, usize), f64>)> {
    let t_int = target_idx.strict_descendant_internals(target_node, n);
    let d_int = donor_idx.strict_descendant_internals(donor_node, n);
    if t_int.len() != d_int.len() {
        return None;
    }

    // Bijection from donor clade nodes -> target clade nodes (leaves map to themselves).
    let mut d_to_t: HashMap<usize, usize> = HashMap::with_capacity(d_int.len() + 1);
    d_to_t.insert(donor_node, target_node);
    for (&dn, &tn) in d_int.iter().zip(t_int.iter()) {
        d_to_t.insert(dn, tn);
    }

    let map_node = |u: usize| -> usize {
        if u < n {
            u
        } else {
            d_to_t[&u]
        }
    };

    let mut new_adj = target_adj.clone();
    let mut new_lens = target_lens.clone();

    // Remove old internal edges strictly inside target_node's clade.
    let mut old_clade_nodes: Vec<usize> = Vec::with_capacity(t_int.len() + 1);
    old_clade_nodes.push(target_node);
    old_clade_nodes.extend_from_slice(&t_int);
    let old_set: HashSet<usize> = old_clade_nodes.iter().copied().collect();
    for &u in &old_clade_nodes {
        if let Some(&[a, b]) = target_idx.children.get(&u) {
            new_lens.remove(&canon_edge(u, a));
            new_lens.remove(&canon_edge(u, b));
        }
    }

    // Clear adjacency for strict descendant internals and clade leaves' single attachment.
    let t_parent = target_idx.parent[&target_node];
    for &u in &old_clade_nodes {
        new_adj.insert(u, Vec::with_capacity(3));
    }
    // Re-attach target_node <-> t_parent
    new_adj.get_mut(&target_node)?.push(t_parent);

    // Walk donor clade rooted at donor_node and wire mapped edges into new_adj / new_lens.
    let mut stack = vec![donor_node];
    while let Some(du) = stack.pop() {
        if du < n {
            continue;
        }
        let tu = map_node(du);
        let [da, db] = donor_idx.children[&du];
        for dc in [da, db] {
            let tc = map_node(dc);
            new_adj.get_mut(&tu)?.push(tc);
            if tc < n {
                new_adj.insert(tc, vec![tu]);
            } else {
                new_adj.get_mut(&tc)?.push(tu);
                stack.push(dc);
            }
            let len = donor_lens
                .get(&canon_edge(du, dc))
                .copied()
                .unwrap_or(0.02);
            new_lens.insert(canon_edge(tu, tc), len);
        }
    }

    // Keep adjacency lists canonically sorted for determinism.
    for &u in &old_set {
        if let Some(v) = new_adj.get_mut(&u) {
            v.sort_unstable();
        }
    }

    Some((new_adj, new_lens))
}

/// Apply `n_kicks` deterministic random valid SPR moves to an unrooted strictly binary tree.
/// Returns the number of SPR kicks successfully applied.
pub fn apply_random_spr_kicks(
    adj: &mut BTreeMap<usize, Vec<usize>>,
    edge_lens: &mut HashMap<(usize, usize), f64>,
    n: usize,
    n_kicks: usize,
    rng: &mut SplitMix64,
) -> usize {
    if n < 5 || n_kicks == 0 {
        return 0;
    }
    let mut applied = 0usize;
    let max_attempts = n_kicks * 6;
    for _ in 0..max_attempts {
        if applied >= n_kicks {
            break;
        }
        // Collect all edges (u < v)
        let mut edges: Vec<(usize, usize)> = Vec::with_capacity(2 * n);
        for (&u, nbs) in adj.iter() {
            for &v in nbs {
                if u < v {
                    edges.push((u, v));
                }
            }
        }
        if edges.len() < 5 {
            break;
        }
        // Pick a random edge and choose one internal endpoint `u` as the prune node
        // (pruning the subtree on the `v` side of `(u, v)`).
        let (e0, e1) = edges[rng.next_usize(edges.len())];
        let (u, v) = if e0 >= n && e1 >= n {
            if rng.next_u64() & 1 == 0 {
                (e0, e1)
            } else {
                (e1, e0)
            }
        } else if e0 >= n {
            (e0, e1)
        } else if e1 >= n {
            (e1, e0)
        } else {
            continue;
        };

        let nbs_u = match adj.get(&u) {
            Some(x) if x.len() == 3 => x.clone(),
            _ => continue,
        };
        let mut others = [0usize; 2];
        let mut oi = 0usize;
        for &nb in &nbs_u {
            if nb != v {
                others[oi] = nb;
                oi += 1;
            }
        }
        if oi != 2 {
            continue;
        }
        let (a, b) = (others[0], others[1]);

        // Collect all nodes in the remaining tree (reachable from `a` without crossing `u`)
        // and valid regraft edges `(x, y)` in the remaining tree (excluding `(a, b)` itself
        // and any edge incident to `u`).
        let mut rem_edges: Vec<(usize, usize)> = Vec::new();
        let mut visited: HashSet<usize> = HashSet::with_capacity(2 * n);
        visited.insert(u);
        let mut stack = vec![a, b];
        visited.insert(a);
        visited.insert(b);
        while let Some(curr) = stack.pop() {
            if let Some(nbs) = adj.get(&curr) {
                for &nb in nbs {
                    if nb == u {
                        continue;
                    }
                    if curr < nb {
                        rem_edges.push((curr, nb));
                    }
                    if visited.insert(nb) {
                        stack.push(nb);
                    }
                }
            }
        }
        if rem_edges.is_empty() {
            continue;
        }
        rem_edges.sort_unstable();
        let (x, y) = rem_edges[rng.next_usize(rem_edges.len())];

        // Perform SPR:
        // 1. Suppress `u` between `a` and `b`
        let l_ua = edge_lens.remove(&canon_edge(u, a)).unwrap_or(0.02);
        let l_ub = edge_lens.remove(&canon_edge(u, b)).unwrap_or(0.02);
        let l_uv = edge_lens.get(&canon_edge(u, v)).copied().unwrap_or(0.02);
        if let Some(na) = adj.get_mut(&a) {
            if let Some(pos) = na.iter().position(|&z| z == u) {
                na[pos] = b;
            }
            na.sort_unstable();
        }
        if let Some(nb) = adj.get_mut(&b) {
            if let Some(pos) = nb.iter().position(|&z| z == u) {
                nb[pos] = a;
            }
            nb.sort_unstable();
        }
        edge_lens.insert(canon_edge(a, b), (l_ua + l_ub).clamp(1e-5, 4.0));

        // 2. Insert `u` on edge `(x, y)`
        let l_xy = edge_lens.remove(&canon_edge(x, y)).unwrap_or(0.02);
        if let Some(nx) = adj.get_mut(&x) {
            if let Some(pos) = nx.iter().position(|&z| z == y) {
                nx[pos] = u;
            }
            nx.sort_unstable();
        }
        if let Some(ny) = adj.get_mut(&y) {
            if let Some(pos) = ny.iter().position(|&z| z == x) {
                ny[pos] = u;
            }
            ny.sort_unstable();
        }
        let mut nu = vec![v, x, y];
        nu.sort_unstable();
        adj.insert(u, nu);
        edge_lens.insert(canon_edge(u, x), (0.5 * l_xy).max(1e-5));
        edge_lens.insert(canon_edge(u, y), (0.5 * l_xy).max(1e-5));
        edge_lens.insert(canon_edge(u, v), l_uv);

        applied += 1;
    }
    applied
}

/// Extract canonical 128-bit XOR unrooted split hashes for any connected tree
/// (binary or multifurcating) on leaves `0..n` by rooting at leaf `0`.
/// Includes every non-trivial split (`2 <= clade_size <= n - 2`).
pub fn unrooted_split_hashes(
    adj: &BTreeMap<usize, Vec<usize>>,
    n: usize,
    l_hashes: &[u128],
) -> HashSet<u128> {
    let mut splits = HashSet::new();
    if n < 4 || l_hashes.len() < n {
        return splits;
    }
    let root_internal = match adj.get(&0).and_then(|v| v.first().copied()) {
        Some(r) if r >= n => r,
        _ => return splits,
    };

    let mut parent: HashMap<usize, usize> = HashMap::with_capacity(adj.len());
    let mut order: Vec<usize> = Vec::with_capacity(adj.len());
    parent.insert(root_internal, 0);
    order.push(root_internal);

    let mut head = 0usize;
    while head < order.len() {
        let u = order[head];
        head += 1;
        if u < n {
            continue;
        }
        let p = parent[&u];
        if let Some(nbs) = adj.get(&u) {
            for &nb in nbs {
                if nb != p && !parent.contains_key(&nb) {
                    parent.insert(nb, u);
                    order.push(nb);
                }
            }
        }
    }

    let mut chash: HashMap<usize, u128> = HashMap::with_capacity(order.len());
    let mut csize: HashMap<usize, usize> = HashMap::with_capacity(order.len());
    for &u in order.iter().rev() {
        if u < n {
            chash.insert(u, l_hashes[u]);
            csize.insert(u, 1);
        } else {
            let p = parent[&u];
            let mut h = 0u128;
            let mut sz = 0usize;
            if let Some(nbs) = adj.get(&u) {
                for &nb in nbs {
                    if nb != p {
                        if let Some(&nh) = chash.get(&nb) {
                            h ^= nh;
                        }
                        if let Some(&ns) = csize.get(&nb) {
                            sz += ns;
                        }
                    }
                }
            }
            chash.insert(u, h);
            csize.insert(u, sz);
            if sz >= 2 && sz <= n.saturating_sub(2) {
                splits.insert(h);
            }
        }
    }
    splits
}

/// Normalized Robinson–Foulds distance in `[0, 1]` between two unrooted split hash sets.
pub fn tree_nrf_from_hashes(a: &HashSet<u128>, b: &HashSet<u128>, n: usize) -> f64 {
    let max_splits = n.saturating_sub(3);
    if max_splits == 0 {
        return 0.0;
    }
    let sym_diff = a.difference(b).count() + b.difference(a).count();
    let denom = (a.len() + b.len()).max(1).min(2 * max_splits);
    (sym_diff as f64 / denom as f64).clamp(0.0, 1.0)
}

/// Mean pairwise normalized Robinson–Foulds distance across a slice of split hash sets.
pub fn mean_pairwise_nrf(sets: &[HashSet<u128>], n: usize) -> f64 {
    if sets.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for i in 0..sets.len() {
        for j in (i + 1)..sets.len() {
            sum += tree_nrf_from_hashes(&sets[i], &sets[j], n);
            cnt += 1;
        }
    }
    if cnt == 0 {
        0.0
    } else {
        sum / (cnt as f64)
    }
}

/// Analytical inverted-U difficulty predictor & adaptive multi-start allocator.
/// Returns `(difficulty_score, difficulty_regime, k_auto)`.
pub fn classify_difficulty_and_allocate_starts(
    n: usize,
    delta_boot: f64,
    resolved_0: usize,
) -> (f64, &'static str, usize) {
    let max_splits = n.saturating_sub(3).max(1) as f64;
    let rho_res = ((resolved_0 as f64) / max_splits).clamp(0.0, 1.0);
    let d_boot = delta_boot.clamp(0.0, 1.0);
    let difficulty = (0.65 * d_boot + 0.35 * (1.0 - rho_res)).clamp(0.0, 1.0);

    if n < 6 || d_boot < 0.025 {
        return (difficulty, "easy", 1);
    }
    if n <= 12 && resolved_0 >= n.saturating_sub(3) && d_boot <= 0.15 {
        return (difficulty, "easy", 1);
    }
    if resolved_0 < 2 || rho_res < 0.08 || (rho_res < 0.15 && d_boot > 0.65) {
        return (difficulty, "data_starved", 1);
    }
    let k_auto = if n <= 600 && d_boot >= 0.12 && rho_res >= 0.18 {
        5
    } else {
        3
    };
    (difficulty, "intermediate", k_auto)
}

/// Paired Kishino–Hasegawa (1989) test over weighted site/pattern log-likelihood vectors.
pub fn kh_paired_test(prev_ll: &[f64], cur_ll: &[f64], weights: &[f64]) -> KhTestResult {
    let len = prev_ll.len().min(cur_ll.len()).min(weights.len());
    let mut l_act = 0.0_f64;
    let mut delta_ll = 0.0_f64;
    for i in 0..len {
        let w = weights[i];
        if w > 0.0 && prev_ll[i].is_finite() && cur_ll[i].is_finite() {
            l_act += w;
            delta_ll += w * (cur_ll[i] - prev_ll[i]);
        }
    }
    if l_act <= 1.5 {
        return KhTestResult {
            delta_ll,
            se: 0.0,
            z_score: if delta_ll > 1e-6 {
                f64::INFINITY
            } else if delta_ll < -1e-6 {
                f64::NEG_INFINITY
            } else {
                0.0
            },
            n_sites_eff: l_act,
        };
    }
    let mean_d = delta_ll / l_act;
    let mut ss = 0.0_f64;
    for i in 0..len {
        let w = weights[i];
        if w > 0.0 && prev_ll[i].is_finite() && cur_ll[i].is_finite() {
            let d = (cur_ll[i] - prev_ll[i]) - mean_d;
            ss += w * d * d;
        }
    }
    let se = ((l_act / (l_act - 1.0)) * ss).max(0.0).sqrt();
    let z_score = if se <= 1e-12 {
        if delta_ll > 1e-6 {
            f64::INFINITY
        } else if delta_ll < -1e-6 {
            f64::NEG_INFINITY
        } else {
            0.0
        }
    } else {
        delta_ll / se
    };
    KhTestResult {
        delta_ll,
        se,
        z_score,
        n_sites_eff: l_act,
    }
}

/// Returns `true` when paired KH site-wise SE indicates successive tree improvements
/// are statistically indistinguishable from sampling noise.
pub fn should_kh_early_stop(
    prev_ll: &[f64],
    cur_ll: &[f64],
    weights: &[f64],
    l_eff: f64,
    fast_mode: bool,
) -> bool {
    let kh = kh_paired_test(prev_ll, cur_ll, weights);
    let z_thresh = if fast_mode { 2.00 } else { 1.00 };
    let pen_mult = if fast_mode { 1.5 } else { 0.5 };
    kh.delta_ll <= 1e-4 || (kh.z_score < z_thresh && kh.delta_ll < pen_mult * l_eff.max(2.0).ln())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_caterpillar(n: usize) -> (BTreeMap<usize, Vec<usize>>, HashMap<(usize, usize), f64>) {
        // Unrooted caterpillar on leaves 0..n with internal nodes n..(2n-2)
        let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut lens: HashMap<(usize, usize), f64> = HashMap::new();
        for i in 0..(2 * n - 2) {
            adj.insert(i, Vec::new());
        }
        let mut add = |u: usize, v: usize, d: f64| {
            adj.get_mut(&u).unwrap().push(v);
            adj.get_mut(&v).unwrap().push(u);
            lens.insert(canon_edge(u, v), d);
        };
        // Internal node n connects leaf 0, leaf 1, and internal n+1
        add(0, n, 0.1);
        add(1, n, 0.1);
        for k in 1..(n - 2) {
            let u = n + k - 1;
            let v = n + k;
            add(u, v, 0.05);
            add(k + 1, v, 0.1);
        }
        add(n - 1, 2 * n - 3, 0.1);
        for v in adj.values_mut() {
            v.sort_unstable();
        }
        (adj, lens)
    }

    fn assert_valid_binary_tree(adj: &BTreeMap<usize, Vec<usize>>, n: usize) {
        assert_eq!(adj.len(), 2 * n - 2);
        for (&u, nbs) in adj {
            if u < n {
                assert_eq!(nbs.len(), 1, "leaf {u} must have degree 1");
            } else {
                assert_eq!(nbs.len(), 3, "internal {u} must have degree 3");
            }
            for &v in nbs {
                assert!(adj[&v].contains(&u), "asymmetric edge {u}-{v}");
            }
        }
        // Check connectivity
        let mut vis = HashSet::new();
        let mut stack = vec![0usize];
        vis.insert(0);
        while let Some(u) = stack.pop() {
            for &v in &adj[&u] {
                if vis.insert(v) {
                    stack.push(v);
                }
            }
        }
        assert_eq!(vis.len(), 2 * n - 2, "tree must be connected");
    }

    #[test]
    fn test_clade_index_and_splice_invariants() {
        let n = 10;
        let lh = leaf_hashes(n);
        let (adj1, lens1) = make_caterpillar(n);
        assert_valid_binary_tree(&adj1, n);

        // Make a second tree that differs inside clade {4,5,6,7,8,9} by swapping leaves 6 and 9
        let mut adj2 = adj1.clone();
        let mut lens2 = lens1.clone();
        let mut rng = SplitMix64::new(42);
        // Apply a local NNI inside the clade {4..9}: swap leaf 5 with leaf 7
        let p5 = adj2[&5][0];
        let p7 = adj2[&7][0];
        assert_ne!(p5, p7);
        for nb in adj2.get_mut(&p5).unwrap().iter_mut() {
            if *nb == 5 {
                *nb = 7;
            }
        }
        for nb in adj2.get_mut(&p7).unwrap().iter_mut() {
            if *nb == 7 {
                *nb = 5;
            }
        }
        adj2.insert(5, vec![p7]);
        adj2.insert(7, vec![p5]);
        for v in adj2.values_mut() {
            v.sort_unstable();
        }
        lens2.insert(canon_edge(p5, 7), 0.12);
        lens2.insert(canon_edge(p7, 5), 0.13);
        assert_valid_binary_tree(&adj2, n);

        let idx1 = CladeIndex::from_tree(&adj1, n, &lh).expect("valid idx1");
        let idx2 = CladeIndex::from_tree(&adj2, n, &lh).expect("valid idx2");
        assert_ne!(idx1.tree_topo_hash, idx2.tree_topo_hash);

        let diffs = find_differing_shared_clades(&idx1, &idx2, n);
        assert!(!diffs.is_empty(), "should find shared clade with differing topology");

        let (tn, dn, _sz) = diffs[0];
        let (spliced_adj, spliced_lens) =
            splice_donor_clade(&adj1, &lens1, &idx1, tn, &lens2, &idx2, dn, n)
                .expect("splice must succeed");
        assert_valid_binary_tree(&spliced_adj, n);
        let idx_sp = CladeIndex::from_tree(&spliced_adj, n, &lh).expect("valid spliced idx");
        assert_eq!(idx_sp.tree_topo_hash, idx2.tree_topo_hash);
        assert!(!spliced_lens.is_empty());

        // Test random SPR kicks preserve binary tree invariants
        let mut adj3 = adj1.clone();
        let mut lens3 = lens1.clone();
        let applied = apply_random_spr_kicks(&mut adj3, &mut lens3, n, 8, &mut rng);
        assert!(applied >= 4);
        assert_valid_binary_tree(&adj3, n);
    }

    #[test]
    fn test_bootstrap_weights_deterministic() {
        let w1 = bootstrap_site_weights(500, 123, 1);
        let w2 = bootstrap_site_weights(500, 123, 1);
        let w3 = bootstrap_site_weights(500, 123, 2);
        assert_eq!(w1, w2);
        assert_ne!(w1, w3);
        let sum: u32 = w1.iter().sum();
        assert!(sum > 300 && sum < 700, "Poisson(1) sum should be near 500, got {sum}");
    }

    #[test]
    fn test_unrooted_split_hashes_and_nrf() {
        let n = 10;
        let lh = leaf_hashes(n);
        let (adj1, _) = make_caterpillar(n);
        let s1 = unrooted_split_hashes(&adj1, n, &lh);
        assert_eq!(s1.len(), n - 3);
        assert!((tree_nrf_from_hashes(&s1, &s1, n) - 0.0).abs() < 1e-12);

        // Swap leaves 5 and 7 to alter splits
        let mut adj2 = adj1.clone();
        let p5 = adj2[&5][0];
        let p7 = adj2[&7][0];
        for nb in adj2.get_mut(&p5).unwrap().iter_mut() {
            if *nb == 5 {
                *nb = 7;
            }
        }
        for nb in adj2.get_mut(&p7).unwrap().iter_mut() {
            if *nb == 7 {
                *nb = 5;
            }
        }
        adj2.insert(5, vec![p7]);
        adj2.insert(7, vec![p5]);
        let s2 = unrooted_split_hashes(&adj2, n, &lh);
        let nrf = tree_nrf_from_hashes(&s1, &s2, n);
        assert!(nrf > 0.0 && nrf <= 1.0, "expected positive nRF, got {nrf}");
        let mean = mean_pairwise_nrf(&[s1.clone(), s2.clone(), s1], n);
        assert!((mean - (2.0 * nrf / 3.0)).abs() < 1e-12);

        // Also check multifurcating star tree has 0 internal splits
        let mut star: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        star.insert(n, (0..n).collect());
        for i in 0..n {
            star.insert(i, vec![n]);
        }
        let s_star = unrooted_split_hashes(&star, n, &lh);
        assert!(s_star.is_empty());
    }

    #[test]
    fn test_difficulty_inverted_u_allocation() {
        // Tiny tree -> easy (1)
        let (_d, reg, k) = classify_difficulty_and_allocate_starts(5, 0.4, 2);
        assert_eq!(reg, "easy");
        assert_eq!(k, 1);

        // Unambiguous deep signal (low bootstrap discordance) -> easy (1)
        let (_d, reg, k) = classify_difficulty_and_allocate_starts(100, 0.01, 95);
        assert_eq!(reg, "easy");
        assert_eq!(k, 1);

        // Small completely resolved genome (e.g. kleb_chrom 9x214kb) -> easy (1)
        let (_d, reg, k) = classify_difficulty_and_allocate_starts(9, 0.111, 6);
        assert_eq!(reg, "easy");
        assert_eq!(k, 1);

        // Flat / star / data-starved -> data_starved (1)
        let (_d, reg, k) = classify_difficulty_and_allocate_starts(100, 0.70, 5);
        assert_eq!(reg, "data_starved");
        assert_eq!(k, 1);

        // Moderate discordance + moderate resolvability -> intermediate (3)
        let (_d, reg, k) = classify_difficulty_and_allocate_starts(100, 0.08, 40);
        assert_eq!(reg, "intermediate");
        assert_eq!(k, 3);

        // Strong discordance + strong resolvability on N <= 600 -> intermediate (5)
        let (_d, reg, k) = classify_difficulty_and_allocate_starts(116, 0.25, 60);
        assert_eq!(reg, "intermediate");
        assert_eq!(k, 5);

        // Large supermatrix N = 1000 (> 600) -> capped at intermediate (3)
        let (_d, reg, k) = classify_difficulty_and_allocate_starts(1000, 0.15, 500);
        assert_eq!(reg, "intermediate");
        assert_eq!(k, 3);

        // Large tree N > 600 -> capped at intermediate (3)
        let (_d, reg, k) = classify_difficulty_and_allocate_starts(5000, 0.30, 1500);
        assert_eq!(reg, "intermediate");
        assert_eq!(k, 3);
    }

    #[test]
    fn test_kh_paired_test_and_early_stop() {
        // Identical trees -> delta = 0, early stop triggers
        let prev = vec![-1.0, -2.0, -3.0, -4.0];
        let w = vec![10.0, 20.0, 30.0, 40.0];
        let r0 = kh_paired_test(&prev, &prev, &w);
        assert!((r0.delta_ll - 0.0).abs() < 1e-12);
        assert!(should_kh_early_stop(&prev, &prev, &w, 100.0, false));

        // Tiny noisy change with large opposing variance -> z < 1.0 -> stop
        let noisy = vec![-0.9, -2.1, -2.95, -4.02];
        let r_noisy = kh_paired_test(&prev, &noisy, &w);
        assert!(r_noisy.z_score < 1.0);
        assert!(should_kh_early_stop(&prev, &noisy, &w, 100.0, false));

        // Consistent strong improvement across all patterns -> z >> 1.25 -> continue
        let better = vec![-0.5, -1.5, -2.5, -3.5];
        let r_bet = kh_paired_test(&prev, &better, &w);
        assert!(r_bet.delta_ll > 40.0);
        assert!(r_bet.z_score > 10.0);
        assert!(!should_kh_early_stop(&prev, &better, &w, 100.0, true));
    }
}

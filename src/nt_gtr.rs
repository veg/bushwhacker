//! Site-Tiled 4-State `GTR+CAT8` Eigen-Felsenstein-Rissanen MDL Engine for Nucleotide Supermatrices.
//!
//! Mirrors the 64-site Structure-of-Arrays (`SoA`) cache-tiled architecture of `src/protein.rs`,
//! specialized to 4-state nucleotides (`A, C, G, T` + all 15 non-empty 4-bit IUPAC ambiguity masks):
//!   1. Empirical General Time-Reversible (`GTR`) rate matrix estimation + exact 4x4 Jacobi
//!      symmetric eigendecomposition (`B = Pi^{1/2} Q Pi^{-1/2} = V Lambda V^T`).
//!   2. Parallel Empirical-Bayes Gamma(1.5)-Poisson `CAT8` relative site-rate categorization and
//!      parallel cache-blocked column-pattern deduplication (`100%` thread-count deterministic).
//!   3. Vectorized 64-site `SoA` (`[[f32; 64]; 4]`) `NNI + LeafMLE + SPR2 + NNI` topology and
//!      branch-length optimization with exact Rissanen Fisher-information MDL contraction support.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

pub const NT_TILE: usize = 64;
pub const NT_N_CATS: usize = 8;
/// Exact analytical equiprobable octile means of the unit-mean Gamma(alpha=1, beta=1) rate distribution.
pub const NT_CAT_RATES: [f32; NT_N_CATS] = [
    0.06528030, 0.20862730, 0.37607430, 0.57742940, 0.83010100, 1.16989900, 1.69314720,
    3.07944150,
];
pub const NT_N_TGRID: usize = 15;
pub const NT_T_GRID: [f32; NT_N_TGRID] = [
    0.0, 0.00004, 0.00015, 0.0005, 0.0015, 0.004, 0.010, 0.024, 0.055, 0.115, 0.230, 0.450, 0.850,
    1.450, 2.300,
];
pub const NT_T_LEAF_GRID: [f32; NT_N_TGRID] = [
    0.0, 0.00003, 0.00012, 0.0004, 0.0012, 0.0033, 0.0085, 0.020, 0.048, 0.105, 0.220, 0.440,
    0.850, 1.500, 2.500,
];

const NT_SPR_PERMS: [[usize; 5]; 15] = [
    [0, 1, 2, 3, 4],
    [0, 1, 3, 2, 4],
    [0, 1, 4, 2, 3],
    [0, 2, 1, 3, 4],
    [1, 2, 0, 3, 4],
    [0, 3, 1, 2, 4],
    [0, 3, 2, 1, 4],
    [0, 3, 4, 1, 2],
    [0, 4, 1, 2, 3],
    [0, 4, 2, 1, 3],
    [0, 4, 3, 1, 2],
    [1, 3, 0, 2, 4],
    [1, 3, 2, 0, 4],
    [1, 4, 0, 2, 3],
    [1, 4, 2, 0, 3],
];

/// Pure IEEE-754 branchless `ln(x)` for positive `f32` (`x >= 1e-37`), accurate to `< 1 ULP`
/// with zero `libm`/`errno` side effects so LLVM vectorizes 64-site `SoA` loops cleanly.
#[inline(always)]
pub fn ln_f32_noerrno(x: f32) -> f32 {
    let xc = x.max(1e-37_f32);
    let bits = xc.to_bits();
    let raw_exp = ((bits >> 23) as i32) - 127;
    let m0 = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let gt = (m0 > std::f32::consts::SQRT_2) as i32;
    let e = (raw_exp + gt) as f32;
    let m = if gt != 0 { 0.5_f32 * m0 } else { m0 };
    let u = (m - 1.0_f32) / (m + 1.0_f32);
    let u2 = u * u;
    let poly = 2.0_f32
        * u
        * (1.0_f32
            + u2 * (0.333_333_34_f32
                + u2 * (0.2_f32 + u2 * (0.142_857_15_f32 + u2 * 0.111_111_11_f32))));
    e * std::f32::consts::LN_2 + poly
}

#[derive(Clone, Debug)]
pub struct GtrEigen4 {
    pub pi: [f64; 4],
    pub evals: [f64; 4],
    /// `w_mat[r][a] = sqrt(pi[a]) * V[a][r]`, satisfying
    /// `\sum_r exp(evals[r] * t) * w_mat[r][a] * w_mat[r][b] == pi[a] * P(t)[a][b]`.
    pub w_mat: [[f32; 4]; 4],
    pub w_mat_f64: [[f64; 4]; 4],
    /// Instantaneous exit rate `-sum_a f_obs[a] Q[a][a]` under raw empirical base composition
    /// (`1.0` on natural genomes where `f_obs == pi`, and exact mutation-count conversion on skewed synthetic tests).
    pub emp_rate_scale: f64,
}

impl GtrEigen4 {
    /// Transition probability matrix `P(tau)[a][b]` for `a, b in 0..4`.
    #[inline]
    pub fn trans_mat4(&self, tau: f32) -> [[f32; 4]; 4] {
        let tau64 = (tau as f64).max(0.0);
        let mut e_lam = [1.0_f64; 4];
        for r in 1..4 {
            e_lam[r] = (self.evals[r] * tau64).exp();
        }
        let mut out = [[0.0_f32; 4]; 4];
        for a in 0..4 {
            let inv_pia = 1.0 / self.pi[a];
            let mut row_sum = 0.0_f64;
            let mut row64 = [0.0_f64; 4];
            for b in 0..4 {
                let mut s = 0.0_f64;
                for r in 0..4 {
                    s += e_lam[r] * self.w_mat_f64[r][a] * self.w_mat_f64[r][b];
                }
                let p = (s * inv_pia).max(1e-30);
                row64[b] = p;
                row_sum += p;
            }
            let inv_s = 1.0 / row_sum.max(1e-30);
            for b in 0..4 {
                out[a][b] = (row64[b] * inv_s) as f32;
            }
        }
        out
    }

    /// Lookup table `pm[a][mask]` for all 4-bit IUPAC masks `mask in 0..16`:
    /// - `mask == 0` or `mask == 15` (`N` / `-`): `1.0`
    /// - `mask in 1..15`: `\sum_{b: (mask & (1 << b)) != 0} P(tau)[a][b]`
    #[inline]
    pub fn trans_mat_iupac16(&self, tau: f32) -> [[f32; 16]; 4] {
        let p4 = self.trans_mat4(tau);
        let mut out = [[1.0_f32; 16]; 4];
        for a in 0..4 {
            let pa = &p4[a];
            for m in 1..15_usize {
                let mut s = 0.0_f32;
                if (m & 1) != 0 {
                    s += pa[0];
                }
                if (m & 2) != 0 {
                    s += pa[1];
                }
                if (m & 4) != 0 {
                    s += pa[2];
                }
                if (m & 8) != 0 {
                    s += pa[3];
                }
                out[a][m] = s.max(1e-30_f32);
            }
            out[a][0] = 1.0_f32;
            out[a][15] = 1.0_f32;
        }
        out
    }
}

/// Exact cyclic Jacobi eigensolver for a `4x4` real symmetric matrix.
fn jacobi_eigen_4x4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _sweep in 0..32 {
        let mut max_off = 0.0_f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let val = a[p][q].abs();
                if val > max_off {
                    max_off = val;
                }
            }
        }
        if max_off < 1e-15 {
            break;
        }
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..4 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                }
                for r in 0..4 {
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&i, &j| {
        a[j][j]
            .partial_cmp(&a[i][i])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| i.cmp(&j))
    });

    let mut evals = [0.0_f64; 4];
    let mut v_sorted = [[0.0_f64; 4]; 4];
    for (new_r, &old_r) in order.iter().enumerate() {
        evals[new_r] = a[old_r][old_r];
        let mut sign = 1.0_f64;
        for row in 0..4 {
            if v[row][old_r].abs() > 1e-8 {
                if v[row][old_r] < 0.0 {
                    sign = -1.0;
                }
                break;
            }
        }
        for row in 0..4 {
            v_sorted[row][new_r] = sign * v[row][old_r];
        }
    }
    evals[0] = 0.0;
    for r in 1..4 {
        evals[r] = evals[r].min(-1e-6);
    }
    (evals, v_sorted)
}

/// Estimate an empirical 4-state reversible `GTR` eigensystem from `mat` (`n x l`).
pub fn estimate_empirical_gtr_eigensystem(mat: &[i8], n: usize, l: usize) -> GtrEigen4 {
    let mut base_cnt = [0_u64; 4];
    for &x in mat {
        if (0..4).contains(&x) {
            base_cnt[x as usize] += 1;
        }
    }
    let tot_bases: f64 = base_cnt.iter().map(|&c| c as f64).sum::<f64>().max(1.0);
    let mut f_obs = [0.25_f64; 4];
    if base_cnt.iter().sum::<u64>() > 0 {
        for a in 0..4 {
            f_obs[a] = (base_cnt[a] as f64) / tot_bases;
        }
    }

    // Regularize equilibrium frequencies into [0.10, 0.45] so reversible rates remain well-conditioned
    // even on short or single-base synthetic test alignments.
    let mut pi = [0.0_f64; 4];
    let mut pi_sum = 0.0_f64;
    for a in 0..4 {
        pi[a] = (((base_cnt[a] as f64) + 8.0) / (tot_bases + 32.0)).clamp(0.10, 0.45);
        pi_sum += pi[a];
    }
    for a in 0..4 {
        pi[a] /= pi_sum;
    }

    // Stratified subsample of up to 64 taxa for O(1)-scaling GTR exchangeability estimation
    let k_sub = n.min(64);
    let sub_idx: Vec<usize> = if n <= 64 {
        (0..n).collect()
    } else {
        (0..k_sub).map(|i| (i * (n - 1)) / (k_sub - 1)).collect()
    };

    // HKY85-like informative Dirichlet prior on symmetric pair counts (transitions: (0,2)=A<->G, (1,3)=C<->T)
    let mut sym_c = [[0.0_f64; 4]; 4];
    for a in 0..4 {
        for b in (a + 1)..4 {
            let is_ti = (a == 0 && b == 2) || (a == 1 && b == 3);
            let prior = (if is_ti { 8.0 } else { 3.5 }) * 2.0 * pi[a] * pi[b];
            sym_c[a][b] = prior;
            sym_c[b][a] = prior;
        }
    }

    if k_sub >= 2 && l > 0 {
        let step_s = (l / 32768).max(1);
        for ia in 0..k_sub {
            let ra = &mat[sub_idx[ia] * l..(sub_idx[ia] + 1) * l];
            for ib in (ia + 1)..k_sub {
                let rb = &mat[sub_idx[ib] * l..(sub_idx[ib] + 1) * l];
                let mut pair_c = [[0u32; 4]; 4];
                let mut n_val = 0u32;
                let mut n_diff = 0u32;
                let mut s = 0usize;
                while s < l {
                    let ba = ra[s];
                    let bb = rb[s];
                    if ba >= 0 && bb >= 0 {
                        n_val += 1;
                        if ba != bb {
                            n_diff += 1;
                            pair_c[ba as usize][bb as usize] += 1;
                        }
                    }
                    s += step_s;
                }
                if n_val >= 8 && n_diff > 0 {
                    let p_diff = (n_diff as f64) / (n_val as f64);
                    // Inverse-divergence weight suppresses saturated deep-pair homoplasy
                    let w = 1.0 / (p_diff + 0.05);
                    for a in 0..4 {
                        for b in (a + 1)..4 {
                            let c_ab = (pair_c[a][b] + pair_c[b][a]) as f64 * w;
                            sym_c[a][b] += c_ab;
                            sym_c[b][a] += c_ab;
                        }
                    }
                }
            }
        }
    }

    let mut q = [[0.0_f64; 4]; 4];
    for a in 0..4 {
        let mut row_s = 0.0_f64;
        for b in 0..4 {
            if a != b {
                let s_ab = sym_c[a][b] / (2.0 * pi[a] * pi[b]);
                q[a][b] = s_ab * pi[b];
                row_s += q[a][b];
            }
        }
        q[a][a] = -row_s;
    }

    let mut mean_rate = 0.0_f64;
    for a in 0..4 {
        mean_rate -= pi[a] * q[a][a];
    }
    let scale = 1.0 / mean_rate.max(1e-12);
    for a in 0..4 {
        for b in 0..4 {
            q[a][b] *= scale;
        }
    }

    let mut emp_rate = 0.0_f64;
    for a in 0..4 {
        emp_rate -= f_obs[a] * q[a][a];
    }
    let emp_rate_scale = emp_rate.clamp(0.40, 2.00);

    // Symmetrize B = Pi^{1/2} Q Pi^{-1/2}
    let mut b_sym = [[0.0_f64; 4]; 4];
    for a in 0..4 {
        b_sym[a][a] = q[a][a];
        for b in (a + 1)..4 {
            let v = 0.5
                * ((pi[a] / pi[b]).sqrt() * q[a][b] + (pi[b] / pi[a]).sqrt() * q[b][a]);
            b_sym[a][b] = v;
            b_sym[b][a] = v;
        }
    }

    let (mut evals, mut v_mat) = jacobi_eigen_4x4(b_sym);
    // Pin exact stationary eigenvector v_0[a] = +sqrt(pi[a]) so at tau = 0, sum_r w[r][a]*w[r][b] == pi[a]*delta_{ab}
    for a in 0..4 {
        v_mat[a][0] = pi[a].sqrt();
    }
    // Re-orthogonalize columns 1..4 against v_0 via Gram-Schmidt for machine-exact stochasticity
    for r in 1..4 {
        for prev in 0..r {
            let mut dot = 0.0_f64;
            for a in 0..4 {
                dot += v_mat[a][r] * v_mat[a][prev];
            }
            for a in 0..4 {
                v_mat[a][r] -= dot * v_mat[a][prev];
            }
        }
        let norm = (0..4).map(|a| v_mat[a][r] * v_mat[a][r]).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for a in 0..4 {
                v_mat[a][r] /= norm;
            }
        }
    }
    evals[0] = 0.0;

    let mut w_mat = [[0.0_f32; 4]; 4];
    let mut w_mat_f64 = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for a in 0..4 {
            let w = pi[a].sqrt() * v_mat[a][r];
            w_mat_f64[r][a] = w;
            w_mat[r][a] = w as f32;
        }
    }

    GtrEigen4 {
        pi,
        evals,
        w_mat,
        w_mat_f64,
        emp_rate_scale,
    }
}

/// Variance-weighted Gascuel (1997) BioNJ directly on an `m x m` nucleotide distance matrix.
pub fn agglomerate_nt_bionj_from_dist(
    active_ids: &[usize],
    mut dist: Vec<f64>,
    mut out_edge_lens: Option<(&mut HashMap<(usize, usize), f64>, f64)>,
    adj: &mut BTreeMap<usize, Vec<usize>>,
    node_labels: &mut BTreeMap<usize, String>,
    next_node: &mut usize,
) {
    let m = active_ids.len();
    if m <= 1 {
        return;
    }
    if m == 2 {
        let (a, b) = (active_ids[0], active_ids[1]);
        adj.entry(a).or_default().push(b);
        adj.entry(b).or_default().push(a);
        if let Some((ref mut el_map, leff)) = out_edge_lens {
            let d = if dist.len() == 4 { dist[1] } else { 0.02 * leff };
            el_map.insert((a.min(b), a.max(b)), (d / leff.max(1.0)).clamp(5e-5, 2.5));
        }
        return;
    }
    if m == 3 {
        let w = *next_node;
        *next_node += 1;
        node_labels.insert(w, format!("N{w}"));
        adj.insert(w, vec![active_ids[0], active_ids[1], active_ids[2]]);
        for &x in active_ids {
            adj.entry(x).or_default().push(w);
        }
        if let Some((ref mut el_map, leff)) = out_edge_lens {
            if dist.len() == 9 {
                let (d01, d02, d12) = (dist[1], dist[2], dist[5]);
                let ls = [
                    0.5 * (d01 + d02 - d12),
                    0.5 * (d01 + d12 - d02),
                    0.5 * (d02 + d12 - d01),
                ];
                for (idx, &x) in active_ids.iter().enumerate() {
                    el_map.insert(
                        (x.min(w), x.max(w)),
                        (ls[idx] / leff.max(1.0)).clamp(5e-5, 2.5),
                    );
                }
            }
        }
        return;
    }

    let mut vmat = dist.clone();
    let mut cur_ids: Vec<usize> = active_ids.to_vec();
    let mut alive = vec![true; m];
    let mut r_sum = vec![0.0_f64; m];
    for i in 0..m {
        r_sum[i] = (0..m).map(|j| dist[i * m + j]).sum();
    }
    let mut n_rem = m;

    while n_rem > 3 {
        let denom = (n_rem - 2) as f64;
        #[cfg(not(target_arch = "wasm32"))]
        let (best_q, best_i, best_j) = if n_rem >= 384 {
            (0..m)
                .into_par_iter()
                .filter(|&i| alive[i])
                .map(|i| {
                    let ri = r_sum[i];
                    let row_off = i * m;
                    let mut loc_q = f64::INFINITY;
                    let mut loc_j = i;
                    for j in (i + 1)..m {
                        if alive[j] {
                            let q = denom * dist[row_off + j] - ri - r_sum[j];
                            if q < loc_q {
                                loc_q = q;
                                loc_j = j;
                            }
                        }
                    }
                    (loc_q, i, loc_j)
                })
                .filter(|&(_, i, j)| j > i)
                .reduce(
                    || (f64::INFINITY, 0usize, 1usize),
                    |a, b| {
                        if b.0 < a.0 || (b.0 == a.0 && (b.1, b.2) < (a.1, a.2)) {
                            b
                        } else {
                            a
                        }
                    },
                )
        } else {
            let mut bq = f64::INFINITY;
            let mut bi = 0usize;
            let mut bj = 1usize;
            for i in 0..m {
                if !alive[i] {
                    continue;
                }
                let ri = r_sum[i];
                for j in (i + 1)..m {
                    if alive[j] {
                        let q = denom * dist[i * m + j] - ri - r_sum[j];
                        if q < bq {
                            bq = q;
                            bi = i;
                            bj = j;
                        }
                    }
                }
            }
            (bq, bi, bj)
        };

        #[cfg(target_arch = "wasm32")]
        let (best_q, best_i, best_j) = {
            let mut bq = f64::INFINITY;
            let mut bi = 0usize;
            let mut bj = 1usize;
            for i in 0..m {
                if !alive[i] {
                    continue;
                }
                let ri = r_sum[i];
                for j in (i + 1)..m {
                    if alive[j] {
                        let q = denom * dist[i * m + j] - ri - r_sum[j];
                        if q < bq {
                            bq = q;
                            bi = i;
                            bj = j;
                        }
                    }
                }
            }
            (bq, bi, bj)
        };
        let _ = best_q;

        let dij = dist[best_i * m + best_j].max(1e-6);
        let u_node = cur_ids[best_i];
        let v_node = cur_ids[best_j];
        let w_node = *next_node;
        *next_node += 1;
        node_labels.insert(w_node, format!("N{w_node}"));
        adj.insert(w_node, vec![u_node, v_node]);
        adj.entry(u_node).or_default().push(w_node);
        adj.entry(v_node).or_default().push(w_node);

        let li_raw = 0.5 * dij + (r_sum[best_i] - r_sum[best_j]) / (2.0 * denom);
        let li = li_raw.max(0.0);
        let lj = (dij - li).max(0.0);
        if let Some((ref mut el_map, leff)) = out_edge_lens {
            el_map.insert(
                (u_node.min(w_node), u_node.max(w_node)),
                (li / leff.max(1.0)).clamp(5e-5, 2.5),
            );
            el_map.insert(
                (v_node.min(w_node), v_node.max(w_node)),
                (lj / leff.max(1.0)).clamp(5e-5, 2.5),
            );
        }
        let vij = vmat[best_i * m + best_j];
        let lambda = if vij > 1e-12 {
            let mut v_diff = 0.0_f64;
            for k in 0..m {
                if alive[k] && k != best_i && k != best_j {
                    v_diff += vmat[best_j * m + k] - vmat[best_i * m + k];
                }
            }
            (0.5 + v_diff / (2.0 * denom * vij)).clamp(0.0, 1.0)
        } else {
            0.5
        };

        let mut new_r_i = 0.0_f64;
        for k in 0..m {
            if alive[k] && k != best_i && k != best_j {
                let d_ik = dist[best_i * m + k];
                let d_jk = dist[best_j * m + k];
                let d_wk = (lambda * (d_ik - li) + (1.0 - lambda) * (d_jk - lj)).max(0.0);
                let v_wk = (lambda * vmat[best_i * m + k]
                    + (1.0 - lambda) * vmat[best_j * m + k]
                    - lambda * (1.0 - lambda) * vij)
                    .max(0.0);
                r_sum[k] = r_sum[k] - d_ik - d_jk + d_wk;
                dist[best_i * m + k] = d_wk;
                dist[k * m + best_i] = d_wk;
                vmat[best_i * m + k] = v_wk;
                vmat[k * m + best_i] = v_wk;
                new_r_i += d_wk;
            }
        }
        alive[best_j] = false;
        dist[best_i * m + best_i] = 0.0;
        vmat[best_i * m + best_i] = 0.0;
        r_sum[best_i] = new_r_i;
        cur_ids[best_i] = w_node;
        n_rem -= 1;
    }

    let rem_idx: Vec<usize> = (0..m).filter(|&i| alive[i]).collect();
    if rem_idx.len() == 3 {
        let w = *next_node;
        *next_node += 1;
        node_labels.insert(w, format!("N{w}"));
        let (i0, i1, i2) = (rem_idx[0], rem_idx[1], rem_idx[2]);
        let (u0, u1, u2) = (cur_ids[i0], cur_ids[i1], cur_ids[i2]);
        adj.insert(w, vec![u0, u1, u2]);
        for &x in &[u0, u1, u2] {
            adj.entry(x).or_default().push(w);
        }
        if let Some((ref mut el_map, leff)) = out_edge_lens {
            let (d01, d02, d12) = (dist[i0 * m + i1], dist[i0 * m + i2], dist[i1 * m + i2]);
            let ls = [
                0.5 * (d01 + d02 - d12),
                0.5 * (d01 + d12 - d02),
                0.5 * (d02 + d12 - d01),
            ];
            for (&ux, &lx) in [u0, u1, u2].iter().zip(&ls) {
                el_map.insert(
                    (ux.min(w), ux.max(w)),
                    (lx / leff.max(1.0)).clamp(5e-5, 2.5),
                );
            }
        }
    }
}

#[derive(Clone, Copy)]
struct NtUpLeafOp {
    dst: usize,
    e_idx: usize,
    leaf: usize,
}

#[derive(Clone, Copy)]
struct NtMsgIntOp {
    dst: usize,
    c0: usize,
    c1: usize,
    e_idx: usize,
}

#[derive(Clone, Copy)]
struct NtNniTask {
    a0: usize,
    b0: usize,
    c0: usize,
    d0: usize,
    eval_swaps: bool,
}

#[derive(Clone, Copy)]
struct NtLeafTask {
    leaf: usize,
    o0: usize,
    o1: usize,
}

#[derive(Clone, Copy)]
struct NtSprTask {
    m_slots: [usize; 5],
    e_left: usize,
    e_right: usize,
}

/// Condensed-subtree window on an unrooted binary tree: `M` boundary super-leaves
/// `(ext_node, win_internal_node)` surrounding `M - 2` internal nodes.
///
/// Algorithmic credit & relationship to VecME (Bhatt et al., 2026, "Vectorised tree search
/// for evolutionary inference of millions of sequences", bioRxiv 10.64898/2026.12.14.773891v1):
/// - **Shared idea:** Decomposing a large tree into coarse-to-fine overlapping windows of
///   condensed subtrees ("super-leaves") so that macro-clades and misplaced taxa can jump
///   across bucket boundaries in a single pass rather than getting trapped in radius-1/2 local
///   minima, while batching independent rearrangements across windows.
/// - **Key differences in BUSHWHACKER (`--window-spr`):**
///   1. *Exact `GTR+CAT8` Felsenstein likelihood* instead of pairwise Balanced Minimum Evolution
///      (BME): each condensed boundary clade is summarized by its exact marginal Felsenstein
///      conditional likelihood vector (zero 64-representative distance approximation).
///   2. *$O(M)$ Chapman–Kolmogorov semigroup DFS scoring* (`P(t_au + t_bu) v_b = P(t_au) m_{b->u}`)
///      to evaluate regrafting each boundary super-leaf onto every other edge in the window.
///   3. *MDL polytomy contraction & bootstrap-free `P_local` support* retained downstream:
///      unsupported binary splits are still collapsed into calibrated hubs rather than forcing
///      a binary tree and requiring Felsenstein bootstrapping.
struct NtCondensedWindow {
    internal_set: HashSet<usize>,
    /// Boundary edges `(ext, win)` where `win` is inside the window and `ext` is outside.
    boundary_edges: Vec<(usize, usize)>,
}

/// Find the deterministic tree centroid internal node (minimizing maximum component leaf count)
/// and compute rooted subtree leaf sizes relative to that centroid.
fn nt_find_centroid_and_sizes(
    adj: &BTreeMap<usize, Vec<usize>>,
    n: usize,
) -> (usize, HashMap<usize, usize>, HashMap<usize, usize>) {
    let root0 = adj
        .iter()
        .find(|(&u, nbs)| u >= n && nbs.len() == 3)
        .map(|(&u, _)| u)
        .unwrap_or(n);
    let mut order = vec![root0];
    let mut parent: HashMap<usize, usize> = HashMap::with_capacity(2 * n);
    let mut head = 0usize;
    while head < order.len() {
        let u = order[head];
        head += 1;
        if let Some(nbs) = adj.get(&u) {
            for &nb in nbs {
                if nb != root0 && !parent.contains_key(&nb) {
                    parent.insert(nb, u);
                    order.push(nb);
                }
            }
        }
    }
    let mut sub_sz: HashMap<usize, usize> = HashMap::with_capacity(2 * n);
    for &u in order.iter().rev() {
        if u < n {
            sub_sz.insert(u, 1);
        } else {
            let p_opt = parent.get(&u).copied();
            let mut s = 0usize;
            if let Some(nbs) = adj.get(&u) {
                for &nb in nbs {
                    if Some(nb) != p_opt {
                        s += sub_sz.get(&nb).copied().unwrap_or(0);
                    }
                }
            }
            sub_sz.insert(u, s);
        }
    }
    let total = sub_sz.get(&root0).copied().unwrap_or(n);
    let mut best_u = root0;
    let mut best_max = usize::MAX;
    for &u in &order {
        if u < n {
            continue;
        }
        let p_opt = parent.get(&u).copied();
        let mut mx = total.saturating_sub(sub_sz.get(&u).copied().unwrap_or(0));
        if let Some(nbs) = adj.get(&u) {
            for &nb in nbs {
                if Some(nb) != p_opt {
                    mx = mx.max(sub_sz.get(&nb).copied().unwrap_or(0));
                }
            }
        }
        if mx < best_max || (mx == best_max && u < best_u) {
            best_max = mx;
            best_u = u;
        }
    }
    (best_u, parent, sub_sz)
}

/// Extract a connected condensed-subtree window of up to `target_m` boundary super-leaves
/// around `seed_internal`. When `coarse_by_size` is true, greedily expands the frontier
/// edge with the largest outside clade size (global coarse backbone); otherwise expands
/// in deterministic BFS order (balanced local/intermediate neighborhood).
fn nt_extract_condensed_window(
    adj: &BTreeMap<usize, Vec<usize>>,
    n: usize,
    seed_internal: usize,
    target_m: usize,
    coarse_by_size: bool,
    parent_ref: &HashMap<usize, usize>,
    sub_sz_ref: &HashMap<usize, usize>,
) -> Option<NtCondensedWindow> {
    let seed_nbs = adj.get(&seed_internal)?;
    if seed_internal < n || seed_nbs.len() != 3 {
        return None;
    }
    let edge_outside_sz = |ext: usize, win: usize| -> usize {
        if ext < n {
            return 1;
        }
        if parent_ref.get(&ext).copied() == Some(win) {
            sub_sz_ref.get(&ext).copied().unwrap_or(1)
        } else {
            n.saturating_sub(sub_sz_ref.get(&win).copied().unwrap_or(1))
        }
    };

    let mut internal_set: HashSet<usize> = HashSet::with_capacity(target_m);
    internal_set.insert(seed_internal);
    let mut frontier: Vec<(usize, usize)> = seed_nbs
        .iter()
        .copied()
        .map(|nb| (nb, seed_internal))
        .collect();
    frontier.sort_unstable();

    while frontier.len() < target_m {
        let pick_idx = if coarse_by_size {
            frontier
                .iter()
                .enumerate()
                .filter(|(_, &(ext, _))| {
                    ext >= n
                        && !internal_set.contains(&ext)
                        && adj.get(&ext).map(|v| v.len()).unwrap_or(0) == 3
                })
                .max_by(|(_, &(e1, w1)), (_, &(e2, w2))| {
                    edge_outside_sz(e1, w1)
                        .cmp(&edge_outside_sz(e2, w2))
                        .then_with(|| e2.cmp(&e1))
                        .then_with(|| w2.cmp(&w1))
                })
                .map(|(i, _)| i)
        } else {
            frontier.iter().position(|&(ext, _)| {
                ext >= n
                    && !internal_set.contains(&ext)
                    && adj.get(&ext).map(|v| v.len()).unwrap_or(0) == 3
            })
        };
        let Some(idx) = pick_idx else {
            break;
        };
        let (ext, win) = frontier.remove(idx);
        internal_set.insert(ext);
        let mut new_ch: Vec<usize> = adj[&ext]
            .iter()
            .copied()
            .filter(|&nb| nb != win)
            .collect();
        new_ch.sort_unstable();
        for ch in new_ch {
            frontier.push((ch, ext));
        }
    }
    if frontier.len() < 5 {
        return None;
    }
    frontier.sort_unstable();
    Some(NtCondensedWindow {
        internal_set,
        boundary_edges: frontier,
    })
}

/// Build a deterministic multi-window cover of the tree at window size `target_m`.
/// `shifted = false` starts at the centroid and tiles outward; `shifted = true`
/// seeds windows on the boundary internal nodes of the primary cover so taxa near
/// window boundaries move into the center of a window.
fn nt_build_window_cover(
    adj: &BTreeMap<usize, Vec<usize>>,
    n: usize,
    target_m: usize,
    shifted: bool,
    centroid: usize,
    parent_ref: &HashMap<usize, usize>,
    sub_sz_ref: &HashMap<usize, usize>,
) -> Vec<NtCondensedWindow> {
    let mut primary_windows: Vec<NtCondensedWindow> = Vec::new();
    let mut covered: HashSet<usize> = HashSet::with_capacity(n);
    let mut seeds: VecDeque<usize> = VecDeque::from([centroid]);
    let mut boundary_seeds: Vec<usize> = Vec::new();
    let mut seen_bseed: HashSet<usize> = HashSet::new();

    while let Some(seed) = seeds.pop_front() {
        if covered.contains(&seed) {
            continue;
        }
        let Some(win) = nt_extract_condensed_window(
            adj, n, seed, target_m, false, parent_ref, sub_sz_ref,
        ) else {
            continue;
        };
        for &u in &win.internal_set {
            covered.insert(u);
        }
        for &(ext, _) in &win.boundary_edges {
            if ext >= n && adj.get(&ext).map(|v| v.len()).unwrap_or(0) == 3 {
                if !covered.contains(&ext) {
                    seeds.push_back(ext);
                }
                if seen_bseed.insert(ext) {
                    boundary_seeds.push(ext);
                }
            }
        }
        primary_windows.push(win);
    }

    if !shifted {
        return primary_windows;
    }

    let mut shifted_windows: Vec<NtCondensedWindow> = Vec::new();
    let mut shifted_cov: HashSet<usize> = HashSet::with_capacity(n);
    for bseed in boundary_seeds {
        if shifted_cov.contains(&bseed) {
            continue;
        }
        let Some(win) = nt_extract_condensed_window(
            adj, n, bseed, target_m, false, parent_ref, sub_sz_ref,
        ) else {
            continue;
        };
        for &u in &win.internal_set {
            shifted_cov.insert(u);
        }
        shifted_windows.push(win);
    }
    shifted_windows
}

/// Find the unique simple path of nodes from `start` to `goal` in tree `adj`.
fn nt_find_tree_path(
    adj: &BTreeMap<usize, Vec<usize>>,
    start: usize,
    goal: usize,
) -> Option<Vec<usize>> {
    let mut parent: HashMap<usize, usize> = HashMap::new();
    let mut q: VecDeque<usize> = VecDeque::from([start]);
    parent.insert(start, usize::MAX);
    while let Some(u) = q.pop_front() {
        if u == goal {
            let mut path = Vec::new();
            let mut cur = goal;
            while cur != usize::MAX {
                path.push(cur);
                cur = parent[&cur];
            }
            return Some(path);
        }
        if let Some(nbs) = adj.get(&u) {
            for &nb in nbs {
                if !parent.contains_key(&nb) {
                    parent.insert(nb, u);
                    q.push_back(nb);
                }
            }
        }
    }
    None
}

struct NtGtrTile {
    cat: usize,
    weights: [f32; NT_TILE],
    /// 4-bit IUPAC masks (`1..15`) for each leaf across the 64 sites in this tile.
    leaf_masks: Vec<[u8; NT_TILE]>,
}

#[inline(always)]
fn nt_mul_norm4_soa(
    m1: &[[f32; NT_TILE]; 4],
    m2: &[[f32; NT_TILE]; 4],
    out_norm: &mut [[f32; NT_TILE]; 4],
    out_lsc: &mut [f32; NT_TILE],
) {
    let mut mx = [1e-37_f32; NT_TILE];
    for a in 0..4 {
        let r1 = &m1[a];
        let r2 = &m2[a];
        let ro = &mut out_norm[a];
        for s in 0..NT_TILE {
            let v = r1[s] * r2[s];
            ro[s] = v;
            if v > mx[s] {
                mx[s] = v;
            }
        }
    }
    let mut inv_mx = [0.0_f32; NT_TILE];
    for s in 0..NT_TILE {
        inv_mx[s] = 1.0_f32 / mx[s];
        out_lsc[s] = ln_f32_noerrno(mx[s]);
    }
    for a in 0..4 {
        let ro = &mut out_norm[a];
        for s in 0..NT_TILE {
            ro[s] *= inv_mx[s];
        }
    }
}

#[inline(always)]
fn nt_matmul4_soa(
    mat: &[[f32; 4]; 4],
    inp: &[[f32; NT_TILE]; 4],
    out: &mut [[f32; NT_TILE]; 4],
) {
    let (in0, in1, in2, in3) = (&inp[0], &inp[1], &inp[2], &inp[3]);
    for a in 0..4 {
        let m = &mat[a];
        let (m0, m1, m2, m3) = (m[0], m[1], m[2], m[3]);
        let oa = &mut out[a];
        for s in 0..NT_TILE {
            oa[s] = m0 * in0[s] + m1 * in1[s] + m2 * in2[s] + m3 * in3[s];
        }
    }
}

fn nt_compile_tree_ops(
    adj: &BTreeMap<usize, Vec<usize>>,
    edge_lens: &HashMap<(usize, usize), f64>,
    n: usize,
) -> (
    usize,
    Vec<f32>,
    HashMap<(usize, usize), usize>,
    HashMap<(usize, usize), usize>,
    Vec<NtUpLeafOp>,
    Vec<NtMsgIntOp>,
    Vec<NtMsgIntOp>,
) {
    let root = adj
        .iter()
        .find(|(&u, nbs)| u >= n && nbs.len() == 3)
        .map(|(&u, _)| u)
        .unwrap_or(n);
    let mut order = vec![root];
    let mut parent: HashMap<usize, usize> = HashMap::with_capacity(2 * n);
    let mut head = 0usize;
    while head < order.len() {
        let u = order[head];
        head += 1;
        if let Some(nbs) = adj.get(&u) {
            for &nb in nbs {
                if nb != root && !parent.contains_key(&nb) {
                    parent.insert(nb, u);
                    order.push(nb);
                }
            }
        }
    }

    let mut undir_idx: HashMap<(usize, usize), usize> = HashMap::with_capacity(2 * n);
    let mut undir_lens: Vec<f32> = Vec::with_capacity(2 * n);
    for (&u, nbs) in adj {
        for &v in nbs {
            if u < v {
                let idx = undir_lens.len();
                undir_idx.insert((u, v), idx);
                let t = edge_lens.get(&(u, v)).copied().unwrap_or(0.02) as f32;
                undir_lens.push(t.clamp(3e-5_f32, 2.5_f32));
            }
        }
    }

    let mut dir_slot: HashMap<(usize, usize), usize> = HashMap::with_capacity(3 * n);
    let mut n_slots = 0usize;
    for (&v, nbs) in adj {
        if v >= n {
            for &u in nbs {
                dir_slot.insert((u, v), n_slots);
                n_slots += 1;
            }
        }
    }

    let mut up_leaf = Vec::with_capacity(n);
    let mut up_int = Vec::with_capacity(n);
    for &u in order[1..].iter().rev() {
        let p = parent[&u];
        let dst = dir_slot[&(u, p)];
        let e_idx = undir_idx[&(u.min(p), u.max(p))];
        if u < n {
            up_leaf.push(NtUpLeafOp { dst, e_idx, leaf: u });
        } else {
            let mut chs = adj[&u].iter().copied().filter(|&nb| nb != p);
            let ch0 = chs.next().unwrap();
            let ch1 = chs.next().unwrap();
            up_int.push(NtMsgIntOp {
                dst,
                c0: dir_slot[&(ch0, u)],
                c1: dir_slot[&(ch1, u)],
                e_idx,
            });
        }
    }

    let mut down_int = Vec::with_capacity(2 * n);
    for &u in &order {
        if u < n {
            continue;
        }
        let p_opt = parent.get(&u).copied();
        let nbs = &adj[&u];
        for &ch in nbs {
            if Some(ch) == p_opt || ch < n {
                continue;
            }
            let mut oths = nbs.iter().copied().filter(|&nb| nb != ch);
            let o0 = oths.next().unwrap();
            let o1 = oths.next().unwrap();
            down_int.push(NtMsgIntOp {
                dst: dir_slot[&(u, ch)],
                c0: dir_slot[&(o0, u)],
                c1: dir_slot[&(o1, u)],
                e_idx: undir_idx[&(u.min(ch), u.max(ch))],
            });
        }
    }

    (n_slots, undir_lens, undir_idx, dir_slot, up_leaf, up_int, down_int)
}

#[inline]
fn nt_populate_tile_messages(
    tile: &NtGtrTile,
    p_iupac_cat: &[[[f32; 16]; 4]],
    p_int_cat: &[[[f32; 4]; 4]],
    up_leaf: &[NtUpLeafOp],
    up_int: &[NtMsgIntOp],
    down_int: &[NtMsgIntOp],
    msg_buf: &mut [[[f32; NT_TILE]; 4]],
    lsc_buf: &mut [[f32; NT_TILE]],
) {
    let mut vn = [[0.0_f32; NT_TILE]; 4];
    let mut mx_ln = [0.0_f32; NT_TILE];

    for op in up_leaf {
        let pm = &p_iupac_cat[op.e_idx];
        let st = &tile.leaf_masks[op.leaf];
        let out_m = &mut msg_buf[op.dst];
        for a in 0..4 {
            let pa = &pm[a];
            let oa = &mut out_m[a];
            for s in 0..NT_TILE {
                oa[s] = pa[(st[s] & 15) as usize];
            }
        }
        lsc_buf[op.dst] = [0.0_f32; NT_TILE];
    }

    for op in up_int {
        nt_mul_norm4_soa(&msg_buf[op.c0], &msg_buf[op.c1], &mut vn, &mut mx_ln);
        let l0 = lsc_buf[op.c0];
        let l1 = lsc_buf[op.c1];
        let lo = &mut lsc_buf[op.dst];
        for s in 0..NT_TILE {
            lo[s] = l0[s] + l1[s] + mx_ln[s];
        }
        nt_matmul4_soa(&p_int_cat[op.e_idx], &vn, &mut msg_buf[op.dst]);
    }

    for op in down_int {
        nt_mul_norm4_soa(&msg_buf[op.c0], &msg_buf[op.c1], &mut vn, &mut mx_ln);
        let l0 = lsc_buf[op.c0];
        let l1 = lsc_buf[op.c1];
        let lo = &mut lsc_buf[op.dst];
        for s in 0..NT_TILE {
            lo[s] = l0[s] + l1[s] + mx_ln[s];
        }
        nt_matmul4_soa(&p_int_cat[op.e_idx], &vn, &mut msg_buf[op.dst]);
    }
}

/// Parabolic log-space sub-grid branch-length, peak log-likelihood, and local Fisher curvature penalty.
#[inline]
fn refine_grid_peak_ln_t_with_curv(
    ll_slice: &[f64],
    grid: &[f32],
    min_bl: f64,
) -> (f64, f64, f64) {
    let mut kb = 0usize;
    for k in 1..NT_N_TGRID {
        if ll_slice[k] > ll_slice[kb] {
            kb = k;
        }
    }
    let mut best_ll = ll_slice[kb];
    let mut best_t = (grid[kb] as f64).max(min_bl);
    let mut fisher_pen = 0.0_f64;

    if kb >= 2 && kb + 1 < NT_N_TGRID {
        let d_minus = ll_slice[kb] - ll_slice[kb - 1];
        let d_plus = ll_slice[kb] - ll_slice[kb + 1];
        let denom = d_minus + d_plus;
        if d_minus >= 0.0 && d_plus >= 0.0 && denom > 1e-9 {
            let delta = (0.5 * (d_minus - d_plus) / denom).clamp(-0.45, 0.45);
            let x_m = (grid[kb - 1] as f64).ln();
            let x_0 = (grid[kb] as f64).ln();
            let x_p = (grid[kb + 1] as f64).ln();
            let step = 0.5 * (x_p - x_m);
            best_t = (x_0 + delta * step).exp().max(min_bl);
            best_ll += 0.25 * delta * (d_minus - d_plus);
            let curv_ln_t = (denom / (step * step)).max(0.0);
            fisher_pen = 0.5 * (1.0 + curv_ln_t / std::f64::consts::TAU).ln();
        }
    }
    let dll = (best_ll - ll_slice[0]).max(0.0);
    (dll, best_t, fisher_pen)
}

#[inline]
fn refine_grid_peak_ln_t(ll_slice: &[f64], grid: &[f32], min_bl: f64) -> (f64, f64) {
    let (dll, best_t, _) = refine_grid_peak_ln_t_with_curv(ll_slice, grid, min_bl);
    (dll, best_t)
}

/// Site-tiled 4-state `GTR+CAT8` Eigen-Felsenstein-Rissanen MDL topology refinement (`NNI + LeafMLE + SPR2`)
/// and branch-support / MLE branch-length scorer.
/// Returns `(HashMap<(u_min, v_max), (delta_ll_vs_zero, t_mle)>, emp_rate_scale)`.
pub fn refine_and_score_nt_gtr_mdl(
    adj: &mut BTreeMap<usize, Vec<usize>>,
    edge_lens: &mut HashMap<(usize, usize), f64>,
    mat: &[i8],
    bitmasks: &[u8],
    n: usize,
    l: usize,
    l_eff: f64,
) -> (HashMap<(usize, usize), (f64, f64)>, f64) {
    refine_and_score_nt_gtr_mdl_opts(adj, edge_lens, mat, bitmasks, n, l, l_eff, false)
}

pub fn refine_and_score_nt_gtr_mdl_opts(
    adj: &mut BTreeMap<usize, Vec<usize>>,
    edge_lens: &mut HashMap<(usize, usize), f64>,
    mat: &[i8],
    bitmasks: &[u8],
    n: usize,
    l: usize,
    l_eff: f64,
    empirical_alpha: bool,
) -> (HashMap<(usize, usize), (f64, f64)>, f64) {
    refine_and_score_nt_gtr_mdl_full(adj, edge_lens, mat, bitmasks, n, l, l_eff, empirical_alpha, false)
}

#[allow(clippy::too_many_arguments)]
pub fn refine_and_score_nt_gtr_mdl_full(
    adj: &mut BTreeMap<usize, Vec<usize>>,
    edge_lens: &mut HashMap<(usize, usize), f64>,
    mat: &[i8],
    bitmasks: &[u8],
    n: usize,
    l: usize,
    l_eff: f64,
    empirical_alpha: bool,
    window_spr: bool,
) -> (HashMap<(usize, usize), (f64, f64)>, f64) {
    refine_and_score_nt_gtr_mdl_ext(
        adj,
        edge_lens,
        mat,
        bitmasks,
        n,
        l,
        l_eff,
        empirical_alpha,
        window_spr,
        false,
        false,
    )
    .0
}

/// Extended `GTR+CAT8` refinement returning `((edge_stats, emp_rate_scale), kh_early_stops)`.
/// When `early_stop` or `fast_mode` is set, applies Kishino–Hasegawa (1989) paired site-SE
/// anti-over-optimization early stopping across NNI, `--window-spr`, and SPR2 cascades.
#[allow(clippy::too_many_arguments)]
pub fn refine_and_score_nt_gtr_mdl_ext(
    adj: &mut BTreeMap<usize, Vec<usize>>,
    edge_lens: &mut HashMap<(usize, usize), f64>,
    mat: &[i8],
    bitmasks: &[u8],
    n: usize,
    l: usize,
    l_eff: f64,
    empirical_alpha: bool,
    window_spr: bool,
    early_stop: bool,
    fast_mode: bool,
) -> ((HashMap<(usize, usize), (f64, f64)>, f64), usize) {
    let use_kh = early_stop || fast_mode;
    let gtr = estimate_empirical_gtr_eigensystem(mat, n, l);
    let min_bl = (0.20 / l_eff.max(1.0)).clamp(1e-6, 1e-3);
    if n < 4 || l == 0 {
        let map = edge_lens
            .iter()
            .map(|(&k, &t)| (k, ((t * l_eff * 2.0).max(0.0), t.max(min_bl))))
            .collect();
        return ((map, gtr.emp_rate_scale), 0);
    }

    for (&u, nbs) in adj.iter() {
        for &v in nbs {
            if u < v {
                edge_lens.entry((u, v)).or_insert(0.02);
            }
        }
    }

    // 1. Preorder traversal on initial BioNJ tree for parallel Fitch step counts
    let root0 = adj
        .iter()
        .find(|(&u, nbs)| u >= n && nbs.len() == 3)
        .map(|(&u, _)| u)
        .unwrap_or(n);
    let mut order0 = vec![root0];
    let mut parent0: HashMap<usize, usize> = HashMap::with_capacity(2 * n);
    let mut h0 = 0usize;
    while h0 < order0.len() {
        let u = order0[h0];
        h0 += 1;
        if let Some(nbs) = adj.get(&u) {
            for &nb in nbs {
                if nb != root0 && !parent0.contains_key(&nb) {
                    parent0.insert(nb, u);
                    order0.push(nb);
                }
            }
        }
    }

    let post_int: Vec<(usize, Vec<usize>)> = order0
        .iter()
        .rev()
        .copied()
        .filter(|&u| u >= n)
        .map(|u| {
            let p_opt = parent0.get(&u).copied();
            let chs: Vec<usize> = adj[&u]
                .iter()
                .copied()
                .filter(|&nb| Some(nb) != p_opt)
                .collect();
            (u, chs)
        })
        .collect();

    // Parallel block-wise computation of `n_val` and Fitch `steps` across 512-column blocks
    let block_w = 512usize;
    let n_blocks = (l + block_w - 1) / block_w;
    let eval_fitch_block = |b_idx: usize| -> Vec<(usize, u32, u32)> {
        let col_s = b_idx * block_w;
        let col_e = (col_s + block_w).min(l);
        let cw = col_e - col_s;
        let mut nv = vec![0_u32; cw];
        for i in 0..n {
            let row = &bitmasks[i * l + col_s..i * l + col_e];
            for k in 0..cw {
                if row[k] != 15 && row[k] != 0 {
                    nv[k] += 1;
                }
            }
        }
        let active_local: Vec<usize> = (0..cw).filter(|&k| nv[k] >= 2).collect();
        if active_local.is_empty() {
            return Vec::new();
        }
        let aw = active_local.len();
        let mut st_cnt = vec![0_u32; aw];
        let mut fmask: Vec<Vec<u8>> = vec![Vec::new(); 2 * n + 4];
        for i in 0..n {
            let row = &bitmasks[i * l + col_s..i * l + col_e];
            let mut v = Vec::with_capacity(aw);
            for &k in &active_local {
                let m = row[k] & 15;
                v.push(if m == 0 { 15 } else { m });
            }
            fmask[i] = v;
        }
        for (u, chs) in &post_int {
            if chs.is_empty() {
                continue;
            }
            let mut cur = std::mem::take(&mut fmask[chs[0]]);
            for &cn in &chs[1..] {
                let mc = std::mem::take(&mut fmask[cn]);
                for idx in 0..aw {
                    let inter = cur[idx] & mc[idx];
                    if inter != 0 {
                        cur[idx] = inter;
                    } else {
                        if cur[idx] != 15 && mc[idx] != 15 {
                            st_cnt[idx] += 1;
                        }
                        cur[idx] |= mc[idx];
                    }
                }
            }
            if *u >= fmask.len() {
                fmask.resize(*u + 1, Vec::new());
            }
            fmask[*u] = cur;
        }
        active_local
            .into_iter()
            .enumerate()
            .map(|(idx, k)| (col_s + k, nv[k], st_cnt[idx]))
            .collect()
    };

    #[cfg(not(target_arch = "wasm32"))]
    let block_res: Vec<Vec<(usize, u32, u32)>> =
        (0..n_blocks).into_par_iter().map(eval_fitch_block).collect();
    #[cfg(target_arch = "wasm32")]
    let block_res: Vec<Vec<(usize, u32, u32)>> =
        (0..n_blocks).map(eval_fitch_block).collect();

    let mut active_meta: Vec<(usize, u32, u32)> = Vec::with_capacity(l);
    for br in block_res {
        active_meta.extend(br);
    }
    if active_meta.is_empty() {
        let mut out = HashMap::new();
        for (&u, nbs) in adj.iter() {
            for &v in nbs {
                if u < v {
                    out.insert((u, v), (0.0, min_bl));
                }
            }
        }
        return ((out, gtr.emp_rate_scale), 0);
    }

    let mut sum_steps = 0.0_f64;
    let mut sum_nv = 0.0_f64;
    for &(_, nv, st) in &active_meta {
        sum_steps += st as f64;
        sum_nv += nv as f64;
    }
    let steps_per_nv = (sum_steps / sum_nv.max(1.0)).max(1e-6);
    let (cat_rates, eb_prior, clamp_lo, clamp_hi) = if empirical_alpha {
        let pairs: Vec<(u32, u32)> = active_meta.iter().map(|&(_, nv, st)| (st, nv)).collect();
        let alpha_hat = crate::estimate_gamma_alpha_from_fitch(&pairs);
        let r = crate::gamma_octile_rates(alpha_hat);
        (r, alpha_hat, (r[0] as f64) * 0.5, (r[NT_N_CATS - 1] as f64) * 1.5)
    } else {
        (NT_CAT_RATES, 1.5, 0.065, 3.10)
    };
    let ln_cats: [f64; NT_N_CATS] = std::array::from_fn(|c| (cat_rates[c] as f64).ln());

    // Parallel block-transposed extraction of `(cat, col_pattern)`
    let extract_pat_chunk = |meta_chunk: &[(usize, u32, u32)]| -> Vec<(u8, Vec<u8>)> {
        let cw = meta_chunk.len();
        let mut pats: Vec<Vec<u8>> = (0..cw).map(|_| vec![15_u8; n]).collect();
        for i in 0..n {
            let row = &bitmasks[i * l..(i + 1) * l];
            for (k, &(col, _, _)) in meta_chunk.iter().enumerate() {
                let m = row[col] & 15;
                pats[k][i] = if m == 0 { 15 } else { m };
            }
        }
        meta_chunk
            .iter()
            .zip(pats)
            .map(|(&(_, nv, st), pat)| {
                let exp_steps = steps_per_nv * (nv as f64);
                let rel = ((eb_prior + st as f64) / (eb_prior + exp_steps)).clamp(clamp_lo, clamp_hi);
                let ln_rel = rel.ln();
                let mut best_c = 0usize;
                let mut best_d = (ln_rel - ln_cats[0]).abs();
                for c in 1..NT_N_CATS {
                    let d = (ln_rel - ln_cats[c]).abs();
                    if d < best_d {
                        best_d = d;
                        best_c = c;
                    }
                }
                (best_c as u8, pat)
            })
            .collect()
    };

    #[cfg(not(target_arch = "wasm32"))]
    let pat_batches: Vec<Vec<(u8, Vec<u8>)>> = active_meta
        .par_chunks(256)
        .map(extract_pat_chunk)
        .collect();
    #[cfg(target_arch = "wasm32")]
    let pat_batches: Vec<Vec<(u8, Vec<u8>)>> =
        active_meta.chunks(256).map(extract_pat_chunk).collect();
    active_meta.clear();

    let mut cat_vecs: Vec<Vec<Vec<u8>>> = (0..NT_N_CATS).map(|_| Vec::new()).collect();
    for batch in pat_batches {
        for (c, pat) in batch {
            cat_vecs[c as usize].push(pat);
        }
    }

    // Parallel sort + exact RLE deduplication within each category (100% deterministic order)
    #[cfg(not(target_arch = "wasm32"))]
    let dedup_cats: Vec<(usize, Vec<(Vec<u8>, u32)>)> = cat_vecs
        .into_par_iter()
        .enumerate()
        .map(|(c, mut v)| {
            if v.is_empty() {
                return (c, Vec::new());
            }
            v.par_sort_unstable();
            let mut entries: Vec<(Vec<u8>, u32)> = Vec::with_capacity(v.len());
            for pat in v {
                if let Some(last) = entries.last_mut() {
                    if last.0 == pat {
                        last.1 += 1;
                        continue;
                    }
                }
                entries.push((pat, 1));
            }
            (c, entries)
        })
        .collect();

    #[cfg(target_arch = "wasm32")]
    let dedup_cats: Vec<(usize, Vec<(Vec<u8>, u32)>)> = cat_vecs
        .into_iter()
        .enumerate()
        .map(|(c, mut v)| {
            if v.is_empty() {
                return (c, Vec::new());
            }
            v.sort_unstable();
            let mut entries: Vec<(Vec<u8>, u32)> = Vec::with_capacity(v.len());
            for pat in v {
                if let Some(last) = entries.last_mut() {
                    if last.0 == pat {
                        last.1 += 1;
                        continue;
                    }
                }
                entries.push((pat, 1));
            }
            (c, entries)
        })
        .collect();

    let mut tiles: Vec<NtGtrTile> = Vec::new();
    for (c, entries) in dedup_cats {
        if entries.is_empty() {
            continue;
        }
        for chunk in entries.chunks(NT_TILE) {
            let mut weights = [0.0_f32; NT_TILE];
            let mut leaf_masks = vec![[15_u8; NT_TILE]; n];
            for (s, (pat, mult)) in chunk.iter().enumerate() {
                weights[s] = *mult as f32;
                for i in 0..n {
                    leaf_masks[i][s] = pat[i];
                }
            }
            tiles.push(NtGtrTile {
                cat: c,
                weights,
                leaf_masks,
            });
        }
    }

    // Precompute eigen-grid tables and leaf IUPAC lookup tables in f32
    let w_mat = gtr.w_mat;
    let mut eg_cat_grid = [[[0.0_f32; 4]; NT_N_TGRID]; NT_N_CATS];
    let mut pb_leaf_cat_grid = [[[[0.0_f32; 4]; 16]; NT_N_TGRID]; NT_N_CATS];
    for c in 0..NT_N_CATS {
        let cr = cat_rates[c];
        for k in 0..NT_N_TGRID {
            let tau = (cr * NT_T_GRID[k]) as f64;
            eg_cat_grid[c][k][0] = 1.0_f32;
            for r in 1..4 {
                eg_cat_grid[c][k][r] = (gtr.evals[r] * tau).exp() as f32;
            }
            let pm16 = gtr.trans_mat_iupac16(cr * NT_T_LEAF_GRID[k]);
            for m in 0..16 {
                for a in 0..4 {
                    pb_leaf_cat_grid[c][k][m][a] = (gtr.pi[a] as f32) * pm16[a][m];
                }
            }
        }
    }

    let build_cat_pmats =
        |undir_lens: &[f32]| -> (Vec<Vec<[[f32; 16]; 4]>>, Vec<Vec<[[f32; 4]; 4]>>) {
            let mut iupac_cats = Vec::with_capacity(NT_N_CATS);
            let mut int_cats = Vec::with_capacity(NT_N_CATS);
            for &cr in &cat_rates {
                let mut iu = Vec::with_capacity(undir_lens.len());
                let mut im = Vec::with_capacity(undir_lens.len());
                for &t in undir_lens {
                    let tau = cr * t;
                    iu.push(gtr.trans_mat_iupac16(tau));
                    im.push(gtr.trans_mat4(tau));
                }
                iupac_cats.push(iu);
                int_cats.push(im);
            }
            (iupac_cats, int_cats)
        };

    let run_nni_pass = |adj: &mut BTreeMap<usize, Vec<usize>>,
                        edge_lens: &mut HashMap<(usize, usize), f64>,
                        prev_sup: &HashMap<(usize, usize), f64>,
                        touched: &HashSet<usize>,
                        apply_swaps: bool|
     -> (usize, HashMap<(usize, usize), (f64, f64)>, HashSet<usize>) {
        let (n_slots, undir_lens, _undir_idx, dir_slot, up_leaf, up_int, down_int) =
            nt_compile_tree_ops(adj, edge_lens, n);
        let mut int_edges = Vec::new();
        for (&u, nbs) in adj.iter() {
            if u >= n && nbs.len() == 3 {
                for &v in nbs {
                    if u < v && v >= n && adj.get(&v).map(|x| x.len()).unwrap_or(0) == 3 {
                        int_edges.push((u, v));
                    }
                }
            }
        }
        if int_edges.is_empty() {
            return (0, HashMap::new(), HashSet::new());
        }

        let nni_tasks: Vec<NtNniTask> = int_edges
            .iter()
            .map(|&(u, v)| {
                let mut nu = adj[&u].iter().copied().filter(|&x| x != v);
                let mut nv = adj[&v].iter().copied().filter(|&x| x != u);
                let a = nu.next().unwrap();
                let b = nu.next().unwrap();
                let c = nv.next().unwrap();
                let d = nv.next().unwrap();
                let eval_swaps = apply_swaps
                    && (prev_sup.is_empty()
                        || prev_sup.get(&(u, v)).copied().unwrap_or(0.0) < 30.0
                        || touched.contains(&u)
                        || touched.contains(&v)
                        || touched.contains(&a)
                        || touched.contains(&b)
                        || touched.contains(&c)
                        || touched.contains(&d));
                NtNniTask {
                    a0: dir_slot[&(a, u)],
                    b0: dir_slot[&(b, u)],
                    c0: dir_slot[&(c, v)],
                    d0: dir_slot[&(d, v)],
                    eval_swaps,
                }
            })
            .collect();

        let (p_iupac, p_int) = build_cat_pmats(&undir_lens);
        let n_ie = int_edges.len();
        let stride = 3 * NT_N_TGRID;

        let eval_chunk = |chunk: &[NtGtrTile]| -> Vec<f64> {
            let mut acc = vec![0.0_f64; n_ie * stride];
            let mut msg_buf = vec![[[0.0_f32; NT_TILE]; 4]; n_slots];
            let mut lsc_buf = vec![[0.0_f32; NT_TILE]; n_slots];
            let mut u_n = [[0.0_f32; NT_TILE]; 4];
            let mut v_n = [[0.0_f32; NT_TILE]; 4];
            let mut lsc_u = [0.0_f32; NT_TILE];
            let mut lsc_v = [0.0_f32; NT_TILE];
            let mut wu = [[0.0_f32; NT_TILE]; 4];
            let mut wv = [[0.0_f32; NT_TILE]; 4];
            let mut prod = [[0.0_f32; NT_TILE]; 4];

            for tile in chunk {
                nt_populate_tile_messages(
                    tile,
                    &p_iupac[tile.cat],
                    &p_int[tile.cat],
                    &up_leaf,
                    &up_int,
                    &down_int,
                    &mut msg_buf,
                    &mut lsc_buf,
                );
                let eg_grid = &eg_cat_grid[tile.cat];
                let wts = &tile.weights;

                for (ei, task) in nni_tasks.iter().enumerate() {
                    let la = &lsc_buf[task.a0];
                    let lb = &lsc_buf[task.b0];
                    let lc = &lsc_buf[task.c0];
                    let ld = &lsc_buf[task.d0];
                    let mut bsc = 0.0_f64;
                    for s in 0..NT_TILE {
                        bsc += (wts[s] as f64) * ((la[s] + lb[s] + lc[s] + ld[s]) as f64);
                    }
                    let n_topos = if task.eval_swaps { 3 } else { 1 };
                    let pairs = [
                        (task.a0, task.b0, task.c0, task.d0),
                        (task.a0, task.c0, task.b0, task.d0),
                        (task.a0, task.d0, task.c0, task.b0),
                    ];
                    for ti in 0..n_topos {
                        let (i_l1, i_l2, i_r1, i_r2) = pairs[ti];
                        nt_mul_norm4_soa(&msg_buf[i_l1], &msg_buf[i_l2], &mut u_n, &mut lsc_u);
                        nt_mul_norm4_soa(&msg_buf[i_r1], &msg_buf[i_r2], &mut v_n, &mut lsc_v);
                        let mut sc_uv = bsc;
                        for s in 0..NT_TILE {
                            sc_uv += (wts[s] as f64) * ((lsc_u[s] + lsc_v[s]) as f64);
                        }
                        nt_matmul4_soa(&w_mat, &u_n, &mut wu);
                        nt_matmul4_soa(&w_mat, &v_n, &mut wv);
                        for r in 0..4 {
                            for s in 0..NT_TILE {
                                prod[r][s] = wu[r][s] * wv[r][s];
                            }
                        }
                        let (pr0, pr1, pr2, pr3) = (&prod[0], &prod[1], &prod[2], &prod[3]);
                        let base_off = ei * stride + ti * NT_N_TGRID;
                        for k in 0..NT_N_TGRID {
                            let eg = &eg_grid[k];
                            let (e0, e1, e2, e3) = (eg[0], eg[1], eg[2], eg[3]);
                            let mut sum_ln = 0.0_f64;
                            for s in 0..NT_TILE {
                                let ps =
                                    e0 * pr0[s] + e1 * pr1[s] + e2 * pr2[s] + e3 * pr3[s];
                                sum_ln += (wts[s] as f64) * (ln_f32_noerrno(ps) as f64);
                            }
                            acc[base_off + k] += sc_uv + sum_ln;
                        }
                    }
                }
            }
            acc
        };

        let chunk_size = (tiles.len() / 64).clamp(1, 16);
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Vec<Vec<f64>> = tiles.par_chunks(chunk_size).map(eval_chunk).collect();
        #[cfg(target_arch = "wasm32")]
        let parts: Vec<Vec<f64>> = tiles.chunks(chunk_size).map(eval_chunk).collect();

        let mut total_ll = vec![0.0_f64; n_ie * stride];
        for p in parts {
            for idx in 0..total_ll.len() {
                total_ll[idx] += p[idx];
            }
        }

        let mut stats: HashMap<(usize, usize), (f64, f64)> = HashMap::with_capacity(n_ie);
        let mut moves: Vec<(f64, usize, usize, usize, f64)> = Vec::new();
        for (ei, &(u, v)) in int_edges.iter().enumerate() {
            let off0 = ei * stride;
            let (dll0, tmle0, pen0) = refine_grid_peak_ln_t_with_curv(
                &total_ll[off0..off0 + NT_N_TGRID],
                &NT_T_GRID,
                min_bl,
            );
            let mdl0 = total_ll[off0] + dll0 - pen0;
            stats.insert((u, v), (dll0, tmle0));
            edge_lens.insert((u, v), tmle0.max(3e-5));

            if nni_tasks[ei].eval_swaps {
                let off1 = off0 + NT_N_TGRID;
                let off2 = off0 + 2 * NT_N_TGRID;
                let (dll1, tmle1, pen1) = refine_grid_peak_ln_t_with_curv(
                    &total_ll[off1..off1 + NT_N_TGRID],
                    &NT_T_GRID,
                    min_bl,
                );
                let (dll2, tmle2, pen2) = refine_grid_peak_ln_t_with_curv(
                    &total_ll[off2..off2 + NT_N_TGRID],
                    &NT_T_GRID,
                    min_bl,
                );
                let mdl1 = total_ll[off1] + dll1 - pen1;
                let mdl2 = total_ll[off2] + dll2 - pen2;
                if mdl1 >= mdl2 && mdl1 > mdl0 + 1e-2 {
                    moves.push((mdl1 - mdl0, u, v, 1, tmle1.max(3e-5)));
                } else if mdl2 > mdl1 && mdl2 > mdl0 + 1e-2 {
                    moves.push((mdl2 - mdl0, u, v, 2, tmle2.max(3e-5)));
                }
            }
        }

        if !apply_swaps || moves.is_empty() {
            return (0, stats, HashSet::new());
        }

        moves.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut locked: HashSet<usize> = HashSet::new();
        let mut n_sw = 0usize;
        for (_gain, u, v, topo, nt) in moves {
            let mut nu = adj[&u].iter().copied().filter(|&x| x != v);
            let mut nv = adj[&v].iter().copied().filter(|&x| x != u);
            let a = nu.next().unwrap();
            let b = nu.next().unwrap();
            let c = nv.next().unwrap();
            let d = nv.next().unwrap();
            let all6 = [u, v, a, b, c, d];
            if all6.iter().any(|x| locked.contains(x)) {
                continue;
            }
            for &x in &all6 {
                locked.insert(x);
            }
            let sw = if topo == 1 { c } else { d };
            let len_v_sw = edge_lens
                .remove(&(v.min(sw), v.max(sw)))
                .unwrap_or(0.02);
            let len_u_b = edge_lens
                .remove(&(u.min(b), u.max(b)))
                .unwrap_or(0.02);
            adj.get_mut(&u).unwrap().retain(|&x| x != b);
            adj.get_mut(&b).unwrap().retain(|&x| x != u);
            adj.get_mut(&v).unwrap().retain(|&x| x != sw);
            adj.get_mut(&sw).unwrap().retain(|&x| x != v);
            adj.get_mut(&u).unwrap().push(sw);
            adj.get_mut(&sw).unwrap().push(u);
            adj.get_mut(&v).unwrap().push(b);
            adj.get_mut(&b).unwrap().push(v);
            edge_lens.insert((u.min(sw), u.max(sw)), len_v_sw);
            edge_lens.insert((v.min(b), v.max(b)), len_u_b);
            edge_lens.insert((u, v), nt);
            n_sw += 1;
        }
        (n_sw, stats, locked)
    };

    let run_leaf_len_pass = |adj: &BTreeMap<usize, Vec<usize>>,
                             edge_lens: &mut HashMap<(usize, usize), f64>|
     -> HashMap<(usize, usize), (f64, f64)> {
        let (n_slots, undir_lens, _undir_idx, dir_slot, up_leaf, up_int, down_int) =
            nt_compile_tree_ops(adj, edge_lens, n);
        let mut leaf_tasks = Vec::with_capacity(n);
        let mut leaf_edges = Vec::with_capacity(n);
        for leaf in 0..n {
            if let Some(nbs) = adj.get(&leaf) {
                if nbs.len() == 1 {
                    let p = nbs[0];
                    if p >= n && adj.get(&p).map(|x| x.len()).unwrap_or(0) == 3 {
                        let mut oths = adj[&p].iter().copied().filter(|&x| x != leaf);
                        let o0 = oths.next().unwrap();
                        let o1 = oths.next().unwrap();
                        leaf_tasks.push(NtLeafTask {
                            leaf,
                            o0: dir_slot[&(o0, p)],
                            o1: dir_slot[&(o1, p)],
                        });
                        leaf_edges.push((leaf, p));
                    }
                }
            }
        }
        if leaf_tasks.is_empty() {
            return HashMap::new();
        }
        let (p_iupac, p_int) = build_cat_pmats(&undir_lens);
        let n_lf = leaf_tasks.len();

        let eval_chunk = |chunk: &[NtGtrTile]| -> Vec<f64> {
            let mut acc = vec![0.0_f64; n_lf * NT_N_TGRID];
            let mut msg_buf = vec![[[0.0_f32; NT_TILE]; 4]; n_slots];
            let mut lsc_buf = vec![[0.0_f32; NT_TILE]; n_slots];
            let mut vp_n = [[0.0_f32; NT_TILE]; 4];
            let mut lsc_vp = [0.0_f32; NT_TILE];

            for tile in chunk {
                nt_populate_tile_messages(
                    tile,
                    &p_iupac[tile.cat],
                    &p_int[tile.cat],
                    &up_leaf,
                    &up_int,
                    &down_int,
                    &mut msg_buf,
                    &mut lsc_buf,
                );
                let pb_grid = &pb_leaf_cat_grid[tile.cat];
                let wts = &tile.weights;

                for (li, task) in leaf_tasks.iter().enumerate() {
                    nt_mul_norm4_soa(&msg_buf[task.o0], &msg_buf[task.o1], &mut vp_n, &mut lsc_vp);
                    let st = &tile.leaf_masks[task.leaf];
                    let off = li * NT_N_TGRID;
                    for s in 0..NT_TILE {
                        let w = wts[s];
                        let m = (st[s] & 15) as usize;
                        if w > 0.0 && m != 15 && m != 0 {
                            let wd = w as f64;
                            let (v0, v1, v2, v3) =
                                (vp_n[0][s], vp_n[1][s], vp_n[2][s], vp_n[3][s]);
                            for k in 0..NT_N_TGRID {
                                let pb = &pb_grid[k][m];
                                let dot =
                                    pb[0] * v0 + pb[1] * v1 + pb[2] * v2 + pb[3] * v3;
                                acc[off + k] += wd * (ln_f32_noerrno(dot) as f64);
                            }
                        }
                    }
                }
            }
            acc
        };

        let chunk_size = (tiles.len() / 64).clamp(1, 16);
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Vec<Vec<f64>> = tiles.par_chunks(chunk_size).map(eval_chunk).collect();
        #[cfg(target_arch = "wasm32")]
        let parts: Vec<Vec<f64>> = tiles.chunks(chunk_size).map(eval_chunk).collect();

        let mut total_ll = vec![0.0_f64; n_lf * NT_N_TGRID];
        for p in parts {
            for idx in 0..total_ll.len() {
                total_ll[idx] += p[idx];
            }
        }

        let mut leaf_stats = HashMap::with_capacity(n_lf);
        for (li, &(leaf, p)) in leaf_edges.iter().enumerate() {
            let off = li * NT_N_TGRID;
            let (dll, tmle) = refine_grid_peak_ln_t(
                &total_ll[off..off + NT_N_TGRID],
                &NT_T_LEAF_GRID,
                min_bl,
            );
            let key = (leaf.min(p), leaf.max(p));
            edge_lens.insert(key, tmle.max(3e-5));
            leaf_stats.insert(key, (dll, tmle));
        }
        leaf_stats
    };

    let run_spr2_pass = |adj: &mut BTreeMap<usize, Vec<usize>>,
                         edge_lens: &mut HashMap<(usize, usize), f64>,
                         supports: &HashMap<(usize, usize), f64>,
                         max_sup_thresh: f64|
     -> (usize, HashSet<usize>) {
        let mut triples = Vec::new();
        for (&v1, nbs) in adj.iter() {
            if v1 < n || nbs.len() != 3 {
                continue;
            }
            let inbs: Vec<usize> = nbs
                .iter()
                .copied()
                .filter(|&x| x >= n && adj.get(&x).map(|y| y.len()).unwrap_or(0) == 3)
                .collect();
            for i in 0..inbs.len() {
                for j in (i + 1)..inbs.len() {
                    let (v0, v2) = if inbs[i] < inbs[j] {
                        (inbs[i], inbs[j])
                    } else {
                        (inbs[j], inbs[i])
                    };
                    let s1 = supports
                        .get(&(v0.min(v1), v0.max(v1)))
                        .copied()
                        .unwrap_or(0.0);
                    let s2 = supports
                        .get(&(v1.min(v2), v1.max(v2)))
                        .copied()
                        .unwrap_or(0.0);
                    if s1.min(s2) < max_sup_thresh {
                        triples.push((v0, v1, v2));
                    }
                }
            }
        }
        if triples.is_empty() {
            return (0, HashSet::new());
        }

        let (n_slots, undir_lens, undir_idx, dir_slot, up_leaf, up_int, down_int) =
            nt_compile_tree_ops(adj, edge_lens, n);
        let (p_iupac, p_int) = build_cat_pmats(&undir_lens);

        let spr_floor = (min_bl as f32).max(5e-4_f32);
        let mut spr_left_cat: Vec<Vec<[[f32; 4]; 4]>> = Vec::with_capacity(NT_N_CATS);
        let mut spr_right_pi_cat: Vec<Vec<[[f32; 4]; 4]>> = Vec::with_capacity(NT_N_CATS);
        for c in 0..NT_N_CATS {
            let cr = NT_CAT_RATES[c];
            let mut l_vec = Vec::with_capacity(undir_lens.len());
            let mut r_vec = Vec::with_capacity(undir_lens.len());
            for &t in &undir_lens {
                let pm = gtr.trans_mat4(cr * t.max(spr_floor));
                let mut pr_pi = [[0.0_f32; 4]; 4];
                for a in 0..4 {
                    let pia = gtr.pi[a] as f32;
                    for b in 0..4 {
                        pr_pi[a][b] = pia * pm[a][b];
                    }
                }
                l_vec.push(pm);
                r_vec.push(pr_pi);
            }
            spr_left_cat.push(l_vec);
            spr_right_pi_cat.push(r_vec);
        }

        let spr_tasks: Vec<NtSprTask> = triples
            .iter()
            .map(|&(v0, v1, v2)| {
                let mut ab = adj[&v0].iter().copied().filter(|&x| x != v1);
                let a = ab.next().unwrap();
                let b = ab.next().unwrap();
                let m = adj[&v1]
                    .iter()
                    .copied()
                    .find(|&x| x != v0 && x != v2)
                    .unwrap();
                let mut cd = adj[&v2].iter().copied().filter(|&x| x != v1);
                let c = cd.next().unwrap();
                let d = cd.next().unwrap();
                NtSprTask {
                    m_slots: [
                        dir_slot[&(a, v0)],
                        dir_slot[&(b, v0)],
                        dir_slot[&(m, v1)],
                        dir_slot[&(c, v2)],
                        dir_slot[&(d, v2)],
                    ],
                    e_left: undir_idx[&(v0.min(v1), v0.max(v1))],
                    e_right: undir_idx[&(v1.min(v2), v1.max(v2))],
                }
            })
            .collect();

        let n_tr = spr_tasks.len();
        let eval_chunk = |chunk: &[NtGtrTile]| -> Vec<f64> {
            let mut acc = vec![0.0_f64; n_tr * 15];
            let mut msg_buf = vec![[[0.0_f32; NT_TILE]; 4]; n_slots];
            let mut lsc_buf = vec![[0.0_f32; NT_TILE]; n_slots];
            let mut l_ch = [[0.0_f32; NT_TILE]; 4];
            let mut r_ch = [[0.0_f32; NT_TILE]; 4];
            let mut mid_p = [[0.0_f32; NT_TILE]; 4];
            let mut mid_n = [[0.0_f32; NT_TILE]; 4];
            let mut r_pi_m = [[0.0_f32; NT_TILE]; 4];
            let mut lsc_l = [0.0_f32; NT_TILE];
            let mut lsc_r = [0.0_f32; NT_TILE];
            let mut lsc_m = [0.0_f32; NT_TILE];

            for tile in chunk {
                nt_populate_tile_messages(
                    tile,
                    &p_iupac[tile.cat],
                    &p_int[tile.cat],
                    &up_leaf,
                    &up_int,
                    &down_int,
                    &mut msg_buf,
                    &mut lsc_buf,
                );
                let pl_cat = &spr_left_cat[tile.cat];
                let pr_cat = &spr_right_pi_cat[tile.cat];
                let wts = &tile.weights;

                for (ti, task) in spr_tasks.iter().enumerate() {
                    let ms = &task.m_slots;
                    let mut bsc = 0.0_f64;
                    for s in 0..NT_TILE {
                        bsc += (wts[s] as f64)
                            * ((lsc_buf[ms[0]][s]
                                + lsc_buf[ms[1]][s]
                                + lsc_buf[ms[2]][s]
                                + lsc_buf[ms[3]][s]
                                + lsc_buf[ms[4]][s]) as f64);
                    }
                    let pl = &pl_cat[task.e_left];
                    let pr_pi = &pr_cat[task.e_right];
                    let off = ti * 15;
                    for (pi_idx, perm) in NT_SPR_PERMS.iter().enumerate() {
                        nt_mul_norm4_soa(
                            &msg_buf[ms[perm[0]]],
                            &msg_buf[ms[perm[1]]],
                            &mut l_ch,
                            &mut lsc_l,
                        );
                        nt_mul_norm4_soa(
                            &msg_buf[ms[perm[3]]],
                            &msg_buf[ms[perm[4]]],
                            &mut r_ch,
                            &mut lsc_r,
                        );
                        nt_matmul4_soa(pl, &l_ch, &mut mid_p);
                        nt_mul_norm4_soa(&mid_p, &msg_buf[ms[perm[2]]], &mut mid_n, &mut lsc_m);
                        nt_matmul4_soa(pr_pi, &mid_n, &mut r_pi_m);
                        let mut sum_s = 0.0_f64;
                        for s in 0..NT_TILE {
                            let ps = r_pi_m[0][s] * r_ch[0][s]
                                + r_pi_m[1][s] * r_ch[1][s]
                                + r_pi_m[2][s] * r_ch[2][s]
                                + r_pi_m[3][s] * r_ch[3][s];
                            sum_s += (wts[s] as f64)
                                * ((lsc_l[s] + lsc_r[s] + lsc_m[s] + ln_f32_noerrno(ps)) as f64);
                        }
                        acc[off + pi_idx] += bsc + sum_s;
                    }
                }
            }
            acc
        };

        let chunk_size = (tiles.len() / 64).clamp(1, 16);
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Vec<Vec<f64>> = tiles.par_chunks(chunk_size).map(eval_chunk).collect();
        #[cfg(target_arch = "wasm32")]
        let parts: Vec<Vec<f64>> = tiles.chunks(chunk_size).map(eval_chunk).collect();

        let mut total_ll = vec![0.0_f64; n_tr * 15];
        for p in parts {
            for idx in 0..total_ll.len() {
                total_ll[idx] += p[idx];
            }
        }

        let mut moves: Vec<(f64, usize, usize, usize, [usize; 5])> = Vec::new();
        for (ti, &(v0, v1, v2)) in triples.iter().enumerate() {
            let off = ti * 15;
            let cur_ll = total_ll[off];
            let mut bi = 1usize;
            for p_i in 2..15 {
                if total_ll[off + p_i] > total_ll[off + bi] {
                    bi = p_i;
                }
            }
            if total_ll[off + bi] > cur_ll + 5e-2 {
                moves.push((total_ll[off + bi] - cur_ll, v0, v1, v2, NT_SPR_PERMS[bi]));
            }
        }
        if moves.is_empty() {
            return (0, HashSet::new());
        }
        moves.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });

        let mut locked: HashSet<usize> = HashSet::new();
        let mut n_mv = 0usize;
        for (_gain, v0, v1, v2, perm) in moves {
            let mut ab = adj[&v0].iter().copied().filter(|&x| x != v1);
            let a = ab.next().unwrap();
            let b = ab.next().unwrap();
            let m = adj[&v1]
                .iter()
                .copied()
                .find(|&x| x != v0 && x != v2)
                .unwrap();
            let mut cd = adj[&v2].iter().copied().filter(|&x| x != v1);
            let c = cd.next().unwrap();
            let d = cd.next().unwrap();
            let orig = [a, b, m, c, d];
            let all8 = [v0, v1, v2, a, b, m, c, d];
            if all8.iter().any(|x| locked.contains(x)) {
                continue;
            }
            for &x in &all8 {
                locked.insert(x);
            }
            let old_pairs = [(a, v0), (b, v0), (m, v1), (c, v2), (d, v2)];
            let mut old_lens = [0.02_f64; 5];
            for (idx, &(x, vx)) in old_pairs.iter().enumerate() {
                old_lens[idx] = edge_lens
                    .remove(&(x.min(vx), x.max(vx)))
                    .unwrap_or(0.02);
                adj.get_mut(&vx).unwrap().retain(|&y| y != x);
                adj.get_mut(&x).unwrap().retain(|&y| y != vx);
            }
            let new_assign = [
                (orig[perm[0]], old_lens[perm[0]], v0),
                (orig[perm[1]], old_lens[perm[1]], v0),
                (orig[perm[2]], old_lens[perm[2]], v1),
                (orig[perm[3]], old_lens[perm[3]], v2),
                (orig[perm[4]], old_lens[perm[4]], v2),
            ];
            for (nd, el, vx) in new_assign {
                adj.get_mut(&vx).unwrap().push(nd);
                adj.get_mut(&nd).unwrap().push(vx);
                edge_lens.insert((nd.min(vx), nd.max(vx)), el);
            }
            n_mv += 1;
        }
        (n_mv, locked)
    };

    // Multi-Scale Condensed-Subtree Windowed GTR+CAT8 SPR:
    // Uses exact global Felsenstein messages on the M boundary super-leaves of each condensed
    // window, scoring pruning every boundary super-leaf x and regrafting it onto EVERY other
    // edge inside the window via O(M) Chapman-Kolmogorov DFS message propagation.
    let run_window_spr_pass = |adj: &mut BTreeMap<usize, Vec<usize>>,
                               edge_lens: &mut HashMap<(usize, usize), f64>,
                               windows: &[NtCondensedWindow],
                               min_gain_nats: f64|
     -> (usize, HashSet<usize>) {
        if windows.is_empty() {
            return (0, HashSet::new());
        }
        let (n_slots, undir_lens, undir_idx, dir_slot, up_leaf, up_int, down_int) =
            nt_compile_tree_ops(adj, edge_lens, n);
        let (p_iupac, p_int) = build_cat_pmats(&undir_lens);

        // Precompile DFS candidate tables per `(window, pruned_boundary_edge)`
        #[derive(Clone)]
        struct WinDfsStep {
            /// Index in parent stack (-1 / usize::MAX = root side incoming message)
            parent_step: usize,
            sib_slot: usize,
            e_idx: usize,
            tgt_v: usize,
            tgt_c: usize,
            tgt_c_slot: usize,
            need_push: bool,
        }
        struct WinPruneTask {
            x: usize,
            u_x: usize,
            a: usize,
            b: usize,
            x_slot: usize,
            a_slot: usize,
            b_slot: usize,
            e_au: usize,
            e_bu: usize,
            /// Two DFS walks (side `a` starting with P(t_au)*m_{b->u}, side `b` starting with P(t_bu)*m_{a->u})
            side_a: Vec<WinDfsStep>,
            side_b: Vec<WinDfsStep>,
            cand_offset: usize,
        }

        let mut tasks: Vec<WinPruneTask> = Vec::new();
        let mut total_cands = 0usize;

        for win in windows {
            for &(x, u_x) in &win.boundary_edges {
                let nbs = match adj.get(&u_x) {
                    Some(v) if v.len() == 3 => v,
                    _ => continue,
                };
                let mut others = nbs.iter().copied().filter(|&nb| nb != x);
                let Some(a) = others.next() else { continue };
                let Some(b) = others.next() else { continue };
                let Some(&x_slot) = dir_slot.get(&(x, u_x)) else { continue };
                let Some(&a_slot) = dir_slot.get(&(a, u_x)) else { continue };
                let Some(&b_slot) = dir_slot.get(&(b, u_x)) else { continue };
                let Some(&e_au) = undir_idx.get(&(a.min(u_x), a.max(u_x))) else { continue };
                let Some(&e_bu) = undir_idx.get(&(b.min(u_x), b.max(u_x))) else { continue };

                let build_side_dfs = |start_node: usize, blocked: usize| -> Vec<WinDfsStep> {
                    let mut steps: Vec<WinDfsStep> = Vec::new();
                    if !win.internal_set.contains(&start_node) {
                        return steps;
                    }
                    // Stack items: `(node, prev, parent_step_idx)`
                    let mut stk: Vec<(usize, usize, usize)> = vec![(start_node, blocked, usize::MAX)];
                    while let Some((v, prev, p_step)) = stk.pop() {
                        let Some(vnbs) = adj.get(&v) else { continue };
                        if vnbs.len() != 3 {
                            continue;
                        }
                        let mut chs: Vec<usize> = vnbs.iter().copied().filter(|&nb| nb != prev).collect();
                        chs.sort_unstable();
                        if chs.len() != 2 {
                            continue;
                        }
                        for ci in 0..2 {
                            let c = chs[ci];
                            let sib = chs[1 - ci];
                            let (Some(&sib_slot), Some(&c_slot), Some(&e_vc)) = (
                                dir_slot.get(&(sib, v)),
                                dir_slot.get(&(c, v)),
                                undir_idx.get(&(v.min(c), v.max(c))),
                            ) else {
                                continue;
                            };
                            let step_idx = steps.len();
                            let recurse = win.internal_set.contains(&c);
                            steps.push(WinDfsStep {
                                parent_step: p_step,
                                sib_slot,
                                e_idx: e_vc,
                                tgt_v: v,
                                tgt_c: c,
                                tgt_c_slot: c_slot,
                                need_push: recurse,
                            });
                            if recurse {
                                stk.push((c, v, step_idx));
                            }
                        }
                    }
                    steps
                };

                let side_a = build_side_dfs(a, u_x);
                let side_b = build_side_dfs(b, u_x);
                let n_c = side_a.len() + side_b.len();
                if n_c == 0 {
                    continue;
                }
                tasks.push(WinPruneTask {
                    x,
                    u_x,
                    a,
                    b,
                    x_slot,
                    a_slot,
                    b_slot,
                    e_au,
                    e_bu,
                    side_a,
                    side_b,
                    cand_offset: total_cands,
                });
                total_cands += n_c;
            }
        }

        if tasks.is_empty() || total_cands == 0 {
            return (0, HashSet::new());
        }

        let pi_f32: [f32; 4] = std::array::from_fn(|k| gtr.pi[k] as f32);
        let eval_chunk = |chunk: &[NtGtrTile]| -> Vec<f64> {
            // acc stores `delta_ll = ll_regraft - ll_cur` for each candidate edge
            let mut acc = vec![0.0_f64; total_cands];
            let mut msg_buf = vec![[[0.0_f32; NT_TILE]; 4]; n_slots];
            let mut lsc_buf = vec![[0.0_f32; NT_TILE]; n_slots];
            let mut init_m = [[0.0_f32; NT_TILE]; 4];
            let mut v_norm = [[0.0_f32; NT_TILE]; 4];
            let mut v_lsc = [0.0_f32; NT_TILE];
            let mut step_msgs: Vec<[[f32; NT_TILE]; 4]> = Vec::new();
            let mut step_lscs: Vec<[f32; NT_TILE]> = Vec::new();

            for tile in chunk {
                nt_populate_tile_messages(
                    tile,
                    &p_iupac[tile.cat],
                    &p_int[tile.cat],
                    &up_leaf,
                    &up_int,
                    &down_int,
                    &mut msg_buf,
                    &mut lsc_buf,
                );
                let p_cat = &p_int[tile.cat];
                let wts = &tile.weights;

                for task in &tasks {
                    let m_x = &msg_buf[task.x_slot];
                    let l_x = &lsc_buf[task.x_slot];
                    let m_a = &msg_buf[task.a_slot];
                    let l_a = &lsc_buf[task.a_slot];
                    let m_b = &msg_buf[task.b_slot];
                    let l_b = &lsc_buf[task.b_slot];

                    // Baseline log-likelihood at `u_x` for this tile
                    let mut ll_cur = 0.0_f64;
                    for s in 0..NT_TILE {
                        let ps = pi_f32[0] * m_a[0][s] * m_b[0][s] * m_x[0][s]
                            + pi_f32[1] * m_a[1][s] * m_b[1][s] * m_x[1][s]
                            + pi_f32[2] * m_a[2][s] * m_b[2][s] * m_x[2][s]
                            + pi_f32[3] * m_a[3][s] * m_b[3][s] * m_x[3][s];
                        ll_cur += (wts[s] as f64)
                            * ((l_a[s] + l_b[s] + l_x[s] + ln_f32_noerrno(ps)) as f64);
                    }

                    let mut run_side = |steps: &[WinDfsStep],
                                        opp_m: &[[f32; NT_TILE]; 4],
                                        opp_l: &[f32; NT_TILE],
                                        bridge_e: usize,
                                        base_off: usize| {
                        if steps.is_empty() {
                            return;
                        }
                        // Exact Chapman-Kolmogorov bridge message: P(t_au + t_bu) * v_b = P(t_au) * m_{b->u}
                        nt_matmul4_soa(&p_cat[bridge_e], opp_m, &mut init_m);
                        if step_msgs.len() < steps.len() {
                            step_msgs.resize(steps.len(), [[0.0_f32; NT_TILE]; 4]);
                            step_lscs.resize(steps.len(), [0.0_f32; NT_TILE]);
                        }
                        for (si, st) in steps.iter().enumerate() {
                            let (in_m, in_l) = if st.parent_step == usize::MAX {
                                (&init_m, opp_l)
                            } else {
                                (&step_msgs[st.parent_step], &step_lscs[st.parent_step])
                            };
                            let sib_m = &msg_buf[st.sib_slot];
                            let sib_l = &lsc_buf[st.sib_slot];
                            nt_mul_norm4_soa(in_m, sib_m, &mut v_norm, &mut v_lsc);
                            let mut cur_l = [0.0_f32; NT_TILE];
                            for s in 0..NT_TILE {
                                cur_l[s] = in_l[s] + sib_l[s] + v_lsc[s];
                            }

                            // Score regrafting `x` onto `(st.tgt_v, st.tgt_c)` at `st.tgt_v`
                            let tc_m = &msg_buf[st.tgt_c_slot];
                            let tc_l = &lsc_buf[st.tgt_c_slot];
                            let mut ll_new = 0.0_f64;
                            for s in 0..NT_TILE {
                                let ps = pi_f32[0] * v_norm[0][s] * tc_m[0][s] * m_x[0][s]
                                    + pi_f32[1] * v_norm[1][s] * tc_m[1][s] * m_x[1][s]
                                    + pi_f32[2] * v_norm[2][s] * tc_m[2][s] * m_x[2][s]
                                    + pi_f32[3] * v_norm[3][s] * tc_m[3][s] * m_x[3][s];
                                ll_new += (wts[s] as f64)
                                    * ((cur_l[s] + tc_l[s] + l_x[s] + ln_f32_noerrno(ps)) as f64);
                            }
                            acc[base_off + si] += ll_new - ll_cur;

                            if st.need_push {
                                nt_matmul4_soa(&p_cat[st.e_idx], &v_norm, &mut step_msgs[si]);
                                step_lscs[si] = cur_l;
                            }
                        }
                    };

                    run_side(&task.side_a, m_b, l_b, task.e_au, task.cand_offset);
                    run_side(
                        &task.side_b,
                        m_a,
                        l_a,
                        task.e_bu,
                        task.cand_offset + task.side_a.len(),
                    );
                }
            }
            acc
        };

        let chunk_size = (tiles.len() / 16).clamp(1, 8);
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Vec<Vec<f64>> = tiles.par_chunks(chunk_size).map(eval_chunk).collect();
        #[cfg(target_arch = "wasm32")]
        let parts: Vec<Vec<f64>> = tiles.chunks(chunk_size).map(eval_chunk).collect();

        let mut total_delta = vec![0.0_f64; total_cands];
        for p in parts {
            for idx in 0..total_cands {
                total_delta[idx] += p[idx];
            }
        }

        // Collect the best positive-gain regraft per `(x, u_x)`
        let mut moves: Vec<(f64, usize, usize, usize, usize, usize, usize)> = Vec::new();
        for task in &tasks {
            let mut best_gain = min_gain_nats;
            let mut best_tgt: Option<(usize, usize)> = None;
            for (si, st) in task.side_a.iter().enumerate() {
                let g = total_delta[task.cand_offset + si];
                if g > best_gain {
                    best_gain = g;
                    best_tgt = Some((st.tgt_v, st.tgt_c));
                }
            }
            let b_off = task.cand_offset + task.side_a.len();
            for (si, st) in task.side_b.iter().enumerate() {
                let g = total_delta[b_off + si];
                if g > best_gain {
                    best_gain = g;
                    best_tgt = Some((st.tgt_v, st.tgt_c));
                }
            }
            if let Some((tv, tc)) = best_tgt {
                moves.push((best_gain, task.x, task.u_x, task.a, task.b, tv, tc));
            }
        }
        if moves.is_empty() {
            return (0, HashSet::new());
        }
        moves.sort_by(|m1, m2| {
            m2.0.partial_cmp(&m1.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| m1.1.cmp(&m2.1))
                .then_with(|| m1.2.cmp(&m2.2))
                .then_with(|| m1.5.cmp(&m2.5))
                .then_with(|| m1.6.cmp(&m2.6))
        });

        let mut locked: HashSet<usize> = HashSet::new();
        let mut n_mv = 0usize;
        for (_gain, x, u_x, a, b, tv, tc) in moves {
            // Verify current adjacency still matches and lock the full path `u_x -> tv` + endpoints
            let still_valid = adj.get(&u_x).map(|v| v.contains(&x) && v.contains(&a) && v.contains(&b)).unwrap_or(false)
                && adj.get(&tv).map(|v| v.contains(&tc)).unwrap_or(false);
            if !still_valid {
                continue;
            }
            let Some(path) = nt_find_tree_path(adj, u_x, tv) else {
                continue;
            };
            if locked.contains(&x)
                || locked.contains(&a)
                || locked.contains(&b)
                || locked.contains(&tc)
                || path.iter().any(|nd| locked.contains(nd))
            {
                continue;
            }
            // Safety: `tv` must not be reached through `x`
            if path.len() >= 2 && path[path.len() - 2] == x {
                continue;
            }
            locked.insert(x);
            locked.insert(a);
            locked.insert(b);
            locked.insert(tc);
            for &nd in &path {
                locked.insert(nd);
            }

            // Apply exact SPR regraft: detach `u_x` from `(a, b)`, bridge `(a, b)`, insert `u_x` into `(tv, tc)`
            let t_au = edge_lens.remove(&(a.min(u_x), a.max(u_x))).unwrap_or(0.02);
            let t_bu = edge_lens.remove(&(b.min(u_x), b.max(u_x))).unwrap_or(0.02);
            let t_tc = edge_lens.remove(&(tv.min(tc), tv.max(tc))).unwrap_or(0.02);

            adj.get_mut(&u_x).unwrap().retain(|&y| y == x);
            adj.get_mut(&a).unwrap().retain(|&y| y != u_x);
            adj.get_mut(&b).unwrap().retain(|&y| y != u_x);
            adj.get_mut(&a).unwrap().push(b);
            adj.get_mut(&b).unwrap().push(a);
            edge_lens.insert((a.min(b), a.max(b)), (t_au + t_bu).clamp(min_bl, 2.5));

            adj.get_mut(&tv).unwrap().retain(|&y| y != tc);
            adj.get_mut(&tc).unwrap().retain(|&y| y != tv);
            adj.get_mut(&tv).unwrap().push(u_x);
            adj.get_mut(&tc).unwrap().push(u_x);
            adj.get_mut(&u_x).unwrap().push(tv);
            adj.get_mut(&u_x).unwrap().push(tc);
            let half_t = (0.5 * t_tc).clamp(min_bl, 2.5);
            edge_lens.insert((tv.min(u_x), tv.max(u_x)), half_t);
            edge_lens.insert((tc.min(u_x), tc.max(u_x)), half_t);
            n_mv += 1;
        }
        (n_mv, locked)
    };

    // Execute NNI(3) -> LeafMLE -> [Multi-Scale Condensed-Subtree Window SPR for N > 4096]
    // -> SPR2-1 -> NNI(3) -> [SPR2-2 -> NNI(2)] -> Final Score
    let mut prev_sup: HashMap<(usize, usize), f64> = HashMap::new();
    let mut touched: HashSet<usize> = HashSet::new();
    let mut last_int_stats: HashMap<(usize, usize), (f64, f64)> = HashMap::new();
    let mut kh_stops = 0usize;
    let pat_wts: Vec<f64> = if use_kh {
        nt_tiles_pattern_weights(&tiles)
    } else {
        Vec::new()
    };
    let mut prev_pat_ll: Vec<f64> = Vec::new();
    let max_init_nni = if fast_mode { 2 } else { 3 };

    for r in 0..max_init_nni {
        let (nsw, st, lk) = run_nni_pass(adj, edge_lens, &prev_sup, &touched, true);
        prev_sup = st.iter().map(|(&k, &(dll, _))| (k, dll)).collect();
        last_int_stats = st;
        touched = lk;
        if nsw == 0 && r >= 1 {
            break;
        }
        if use_kh && r >= 1 {
            let cur_pat_ll = nt_eval_tiles_pattern_lls(&tiles, &gtr, &cat_rates, adj, edge_lens, n);
            if !prev_pat_ll.is_empty()
                && crate::multistart::should_kh_early_stop(
                    &prev_pat_ll,
                    &cur_pat_ll,
                    &pat_wts,
                    l_eff,
                    fast_mode,
                )
            {
                kh_stops += 1;
                prev_pat_ll = cur_pat_ll;
                break;
            }
            prev_pat_ll = cur_pat_ll;
        }
    }

    let _ = run_leaf_len_pass(adj, edge_lens);
    if use_kh {
        prev_pat_ll = nt_eval_tiles_pattern_lls(&tiles, &gtr, &cat_rates, adj, edge_lens, n);
    }

    if window_spr && n >= 64 {
        // Opt-in (--window-spr) coarse-to-fine overlapping condensed-subtree windowed GTR+CAT8 SPR:
        // Level 0: Global coarse centroid window (M=160) fixes macro-clade misplacements;
        // Level 1: Intermediate (M=80) & local (M=48) alternating primary/shifted overlapping
        // covers migrate misplaced clades and individual taxa across bucket boundaries.
        let scale_schedule: [(usize, bool, f64); 6] = [
            (80, false, 1.5),
            (80, true, 1.5),
            (48, false, 1.0),
            (48, true, 1.0),
            (48, false, 0.75),
            (48, true, 0.75),
        ];
        let max_macro = if fast_mode { 3 } else { scale_schedule.len() };
        for (macro_round, &(win_m, shifted, min_g)) in
            scale_schedule.iter().take(max_macro).enumerate()
        {
            let (centroid, p_ref, sz_ref) = nt_find_centroid_and_sizes(adj, n);
            let mut round_moves = 0usize;

            if macro_round < 4 {
                if let Some(coarse_w) =
                    nt_extract_condensed_window(adj, n, centroid, 160, true, &p_ref, &sz_ref)
                {
                    let (nm, lk) = run_window_spr_pass(adj, edge_lens, &[coarse_w], 1.5);
                    round_moves += nm;
                    if nm > 0 {
                        prev_sup.clear();
                        touched = lk;
                        let (_, st, _) = run_nni_pass(adj, edge_lens, &prev_sup, &touched, true);
                        prev_sup = st.iter().map(|(&k, &(dll, _))| (k, dll)).collect();
                    }
                }
            }

            let (c2, p2, sz2) = nt_find_centroid_and_sizes(adj, n);
            let med_windows = nt_build_window_cover(adj, n, win_m, shifted, c2, &p2, &sz2);
            let (nm_med, lk_med) = run_window_spr_pass(adj, edge_lens, &med_windows, min_g);
            round_moves += nm_med;
            if nm_med > 0 {
                prev_sup.clear();
                touched = lk_med;
                for _ in 0..2 {
                    let (nsw, st, lk) = run_nni_pass(adj, edge_lens, &prev_sup, &touched, true);
                    prev_sup = st.iter().map(|(&k, &(dll, _))| (k, dll)).collect();
                    last_int_stats = st;
                    touched = lk;
                    if nsw == 0 {
                        break;
                    }
                }
            }
            if use_kh && macro_round >= 1 {
                let cur_pat_ll =
                    nt_eval_tiles_pattern_lls(&tiles, &gtr, &cat_rates, adj, edge_lens, n);
                if crate::multistart::should_kh_early_stop(
                    &prev_pat_ll,
                    &cur_pat_ll,
                    &pat_wts,
                    l_eff,
                    fast_mode,
                ) {
                    kh_stops += 1;
                    prev_pat_ll = cur_pat_ll;
                    break;
                }
                prev_pat_ll = cur_pat_ll;
            }
            if round_moves < (n / 500).max(5) && macro_round >= 2 {
                break;
            }
        }
        let _ = run_leaf_len_pass(adj, edge_lens);
        if use_kh {
            prev_pat_ll = nt_eval_tiles_pattern_lls(&tiles, &gtr, &cat_rates, adj, edge_lens, n);
        }
    }
    let mut last_clean = false;
    let spr1_sup = if fast_mode { 28.0 } else { 35.0 };
    let (n_spr1, lk_spr1) = run_spr2_pass(adj, edge_lens, &prev_sup, spr1_sup);
    if n_spr1 > 0 {
        last_clean = false;
        prev_sup.clear();
        touched = lk_spr1;
        let max_nni_spr1 = if fast_mode { 2 } else { 3 };
        for _ in 0..max_nni_spr1 {
            let (nsw, st, lk) = run_nni_pass(adj, edge_lens, &prev_sup, &touched, true);
            prev_sup = st.iter().map(|(&k, &(dll, _))| (k, dll)).collect();
            last_int_stats = st;
            touched = lk;
            if nsw == 0 {
                last_clean = true;
                break;
            }
        }
        let mut run_spr2 = true;
        if use_kh {
            let cur_pat_ll = nt_eval_tiles_pattern_lls(&tiles, &gtr, &cat_rates, adj, edge_lens, n);
            if crate::multistart::should_kh_early_stop(
                &prev_pat_ll,
                &cur_pat_ll,
                &pat_wts,
                l_eff,
                fast_mode,
            ) {
                kh_stops += 1;
                run_spr2 = false;
            }
        }
        if run_spr2 {
            let spr2_sup = if fast_mode { 18.0 } else { 25.0 };
            let (n_spr2, lk_spr2) = run_spr2_pass(adj, edge_lens, &prev_sup, spr2_sup);
            if n_spr2 > 0 {
                last_clean = false;
                prev_sup.clear();
                touched = lk_spr2;
                let max_nni_spr2 = if fast_mode { 1 } else { 2 };
                for _ in 0..max_nni_spr2 {
                    let (nsw, st, lk) = run_nni_pass(adj, edge_lens, &prev_sup, &touched, true);
                    prev_sup = st.iter().map(|(&k, &(dll, _))| (k, dll)).collect();
                    last_int_stats = st;
                    touched = lk;
                    if nsw == 0 {
                        last_clean = true;
                        break;
                    }
                }
            }
        }
    }

    if !last_clean {
        let (_, st, _) = run_nni_pass(adj, edge_lens, &HashMap::new(), &HashSet::new(), false);
        last_int_stats = st;
    }
    let leaf_stats = run_leaf_len_pass(adj, edge_lens);
    for (k, v) in leaf_stats {
        last_int_stats.insert(k, v);
    }
    ((last_int_stats, gtr.emp_rate_scale), kh_stops)
}

/// Reusable GTR+CAT8 likelihood evaluation context built once from a reference tree
/// so multiple starting trees and clade-fusing candidates are scored on the exact same
/// `GTR` eigensystem and `CAT8` site-rate assignment.
pub struct NtGtrEvalContext {
    gtr: GtrEigen4,
    cat_rates: [f32; NT_N_CATS],
    tiles: Vec<NtGtrTile>,
    n: usize,
}

pub fn build_nt_gtr_eval_context(
    adj: &BTreeMap<usize, Vec<usize>>,
    mat: &[i8],
    bitmasks: &[u8],
    n: usize,
    l: usize,
    empirical_alpha: bool,
) -> NtGtrEvalContext {
    let gtr = estimate_empirical_gtr_eigensystem(mat, n, l);
    if n < 4 || l == 0 {
        return NtGtrEvalContext {
            gtr,
            cat_rates: NT_CAT_RATES,
            tiles: Vec::new(),
            n,
        };
    }

    let root0 = adj
        .iter()
        .find(|(&u, nbs)| u >= n && nbs.len() == 3)
        .map(|(&u, _)| u)
        .unwrap_or(n);
    let mut order0 = vec![root0];
    let mut parent0: HashMap<usize, usize> = HashMap::with_capacity(2 * n);
    let mut h0 = 0usize;
    while h0 < order0.len() {
        let u = order0[h0];
        h0 += 1;
        if let Some(nbs) = adj.get(&u) {
            for &nb in nbs {
                if nb != root0 && !parent0.contains_key(&nb) {
                    parent0.insert(nb, u);
                    order0.push(nb);
                }
            }
        }
    }
    let post_int: Vec<(usize, Vec<usize>)> = order0
        .iter()
        .rev()
        .copied()
        .filter(|&u| u >= n)
        .map(|u| {
            let p_opt = parent0.get(&u).copied();
            let chs: Vec<usize> = adj[&u]
                .iter()
                .copied()
                .filter(|&nb| Some(nb) != p_opt)
                .collect();
            (u, chs)
        })
        .collect();

    let block_w = 512usize;
    let n_blocks = (l + block_w - 1) / block_w;
    let eval_fitch_block = |b_idx: usize| -> Vec<(usize, u32, u32)> {
        let col_s = b_idx * block_w;
        let col_e = (col_s + block_w).min(l);
        let cw = col_e - col_s;
        let mut nv = vec![0_u32; cw];
        for i in 0..n {
            let row = &bitmasks[i * l + col_s..i * l + col_e];
            for k in 0..cw {
                if row[k] != 15 && row[k] != 0 {
                    nv[k] += 1;
                }
            }
        }
        let active_local: Vec<usize> = (0..cw).filter(|&k| nv[k] >= 2).collect();
        if active_local.is_empty() {
            return Vec::new();
        }
        let aw = active_local.len();
        let mut st_cnt = vec![0_u32; aw];
        let mut fmask: Vec<Vec<u8>> = vec![Vec::new(); 2 * n + 4];
        for i in 0..n {
            let row = &bitmasks[i * l + col_s..i * l + col_e];
            let mut v = Vec::with_capacity(aw);
            for &k in &active_local {
                let m = row[k] & 15;
                v.push(if m == 0 { 15 } else { m });
            }
            fmask[i] = v;
        }
        for (u, chs) in &post_int {
            if chs.is_empty() {
                continue;
            }
            let mut cur = std::mem::take(&mut fmask[chs[0]]);
            for &cn in &chs[1..] {
                let mc = std::mem::take(&mut fmask[cn]);
                for idx in 0..aw {
                    let inter = cur[idx] & mc[idx];
                    if inter != 0 {
                        cur[idx] = inter;
                    } else {
                        if cur[idx] != 15 && mc[idx] != 15 {
                            st_cnt[idx] += 1;
                        }
                        cur[idx] |= mc[idx];
                    }
                }
            }
            if *u >= fmask.len() {
                fmask.resize(*u + 1, Vec::new());
            }
            fmask[*u] = cur;
        }
        active_local
            .into_iter()
            .enumerate()
            .map(|(idx, k)| (col_s + k, nv[k], st_cnt[idx]))
            .collect()
    };

    #[cfg(not(target_arch = "wasm32"))]
    let block_res: Vec<Vec<(usize, u32, u32)>> =
        (0..n_blocks).into_par_iter().map(eval_fitch_block).collect();
    #[cfg(target_arch = "wasm32")]
    let block_res: Vec<Vec<(usize, u32, u32)>> =
        (0..n_blocks).map(eval_fitch_block).collect();

    let mut active_meta: Vec<(usize, u32, u32)> = Vec::with_capacity(l);
    for br in block_res {
        active_meta.extend(br);
    }
    if active_meta.is_empty() {
        return NtGtrEvalContext {
            gtr,
            cat_rates: NT_CAT_RATES,
            tiles: Vec::new(),
            n,
        };
    }

    let mut sum_steps = 0.0_f64;
    let mut sum_nv = 0.0_f64;
    for &(_, nv, st) in &active_meta {
        sum_steps += st as f64;
        sum_nv += nv as f64;
    }
    let steps_per_nv = (sum_steps / sum_nv.max(1.0)).max(1e-6);
    let (cat_rates, eb_prior, clamp_lo, clamp_hi) = if empirical_alpha {
        let pairs: Vec<(u32, u32)> = active_meta.iter().map(|&(_, nv, st)| (st, nv)).collect();
        let alpha_hat = crate::estimate_gamma_alpha_from_fitch(&pairs);
        let r = crate::gamma_octile_rates(alpha_hat);
        (
            r,
            alpha_hat,
            (r[0] as f64) * 0.5,
            (r[NT_N_CATS - 1] as f64) * 1.5,
        )
    } else {
        (NT_CAT_RATES, 1.5, 0.065, 3.10)
    };
    let ln_cats: [f64; NT_N_CATS] = std::array::from_fn(|c| (cat_rates[c] as f64).ln());

    let extract_pat_chunk = |meta_chunk: &[(usize, u32, u32)]| -> Vec<(u8, Vec<u8>)> {
        let cw = meta_chunk.len();
        let mut pats: Vec<Vec<u8>> = (0..cw).map(|_| vec![15_u8; n]).collect();
        for i in 0..n {
            let row = &bitmasks[i * l..(i + 1) * l];
            for (k, &(col, _, _)) in meta_chunk.iter().enumerate() {
                let m = row[col] & 15;
                pats[k][i] = if m == 0 { 15 } else { m };
            }
        }
        meta_chunk
            .iter()
            .zip(pats)
            .map(|(&(_, nv, st), pat)| {
                let exp_steps = steps_per_nv * (nv as f64);
                let rel = ((eb_prior + st as f64) / (eb_prior + exp_steps))
                    .clamp(clamp_lo, clamp_hi);
                let ln_rel = rel.ln();
                let mut best_c = 0usize;
                let mut best_d = (ln_rel - ln_cats[0]).abs();
                for c in 1..NT_N_CATS {
                    let d = (ln_rel - ln_cats[c]).abs();
                    if d < best_d {
                        best_d = d;
                        best_c = c;
                    }
                }
                (best_c as u8, pat)
            })
            .collect()
    };

    #[cfg(not(target_arch = "wasm32"))]
    let pat_batches: Vec<Vec<(u8, Vec<u8>)>> = active_meta
        .par_chunks(256)
        .map(extract_pat_chunk)
        .collect();
    #[cfg(target_arch = "wasm32")]
    let pat_batches: Vec<Vec<(u8, Vec<u8>)>> =
        active_meta.chunks(256).map(extract_pat_chunk).collect();

    let mut cat_vecs: Vec<Vec<Vec<u8>>> = (0..NT_N_CATS).map(|_| Vec::new()).collect();
    for batch in pat_batches {
        for (c, pat) in batch {
            cat_vecs[c as usize].push(pat);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let dedup_cats: Vec<(usize, Vec<(Vec<u8>, u32)>)> = cat_vecs
        .into_par_iter()
        .enumerate()
        .map(|(c, mut v)| {
            if v.is_empty() {
                return (c, Vec::new());
            }
            v.par_sort_unstable();
            let mut entries: Vec<(Vec<u8>, u32)> = Vec::with_capacity(v.len());
            for pat in v {
                if let Some(last) = entries.last_mut() {
                    if last.0 == pat {
                        last.1 += 1;
                        continue;
                    }
                }
                entries.push((pat, 1));
            }
            (c, entries)
        })
        .collect();
    #[cfg(target_arch = "wasm32")]
    let dedup_cats: Vec<(usize, Vec<(Vec<u8>, u32)>)> = cat_vecs
        .into_iter()
        .enumerate()
        .map(|(c, mut v)| {
            if v.is_empty() {
                return (c, Vec::new());
            }
            v.sort_unstable();
            let mut entries: Vec<(Vec<u8>, u32)> = Vec::with_capacity(v.len());
            for pat in v {
                if let Some(last) = entries.last_mut() {
                    if last.0 == pat {
                        last.1 += 1;
                        continue;
                    }
                }
                entries.push((pat, 1));
            }
            (c, entries)
        })
        .collect();

    let mut tiles: Vec<NtGtrTile> = Vec::new();
    for (c, entries) in dedup_cats {
        if entries.is_empty() {
            continue;
        }
        for chunk in entries.chunks(NT_TILE) {
            let mut weights = [0.0_f32; NT_TILE];
            let mut leaf_masks = vec![[15_u8; NT_TILE]; n];
            for (s, (pat, mult)) in chunk.iter().enumerate() {
                weights[s] = *mult as f32;
                for i in 0..n {
                    leaf_masks[i][s] = pat[i];
                }
            }
            tiles.push(NtGtrTile {
                cat: c,
                weights,
                leaf_masks,
            });
        }
    }

    NtGtrEvalContext {
        gtr,
        cat_rates,
        tiles,
        n,
    }
}

fn nt_tiles_pattern_weights(tiles: &[NtGtrTile]) -> Vec<f64> {
    let mut out = Vec::with_capacity(tiles.len() * NT_TILE);
    for tile in tiles {
        for s in 0..NT_TILE {
            out.push(tile.weights[s] as f64);
        }
    }
    out
}

fn nt_eval_tiles_pattern_lls(
    tiles: &[NtGtrTile],
    gtr: &GtrEigen4,
    cat_rates: &[f32; NT_N_CATS],
    adj: &BTreeMap<usize, Vec<usize>>,
    edge_lens: &HashMap<(usize, usize), f64>,
    n: usize,
) -> Vec<f64> {
    if tiles.is_empty() || n < 4 {
        return Vec::new();
    }
    let root = match adj
        .iter()
        .find(|(&u, nbs)| u >= n && nbs.len() == 3)
        .map(|(&u, _)| u)
    {
        Some(r) => r,
        None => return vec![f64::NEG_INFINITY; tiles.len() * NT_TILE],
    };
    let nbs_r = &adj[&root];
    let (c0, c1, c2) = (nbs_r[0], nbs_r[1], nbs_r[2]);
    let (n_slots, undir_lens, _, dir_slot, up_leaf, up_int, _down_int) =
        nt_compile_tree_ops(adj, edge_lens, n);
    let (Some(&s0), Some(&s1), Some(&s2)) = (
        dir_slot.get(&(c0, root)),
        dir_slot.get(&(c1, root)),
        dir_slot.get(&(c2, root)),
    ) else {
        return vec![f64::NEG_INFINITY; tiles.len() * NT_TILE];
    };

    let mut p_iupac: Vec<Vec<[[f32; 16]; 4]>> = Vec::with_capacity(NT_N_CATS);
    let mut p_int: Vec<Vec<[[f32; 4]; 4]>> = Vec::with_capacity(NT_N_CATS);
    for &rc in cat_rates {
        let mut pi_c = Vec::with_capacity(undir_lens.len());
        let mut pn_c = Vec::with_capacity(undir_lens.len());
        for &t in &undir_lens {
            let tau = rc * t;
            pi_c.push(gtr.trans_mat_iupac16(tau));
            pn_c.push(gtr.trans_mat4(tau));
        }
        p_iupac.push(pi_c);
        p_int.push(pn_c);
    }

    let pi = [gtr.pi[0], gtr.pi[1], gtr.pi[2], gtr.pi[3]];
    let empty_down: [NtMsgIntOp; 0] = [];
    let eval_tile = |tile: &NtGtrTile| -> [f64; NT_TILE] {
        let mut out = [0.0_f64; NT_TILE];
        let mut msg_buf = vec![[[0.0_f32; NT_TILE]; 4]; n_slots];
        let mut lsc_buf = vec![[0.0_f32; NT_TILE]; n_slots];
        nt_populate_tile_messages(
            tile,
            &p_iupac[tile.cat],
            &p_int[tile.cat],
            &up_leaf,
            &up_int,
            &empty_down,
            &mut msg_buf,
            &mut lsc_buf,
        );
        let m0 = &msg_buf[s0];
        let m1 = &msg_buf[s1];
        let m2 = &msg_buf[s2];
        let l0 = &lsc_buf[s0];
        let l1 = &lsc_buf[s1];
        let l2 = &lsc_buf[s2];
        let wts = &tile.weights;
        for s in 0..NT_TILE {
            if wts[s] == 0.0 {
                continue;
            }
            let ps = pi[0] * (m0[0][s] as f64) * (m1[0][s] as f64) * (m2[0][s] as f64)
                + pi[1] * (m0[1][s] as f64) * (m1[1][s] as f64) * (m2[1][s] as f64)
                + pi[2] * (m0[2][s] as f64) * (m1[2][s] as f64) * (m2[2][s] as f64)
                + pi[3] * (m0[3][s] as f64) * (m1[3][s] as f64) * (m2[3][s] as f64);
            out[s] = (l0[s] + l1[s] + l2[s]) as f64 + ps.max(1e-300).ln();
        }
        out
    };

    #[cfg(not(target_arch = "wasm32"))]
    let blocks: Vec<[f64; NT_TILE]> = tiles.par_iter().map(eval_tile).collect();
    #[cfg(target_arch = "wasm32")]
    let blocks: Vec<[f64; NT_TILE]> = tiles.iter().map(eval_tile).collect();

    let mut flat = Vec::with_capacity(blocks.len() * NT_TILE);
    for b in blocks {
        flat.extend_from_slice(&b);
    }
    flat
}

pub fn nt_gtr_context_weights(ctx: &NtGtrEvalContext) -> Vec<f64> {
    nt_tiles_pattern_weights(&ctx.tiles)
}

pub fn eval_nt_gtr_pattern_lls(
    ctx: &NtGtrEvalContext,
    adj: &BTreeMap<usize, Vec<usize>>,
    edge_lens: &HashMap<(usize, usize), f64>,
) -> Vec<f64> {
    nt_eval_tiles_pattern_lls(&ctx.tiles, &ctx.gtr, &ctx.cat_rates, adj, edge_lens, ctx.n)
}

/// Evaluate exact full-tree GTR+CAT8 log-likelihood in a single bottom-up pass.
pub fn eval_nt_gtr_tree_ll(
    ctx: &NtGtrEvalContext,
    adj: &BTreeMap<usize, Vec<usize>>,
    edge_lens: &HashMap<(usize, usize), f64>,
) -> f64 {
    if ctx.tiles.is_empty() || ctx.n < 4 {
        return 0.0;
    }
    let root = match adj
        .iter()
        .find(|(&u, nbs)| u >= ctx.n && nbs.len() == 3)
        .map(|(&u, _)| u)
    {
        Some(r) => r,
        None => return f64::NEG_INFINITY,
    };
    let nbs_r = &adj[&root];
    let (c0, c1, c2) = (nbs_r[0], nbs_r[1], nbs_r[2]);
    let (n_slots, undir_lens, _, dir_slot, up_leaf, up_int, _down_int) =
        nt_compile_tree_ops(adj, edge_lens, ctx.n);
    let s0 = match dir_slot.get(&(c0, root)) {
        Some(&s) => s,
        None => return f64::NEG_INFINITY,
    };
    let s1 = match dir_slot.get(&(c1, root)) {
        Some(&s) => s,
        None => return f64::NEG_INFINITY,
    };
    let s2 = match dir_slot.get(&(c2, root)) {
        Some(&s) => s,
        None => return f64::NEG_INFINITY,
    };

    let mut p_iupac: Vec<Vec<[[f32; 16]; 4]>> = Vec::with_capacity(NT_N_CATS);
    let mut p_int: Vec<Vec<[[f32; 4]; 4]>> = Vec::with_capacity(NT_N_CATS);
    for &rc in &ctx.cat_rates {
        let mut pi_c = Vec::with_capacity(undir_lens.len());
        let mut pn_c = Vec::with_capacity(undir_lens.len());
        for &t in &undir_lens {
            let tau = rc * t;
            pi_c.push(ctx.gtr.trans_mat_iupac16(tau));
            pn_c.push(ctx.gtr.trans_mat4(tau));
        }
        p_iupac.push(pi_c);
        p_int.push(pn_c);
    }

    let pi = [
        ctx.gtr.pi[0] as f32,
        ctx.gtr.pi[1] as f32,
        ctx.gtr.pi[2] as f32,
        ctx.gtr.pi[3] as f32,
    ];
    let empty_down: [NtMsgIntOp; 0] = [];
    let eval_chunk = |chunk: &[NtGtrTile]| -> f64 {
        let mut ll = 0.0_f64;
        let mut msg_buf = vec![[[0.0_f32; NT_TILE]; 4]; n_slots];
        let mut lsc_buf = vec![[0.0_f32; NT_TILE]; n_slots];
        for tile in chunk {
            nt_populate_tile_messages(
                tile,
                &p_iupac[tile.cat],
                &p_int[tile.cat],
                &up_leaf,
                &up_int,
                &empty_down,
                &mut msg_buf,
                &mut lsc_buf,
            );
            let m0 = &msg_buf[s0];
            let m1 = &msg_buf[s1];
            let m2 = &msg_buf[s2];
            let l0 = &lsc_buf[s0];
            let l1 = &lsc_buf[s1];
            let l2 = &lsc_buf[s2];
            let wts = &tile.weights;
            for s in 0..NT_TILE {
                let w = wts[s] as f64;
                if w == 0.0 {
                    continue;
                }
                let ps = (pi[0] as f64) * (m0[0][s] as f64) * (m1[0][s] as f64) * (m2[0][s] as f64)
                    + (pi[1] as f64) * (m0[1][s] as f64) * (m1[1][s] as f64) * (m2[1][s] as f64)
                    + (pi[2] as f64) * (m0[2][s] as f64) * (m1[2][s] as f64) * (m2[2][s] as f64)
                    + (pi[3] as f64) * (m0[3][s] as f64) * (m1[3][s] as f64) * (m2[3][s] as f64);
                ll += w * ((l0[s] + l1[s] + l2[s]) as f64 + ps.max(1e-300).ln());
            }
        }
        ll
    };

    let chunk_size = (ctx.tiles.len() / 64).clamp(1, 16);
    #[cfg(not(target_arch = "wasm32"))]
    let total: f64 = ctx.tiles.par_chunks(chunk_size).map(eval_chunk).sum();
    #[cfg(target_arch = "wasm32")]
    let total: f64 = ctx.tiles.chunks(chunk_size).map(eval_chunk).sum();
    total
}

//! Native SQUINT Hierarchical Alignment (`.hnex` / `.hdb`) Parser and Non-Circular
//! Multi-Scale Minimum Description Length (MDL) Graph Induction Module.
//!
//! Consumes SQUINT v1 archives (`#NEXUS` + `BEGIN HOMOLOGY;` `.hnex` everywhere including WASM,
//! plus binary SQLite3 `.hdb` archives on native builds with `--features sqlite`) without
//! flattening away homology scales or inheriting guide-tree circularity:
//! - **Stage A (`GlobalFine` Backbone):** Induces the cohort tree, polytomy contractions, and
//!   global shunts strictly on `GlobalFine` columns (`p_fine`-gated, `p_bub`-shielded at bubble
//!   boundaries), ignoring SQUINT's approximate `COMP.newick` unless `-t` is explicitly supplied.
//! - **Stage B (`CladeLocalFine` Refinement):** Checks each `CladeLocalFine` block's active taxon
//!   set for topological compatibility with the `GlobalFine` tree. Compatible blocks inside
//!   certified clades refine unresolved crown polytomy hubs (paying exact `split_topology_cost_nats`)
//!   and uncover within-clade shunts (paying global `2 ln |V|` endpoint headers); incompatible
//!   blocks are rejected and logged.
//! - **Stage C (`HorizonBubble` Polytomy Diagnostics):** Annotates every remaining polytomy hub
//!   (`deg >= 4`) as `"data_starved"` vs. `"horizon_saturated"` without forcing splits from
//!   non-homologous bubble lengths or biophysics.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::path::Path;

use crate::{
    protein, split_topology_cost_nats, translate_bases_code, BranchRecord, BushwhackerEngine,
    BushwhackerResult, ShuntEdge,
};

// ---------------------------------------------------------------------------
// Wire & Domain Data Structures
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SquintMode {
    Codon,
    Protein,
    Dna,
    Hybrid,
}

impl SquintMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Codon => "codon",
            Self::Protein => "protein",
            Self::Dna => "dna",
            Self::Hybrid => "hybrid",
        }
    }

    pub fn token_step(self) -> usize {
        match self {
            Self::Codon => 3,
            Self::Protein | Self::Dna | Self::Hybrid => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HomologyScale {
    GlobalFine,
    CladeLocalFine,
    LineagePrivate,
}

impl HomologyScale {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GlobalFine => "GlobalFine",
            Self::CladeLocalFine => "CladeLocalFine",
            Self::LineagePrivate => "LineagePrivate",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SquintScaleMode {
    All,
    GlobalCore,
}

impl SquintScaleMode {
    pub fn from_cli(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" | "multiscale" | "hierarchical" => Ok(Self::All),
            "global-core" | "global_core" | "global" | "core" => Ok(Self::GlobalCore),
            other => Err(format!(
                "Invalid --squint-scale '{other}' (expected 'all' or 'global-core')"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::GlobalCore => "global-core",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SquintFilterOptions {
    pub component: Option<usize>,
    pub scale: Option<SquintScaleMode>,
    pub region: Option<String>,
    pub taxa: Option<Vec<String>>,
}

#[derive(Clone, Debug)]
pub struct SquintSeq {
    pub seq_id: usize,
    pub name: String,
    pub comp_id: usize,
    pub local_seq_idx: usize,
    pub orig_offset: usize,
    pub seq_len: usize,
    pub raw_seq: String,
}

#[derive(Clone, Debug)]
pub struct SquintTreeNode {
    pub node_id: usize,
    pub is_leaf: bool,
    pub label: String,
    pub left_node_id: Option<usize>,
    pub right_node_id: Option<usize>,
    pub len_left: f64,
    pub len_right: f64,
    pub local_seq_idx: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct SquintSegment {
    pub local_seq_idx: usize,
    pub seq_id: usize,
    pub start_pos: usize,
    pub end_pos: usize,
}

#[derive(Clone, Debug)]
pub struct SquintBlock {
    pub block_id: usize,
    pub col_start: usize,
    pub col_len: usize,
    pub scale: HomologyScale,
    pub owner_node_id: usize,
    pub segments: Vec<SquintSegment>,
    pub fine_posteriors: Vec<f64>,
    pub bubble_posteriors: Vec<f64>,
    pub coding_posteriors: Option<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct SquintHorizonBubble {
    pub tree_merge_step: usize,
    pub split_node_id: usize,
    pub left_node_id: usize,
    pub right_node_id: usize,
    pub left_clade_size: usize,
    pub right_clade_size: usize,
    pub left_col_span: usize,
    pub right_col_span: usize,
    pub left_intervals: Vec<(usize, usize, usize)>,
    pub right_intervals: Vec<(usize, usize, usize)>,
    pub dominant_biophys_class: Option<String>,
    pub macro_biophys_gain_nats: f64,
    pub delta_hydropathy: f64,
    pub delta_charge: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SquintFrameshift {
    pub seq_id: String,
    pub approx_codon_pos: usize,
    pub nt_pos: usize,
    pub phase_shift: u8,
    pub mdl_gain_nats: f64,
}

#[derive(Clone, Debug)]
pub struct SquintComponent {
    pub comp_id: usize,
    pub root_node_id: usize,
    pub num_columns: usize,
    pub num_global_fine_cols: usize,
    pub num_clade_local_cols: usize,
    pub num_lineage_private_cols: usize,
    pub mean_core_posterior: f64,
    pub seq_ids: Vec<usize>,
    pub newick_tree: String,
    pub tree_nodes: Vec<SquintTreeNode>,
    pub blocks: Vec<SquintBlock>,
    pub horizon_bubbles: Vec<SquintHorizonBubble>,
    pub frameshifts_repaired: Vec<SquintFrameshift>,
}

#[derive(Clone, Debug)]
pub struct SquintArchive {
    pub format_version: u32,
    pub mode: SquintMode,
    pub mito_tga_trp: bool,
    pub raw_null_cohort_nats: f64,
    pub provenance_cohort_nats: f64,
    pub net_cohort_gain_nats: f64,
    pub seqs: Vec<SquintSeq>,
    pub components: Vec<SquintComponent>,
}

// ---------------------------------------------------------------------------
// Result Metadata Attached to BushwhackerResult
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CladeRefinementRecord {
    pub block_ids: Vec<usize>,
    pub n_clade_taxa: usize,
    pub clade_columns: usize,
    pub status: String,
    pub resolved_splits_added: usize,
    pub shunts_added: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolytomyHubDiagnostic {
    pub hub_node: usize,
    pub hub_label: String,
    pub degree: usize,
    pub classification: String, // "data_starved" | "horizon_saturated"
    pub spanning_bubbles: usize,
    pub bubble_token_span: usize,
    pub dominant_biophys_classes: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SquintLandmark {
    pub start_site: usize, // 1-based inclusive in materialized alignment
    pub end_site: usize,   // 1-based inclusive in materialized alignment
    pub scale: String,     // "GlobalFine" | "CladeLocalFine" | "LineagePrivate" | "HorizonBubble"
    pub label: String,
    pub mean_p_fine: f64,
    pub mean_p_bub: f64,
    pub active_taxa: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SquintComponentBrief {
    pub comp_id: usize,
    pub n_taxa: usize,
    pub n_sites: usize,
    pub n_global_cols: usize,
    pub n_clade_local_cols: usize,
    pub n_lineage_private_cols: usize,
    pub resolved_internal_splits: usize,
    pub max_binary_splits: usize,
    pub shunts_detected: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SquintResultMeta {
    pub format_version: u32,
    pub squint_mode: String,
    pub mito_tga_trp: bool,
    pub scale_policy: String,
    pub comp_id: usize,
    pub total_components: usize,
    pub n_global_cols: usize,
    pub n_clade_local_cols: usize,
    pub n_lineage_private_cols: usize,
    pub mean_core_posterior: f64,
    pub squint_net_cohort_gain_nats: f64,
    pub frameshifts_repaired: Vec<SquintFrameshift>,
    pub horizon_bubbles_total: usize,
    pub bubble_shielded_columns: usize,
    pub clade_refinements: Vec<CladeRefinementRecord>,
    pub polytomy_diagnostics: Vec<PolytomyHubDiagnostic>,
    pub landmarks: Vec<SquintLandmark>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub available_components: Vec<SquintComponentBrief>,
}

#[derive(Clone, Debug)]
pub struct SquintComponentRun {
    pub comp_id: usize,
    pub names: Vec<String>,
    pub materialized_seqs: Vec<String>,
    pub alphabet_mode: &'static str,
    pub k_states: usize,
    pub result: BushwhackerResult,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkippedComponentInfo {
    pub comp_id: usize,
    pub n_taxa_after_filter: usize,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct SquintArchiveInference {
    pub format_version: u32,
    pub mode: SquintMode,
    pub mito_tga_trp: bool,
    pub total_components: usize,
    pub runs: Vec<SquintComponentRun>,
    pub skipped: Vec<SkippedComponentInfo>,
}

// ---------------------------------------------------------------------------
// Detection & .hnex Wire Parser
// ---------------------------------------------------------------------------

/// Check binary SQLite3 header magic (`"SQLite format 3\0"`).
#[inline]
pub fn is_sqlite_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 16 && &bytes[..16] == b"SQLite format 3\0"
}

/// Detect whether a text payload is a SQUINT `.hnex` archive (`BEGIN HOMOLOGY;`).
/// Must be checked BEFORE generic `#NEXUS` `MATRIX` parsing because single-component `.hnex`
/// files also emit a compatibility `BEGIN DATA; ... MATRIX` block above `BEGIN HOMOLOGY;`.
pub fn is_hnex_str(text: &str) -> bool {
    let s = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut bracket_depth = 0usize;
    for line in s.lines() {
        let mut clean = String::new();
        for ch in line.chars() {
            if ch == '[' {
                bracket_depth += 1;
            } else if ch == ']' {
                bracket_depth = bracket_depth.saturating_sub(1);
            } else if bracket_depth == 0 {
                clean.push(ch);
            }
        }
        let t = clean.trim();
        if t.len() >= 14 && t[..14].eq_ignore_ascii_case("BEGIN HOMOLOGY") {
            let rest = t[14..].trim_start();
            if rest.is_empty() || rest.starts_with(';') {
                return true;
            }
        }
    }
    false
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Single-pass percent-unescaping (`%25`->`%`, `%22`->`"`, `%3B`->`;`, `%5B`->`[`, `%5D`->`]`,
/// `%0A`->`\n`, `%0D`->`\r`, or any valid `%XX` byte). Never double-decodes `%2522`.
pub fn hnex_unescape(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn str_to_mode(s: &str) -> Result<SquintMode, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "codon" => Ok(SquintMode::Codon),
        "protein" => Ok(SquintMode::Protein),
        "dna" => Ok(SquintMode::Dna),
        "hybrid" => Ok(SquintMode::Hybrid),
        other => Err(format!("Unknown SQUINT HOMOLOGY mode '{other}'")),
    }
}

fn str_to_scale(s: &str) -> Result<HomologyScale, String> {
    match s.trim() {
        "GlobalFine" => Ok(HomologyScale::GlobalFine),
        "CladeLocalFine" => Ok(HomologyScale::CladeLocalFine),
        "LineagePrivate" => Ok(HomologyScale::LineagePrivate),
        other => Err(format!("Unknown SQUINT block scale '{other}'")),
    }
}

fn parse_f64_csv(s: &str) -> Result<Vec<f64>, String> {
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|tok| {
            tok.trim()
                .parse::<f64>()
                .map_err(|e| format!("Invalid f64 '{tok}' in HOMOLOGY CSV: {e}"))
        })
        .collect()
}

fn parse_segments(s: &str) -> Result<Vec<SquintSegment>, String> {
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|tok| {
            let parts: Vec<&str> = tok.trim().split(':').collect();
            if parts.len() != 4 {
                return Err(format!("Malformed BLOCK segs token '{tok}'"));
            }
            Ok(SquintSegment {
                local_seq_idx: parts[0]
                    .parse()
                    .map_err(|e| format!("Invalid seg local_seq_idx '{tok}': {e}"))?,
                seq_id: parts[1]
                    .parse()
                    .map_err(|e| format!("Invalid seg seq_id '{tok}': {e}"))?,
                start_pos: parts[2]
                    .parse()
                    .map_err(|e| format!("Invalid seg start_pos '{tok}': {e}"))?,
                end_pos: parts[3]
                    .parse()
                    .map_err(|e| format!("Invalid seg end_pos '{tok}': {e}"))?,
            })
        })
        .collect()
}

fn parse_intervals(s: &str) -> Result<Vec<(usize, usize, usize)>, String> {
    if s.trim().is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|tok| {
            let parts: Vec<&str> = tok.trim().split(':').collect();
            if parts.len() != 3 {
                return Err(format!("Malformed BUBBLE interval '{tok}'"));
            }
            Ok((
                parts[0]
                    .parse()
                    .map_err(|e| format!("Invalid interval '{tok}': {e}"))?,
                parts[1]
                    .parse()
                    .map_err(|e| format!("Invalid interval '{tok}': {e}"))?,
                parts[2]
                    .parse()
                    .map_err(|e| format!("Invalid interval '{tok}': {e}"))?,
            ))
        })
        .collect()
}

fn parse_kv_tokens(stmt: &str) -> Result<(&str, HashMap<String, String>), String> {
    let trimmed = stmt.trim().trim_end_matches(';').trim();
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let tag = &trimmed[..i];
    let mut map = HashMap::new();

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let k_start = i;
        while i < bytes.len() && bytes[i] != b'=' {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(format!("Expected '=' in HOMOLOGY statement: {stmt}"));
        }
        let key = trimmed[k_start..i].trim().to_string();
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let v_start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            if i >= bytes.len() {
                return Err(format!(
                    "Unterminated double quote in HOMOLOGY statement: {stmt}"
                ));
            }
            map.insert(key, hnex_unescape(&trimmed[v_start..i]));
            i += 1;
        } else {
            let v_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            map.insert(key, trimmed[v_start..i].to_string());
        }
    }
    Ok((tag, map))
}

fn req_str<'a>(m: &'a HashMap<String, String>, k: &str) -> Result<&'a str, String> {
    m.get(k)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("Missing required key '{k}' in SQUINT HOMOLOGY record"))
}

fn req_parse<T: std::str::FromStr>(m: &HashMap<String, String>, k: &str) -> Result<T, String>
where
    <T as std::str::FromStr>::Err: std::fmt::Display,
{
    let s = req_str(m, k)?;
    s.parse::<T>()
        .map_err(|e| format!("Invalid '{k}'='{s}' in SQUINT HOMOLOGY record: {e}"))
}

fn req_opt_usize(m: &HashMap<String, String>, k: &str) -> Result<Option<usize>, String> {
    let s = req_str(m, k)?;
    if s == "-" {
        Ok(None)
    } else {
        s.parse::<usize>()
            .map(Some)
            .map_err(|e| format!("Invalid '{k}'='{s}' in SQUINT HOMOLOGY record: {e}"))
    }
}

fn validate_squint_archive(arch: &SquintArchive) -> Result<(), String> {
    let step = arch.mode.token_step();
    let mut seq_by_id: HashMap<usize, &SquintSeq> = HashMap::with_capacity(arch.seqs.len());
    for s in &arch.seqs {
        if s.raw_seq.len() != s.seq_len * step {
            return Err(format!(
                "SQUINT SEQ id={} ('{}') raw length {} != len ({}) * step ({})",
                s.seq_id,
                s.name,
                s.raw_seq.len(),
                s.seq_len,
                step
            ));
        }
        seq_by_id.insert(s.seq_id, s);
    }

    for comp in &arch.components {
        for &sid in &comp.seq_ids {
            let sq = seq_by_id.get(&sid).ok_or_else(|| {
                format!(
                    "SQUINT COMP {} references unknown seq_id={sid}",
                    comp.comp_id
                )
            })?;
            if sq.comp_id != comp.comp_id {
                return Err(format!(
                    "SQUINT SEQ id={sid} has comp={} != COMP {}",
                    sq.comp_id, comp.comp_id
                ));
            }
        }
        for blk in &comp.blocks {
            if blk.fine_posteriors.len() != blk.col_len
                || blk.bubble_posteriors.len() != blk.col_len
            {
                return Err(format!(
                    "SQUINT BLOCK id={} in COMP {} posterior vector length mismatch (expected {})",
                    blk.block_id, comp.comp_id, blk.col_len
                ));
            }
            if let Some(ref pc) = blk.coding_posteriors {
                if pc.len() != blk.col_len {
                    return Err(format!(
                        "SQUINT BLOCK id={} in COMP {} p_coding length {} != col_len {}",
                        blk.block_id,
                        comp.comp_id,
                        pc.len(),
                        blk.col_len
                    ));
                }
            }
            for seg in &blk.segments {
                let sq = seq_by_id.get(&seg.seq_id).ok_or_else(|| {
                    format!(
                        "SQUINT BLOCK id={} references unknown seq_id={}",
                        blk.block_id, seg.seq_id
                    )
                })?;
                if seg.end_pos < seg.start_pos || seg.end_pos - seg.start_pos != blk.col_len {
                    return Err(format!(
                        "SQUINT BLOCK id={} seg {}..{} span != col_len {}",
                        blk.block_id, seg.start_pos, seg.end_pos, blk.col_len
                    ));
                }
                if seg.end_pos > sq.seq_len {
                    return Err(format!(
                        "SQUINT BLOCK id={} seg end_pos={} exceeds SEQ id={} len={}",
                        blk.block_id, seg.end_pos, sq.seq_id, sq.seq_len
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Parse a SQUINT `.hnex` (`#NEXUS` + `BEGIN HOMOLOGY;`) text archive.
pub fn read_hnex_str(text: &str) -> Result<SquintArchive, String> {
    let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);

    // Locate `BEGIN HOMOLOGY;` outside NEXUS `[...]` comments
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut bracket_depth = 0usize;
    let mut homology_body_start: Option<usize> = None;

    while pos < bytes.len() {
        let ch = bytes[pos];
        if ch == b'[' {
            bracket_depth += 1;
            pos += 1;
            continue;
        }
        if ch == b']' {
            bracket_depth = bracket_depth.saturating_sub(1);
            pos += 1;
            continue;
        }
        if bracket_depth == 0 && (pos == 0 || bytes[pos - 1].is_ascii_whitespace() || bytes[pos - 1] == b';') {
            if bytes[pos..].len() >= 14 && text[pos..pos + 14].eq_ignore_ascii_case("BEGIN HOMOLOGY") {
                let mut p2 = pos + 14;
                while p2 < bytes.len() && bytes[p2].is_ascii_whitespace() {
                    p2 += 1;
                }
                if p2 < bytes.len() && bytes[p2] == b';' {
                    homology_body_start = Some(p2 + 1);
                    break;
                }
            }
        }
        pos += 1;
    }

    let start_idx = homology_body_start
        .ok_or_else(|| "Missing 'BEGIN HOMOLOGY;' block in .hnex input.".to_string())?;

    // Tokenize `;`-terminated statements inside `BEGIN HOMOLOGY; ... END;`, respecting `"..."`
    // (where `;` and `[` are percent-escaped in canonical `.hnex`, and quoted strings never split statements)
    let body = &text[start_idx..];
    let b_bytes = body.as_bytes();
    let mut stmts: Vec<&str> = Vec::new();
    let mut st_start = 0usize;
    let mut in_quotes = false;
    let mut comment_depth = 0usize;
    let mut idx = 0usize;
    while idx < b_bytes.len() {
        let b = b_bytes[idx];
        if !in_quotes {
            if b == b'[' {
                comment_depth += 1;
                idx += 1;
                continue;
            }
            if b == b']' && comment_depth > 0 {
                comment_depth -= 1;
                idx += 1;
                continue;
            }
        }
        if comment_depth == 0 {
            if b == b'"' {
                in_quotes = !in_quotes;
            } else if b == b';' && !in_quotes {
                let s_slice = body[st_start..idx].trim();
                if !s_slice.is_empty() {
                    if s_slice.eq_ignore_ascii_case("END") {
                        break;
                    }
                    stmts.push(s_slice);
                }
                st_start = idx + 1;
            }
        }
        idx += 1;
    }

    let mut saw_meta = false;
    let mut format_version = 1u32;
    let mut mode = SquintMode::Protein;
    let mut mito_tga_trp = false;
    let mut raw_null_cohort_nats = 0.0;
    let mut provenance_cohort_nats = 0.0;
    let mut net_cohort_gain_nats = 0.0;
    let mut seqs: Vec<SquintSeq> = Vec::new();
    let mut comps: BTreeMap<usize, SquintComponent> = BTreeMap::new();

    for raw_stmt in stmts {
        // Strip any outer `[...]` comments if present before the statement tag
        let mut cleaned = String::with_capacity(raw_stmt.len());
        let mut c_depth = 0usize;
        let mut q = false;
        for ch in raw_stmt.chars() {
            if ch == '"' && c_depth == 0 {
                q = !q;
                cleaned.push(ch);
            } else if !q && ch == '[' {
                c_depth += 1;
            } else if !q && ch == ']' && c_depth > 0 {
                c_depth -= 1;
            } else if c_depth == 0 {
                cleaned.push(ch);
            }
        }
        let line = cleaned.trim();
        if line.is_empty() {
            continue;
        }
        if line.eq_ignore_ascii_case("END") {
            break;
        }

        let (tag, kv) = parse_kv_tokens(line)?;
        match tag.to_ascii_uppercase().as_str() {
            "META" => {
                saw_meta = true;
                format_version = req_parse(&kv, "version")?;
                if format_version != 1 {
                    return Err(format!(
                        "Unsupported SQUINT .hnex format version {} (expected 1)",
                        format_version
                    ));
                }
                mode = str_to_mode(req_str(&kv, "mode")?)?;
                mito_tga_trp = kv
                    .get("mito_tga_trp")
                    .map(|s| s.parse::<bool>())
                    .transpose()
                    .map_err(|e| format!("Invalid mito_tga_trp: {e}"))?
                    .unwrap_or(false);
                raw_null_cohort_nats = kv
                    .get("raw_null_nats")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                provenance_cohort_nats = kv
                    .get("prov_nats")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                net_cohort_gain_nats = kv
                    .get("net_gain_nats")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
            }
            "SEQ" => {
                seqs.push(SquintSeq {
                    seq_id: req_parse(&kv, "id")?,
                    name: req_str(&kv, "name")?.to_string(),
                    comp_id: req_parse(&kv, "comp")?,
                    local_seq_idx: req_parse(&kv, "local")?,
                    orig_offset: kv
                        .get("orig_offset")
                        .map(|s| s.parse::<usize>())
                        .transpose()
                        .map_err(|e| format!("Invalid orig_offset: {e}"))?
                        .unwrap_or(0),
                    seq_len: req_parse(&kv, "len")?,
                    raw_seq: req_str(&kv, "raw")?.to_string(),
                });
            }
            "COMP" => {
                let comp_id: usize = req_parse(&kv, "id")?;
                let seq_ids_s = req_str(&kv, "seq_ids")?;
                let seq_ids: Vec<usize> = if seq_ids_s.trim().is_empty() {
                    Vec::new()
                } else {
                    seq_ids_s
                        .split(',')
                        .map(|t| {
                            t.trim()
                                .parse::<usize>()
                                .map_err(|e| format!("Invalid COMP seq_ids '{t}': {e}"))
                        })
                        .collect::<Result<Vec<_>, _>>()?
                };
                comps.insert(
                    comp_id,
                    SquintComponent {
                        comp_id,
                        root_node_id: req_parse(&kv, "root")?,
                        num_columns: req_parse(&kv, "n_cols")?,
                        num_global_fine_cols: req_parse(&kv, "n_global")?,
                        num_clade_local_cols: req_parse(&kv, "n_clade")?,
                        num_lineage_private_cols: req_parse(&kv, "n_priv")?,
                        mean_core_posterior: kv
                            .get("mean_p_core")
                            .and_then(|s| s.parse::<f64>().ok())
                            .unwrap_or(1.0),
                        seq_ids,
                        newick_tree: kv.get("newick").cloned().unwrap_or_default(),
                        tree_nodes: Vec::new(),
                        blocks: Vec::new(),
                        horizon_bubbles: Vec::new(),
                        frameshifts_repaired: Vec::new(),
                    },
                );
            }
            "NODE" => {
                let comp_id: usize = req_parse(&kv, "comp")?;
                let comp = comps
                    .get_mut(&comp_id)
                    .ok_or_else(|| format!("HOMOLOGY NODE references unknown COMP {comp_id}"))?;
                comp.tree_nodes.push(SquintTreeNode {
                    node_id: req_parse(&kv, "id")?,
                    is_leaf: req_parse(&kv, "leaf")?,
                    label: kv.get("label").cloned().unwrap_or_default(),
                    left_node_id: req_opt_usize(&kv, "left")?,
                    right_node_id: req_opt_usize(&kv, "right")?,
                    len_left: req_parse(&kv, "len_l")?,
                    len_right: req_parse(&kv, "len_r")?,
                    local_seq_idx: req_opt_usize(&kv, "seq")?,
                });
            }
            "BLOCK" => {
                let comp_id: usize = req_parse(&kv, "comp")?;
                let comp = comps
                    .get_mut(&comp_id)
                    .ok_or_else(|| format!("HOMOLOGY BLOCK references unknown COMP {comp_id}"))?;
                let coding_posteriors = match kv.get("p_coding") {
                    Some(s) => Some(parse_f64_csv(s)?),
                    None => None,
                };
                comp.blocks.push(SquintBlock {
                    block_id: req_parse(&kv, "id")?,
                    col_start: req_parse(&kv, "col_start")?,
                    col_len: req_parse(&kv, "col_len")?,
                    scale: str_to_scale(req_str(&kv, "scale")?)?,
                    owner_node_id: req_parse(&kv, "owner")?,
                    segments: parse_segments(req_str(&kv, "segs")?)?,
                    fine_posteriors: parse_f64_csv(req_str(&kv, "p_fine")?)?,
                    bubble_posteriors: parse_f64_csv(req_str(&kv, "p_bub")?)?,
                    coding_posteriors,
                });
            }
            "BUBBLE" => {
                let comp_id: usize = req_parse(&kv, "comp")?;
                let comp = comps
                    .get_mut(&comp_id)
                    .ok_or_else(|| format!("HOMOLOGY BUBBLE references unknown COMP {comp_id}"))?;
                let cls_raw = kv.get("class").map(|s| s.as_str()).unwrap_or("-");
                let dominant_biophys_class = if cls_raw == "-" || cls_raw.is_empty() {
                    None
                } else {
                    Some(cls_raw.to_string())
                };
                comp.horizon_bubbles.push(SquintHorizonBubble {
                    tree_merge_step: kv
                        .get("step")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0),
                    split_node_id: req_parse(&kv, "split")?,
                    left_node_id: req_parse(&kv, "left_node")?,
                    right_node_id: req_parse(&kv, "right_node")?,
                    left_clade_size: req_parse(&kv, "l_size")?,
                    right_clade_size: req_parse(&kv, "r_size")?,
                    left_col_span: req_parse(&kv, "l_span")?,
                    right_col_span: req_parse(&kv, "r_span")?,
                    left_intervals: parse_intervals(req_str(&kv, "l_iv")?)?,
                    right_intervals: parse_intervals(req_str(&kv, "r_iv")?)?,
                    dominant_biophys_class,
                    macro_biophys_gain_nats: kv
                        .get("gain")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0.0),
                    delta_hydropathy: kv
                        .get("d_hydro")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0.0),
                    delta_charge: kv
                        .get("d_chg")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0.0),
                });
            }
            "FS" => {
                let comp_id: usize = req_parse(&kv, "comp")?;
                let comp = comps
                    .get_mut(&comp_id)
                    .ok_or_else(|| format!("HOMOLOGY FS references unknown COMP {comp_id}"))?;
                comp.frameshifts_repaired.push(SquintFrameshift {
                    seq_id: req_str(&kv, "seq")?.to_string(),
                    approx_codon_pos: req_parse(&kv, "codon_pos")?,
                    nt_pos: req_parse(&kv, "nt_pos")?,
                    phase_shift: req_parse(&kv, "shift")?,
                    mdl_gain_nats: kv
                        .get("gain")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0.0),
                });
            }
            _ => {
                // Forward-compatible: ignore unknown future record tags inside BEGIN HOMOLOGY
            }
        }
    }

    if !saw_meta {
        return Err("Missing META statement inside BEGIN HOMOLOGY block.".to_string());
    }

    seqs.sort_by_key(|s| s.seq_id);
    for comp in comps.values_mut() {
        comp.tree_nodes.sort_by_key(|n| n.node_id);
        comp.blocks.sort_by_key(|b| (b.col_start, b.block_id));
    }

    let arch = SquintArchive {
        format_version,
        mode,
        mito_tga_trp,
        raw_null_cohort_nats,
        provenance_cohort_nats,
        net_cohort_gain_nats,
        seqs,
        components: comps.into_values().collect(),
    };
    validate_squint_archive(&arch)?;
    Ok(arch)
}

// ---------------------------------------------------------------------------
// Native Zero-Crate SQLite3 (.hdb) Reader (`--features sqlite`)
// ---------------------------------------------------------------------------

#[cfg(all(not(target_arch = "wasm32"), feature = "sqlite"))]
mod hdb_sqlite {
    use super::*;
    use std::ffi::{c_char, c_int, c_void, CStr, CString};

    #[allow(non_camel_case_types)]
    enum sqlite3 {}
    #[allow(non_camel_case_types)]
    enum sqlite3_stmt {}

    const SQLITE_OK: c_int = 0;
    const SQLITE_ROW: c_int = 100;
    const SQLITE_DONE: c_int = 101;
    const SQLITE_NULL: c_int = 5;
    const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;

    #[link(name = "sqlite3")]
    extern "C" {
        fn sqlite3_open_v2(
            filename: *const c_char,
            pp_db: *mut *mut sqlite3,
            flags: c_int,
            z_vfs: *const c_char,
        ) -> c_int;
        fn sqlite3_close_v2(db: *mut sqlite3) -> c_int;
        fn sqlite3_errmsg(db: *mut sqlite3) -> *const c_char;
        fn sqlite3_prepare_v2(
            db: *mut sqlite3,
            z_sql: *const c_char,
            n_byte: c_int,
            pp_stmt: *mut *mut sqlite3_stmt,
            pz_tail: *mut *const c_char,
        ) -> c_int;
        fn sqlite3_step(stmt: *mut sqlite3_stmt) -> c_int;
        fn sqlite3_finalize(stmt: *mut sqlite3_stmt) -> c_int;
        fn sqlite3_bind_int64(stmt: *mut sqlite3_stmt, idx: c_int, val: i64) -> c_int;
        fn sqlite3_column_int64(stmt: *mut sqlite3_stmt, col: c_int) -> i64;
        fn sqlite3_column_double(stmt: *mut sqlite3_stmt, col: c_int) -> f64;
        fn sqlite3_column_text(stmt: *mut sqlite3_stmt, col: c_int) -> *const u8;
        fn sqlite3_column_bytes(stmt: *mut sqlite3_stmt, col: c_int) -> c_int;
        fn sqlite3_column_type(stmt: *mut sqlite3_stmt, col: c_int) -> c_int;
    }

    struct SqliteDb {
        raw: *mut sqlite3,
    }

    impl Drop for SqliteDb {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = sqlite3_close_v2(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    impl SqliteDb {
        fn open_readonly(path: &Path) -> Result<Self, String> {
            let p_str = path
                .to_str()
                .ok_or_else(|| format!("Non-UTF8 .hdb path: {}", path.display()))?;
            let c_path = CString::new(p_str).map_err(|e| format!("Invalid .hdb path: {e}"))?;
            let mut raw: *mut sqlite3 = std::ptr::null_mut();
            let rc = unsafe {
                sqlite3_open_v2(
                    c_path.as_ptr(),
                    &mut raw,
                    SQLITE_OPEN_READONLY,
                    std::ptr::null(),
                )
            };
            if rc != SQLITE_OK {
                let msg = if !raw.is_null() {
                    let err_ptr = unsafe { sqlite3_errmsg(raw) };
                    let s = if err_ptr.is_null() {
                        format!("sqlite3_open_v2 failed (rc={rc})")
                    } else {
                        unsafe { CStr::from_ptr(err_ptr) }
                            .to_string_lossy()
                            .into_owned()
                    };
                    unsafe {
                        let _ = sqlite3_close_v2(raw);
                    }
                    s
                } else {
                    format!("sqlite3_open_v2 failed (rc={rc})")
                };
                return Err(format!("Failed to open .hdb '{}': {msg}", path.display()));
            }
            let _ = std::mem::size_of::<*mut c_void>();
            Ok(Self { raw })
        }

        fn err_msg(&self) -> String {
            if self.raw.is_null() {
                return "null sqlite3 handle".to_string();
            }
            let ptr = unsafe { sqlite3_errmsg(self.raw) };
            if ptr.is_null() {
                "unknown sqlite3 error".to_string()
            } else {
                unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned()
            }
        }

        fn prepare<'a>(&'a self, sql: &str) -> Result<SqliteStmt<'a>, String> {
            let n_bytes = c_int::try_from(sql.len()).map_err(|_| "SQL query too long")?;
            let mut stmt: *mut sqlite3_stmt = std::ptr::null_mut();
            let rc = unsafe {
                sqlite3_prepare_v2(
                    self.raw,
                    sql.as_ptr() as *const c_char,
                    n_bytes,
                    &mut stmt,
                    std::ptr::null_mut(),
                )
            };
            if rc != SQLITE_OK || stmt.is_null() {
                if !stmt.is_null() {
                    unsafe {
                        let _ = sqlite3_finalize(stmt);
                    }
                }
                return Err(format!("SQLite prepare error ({rc}): {}", self.err_msg()));
            }
            Ok(SqliteStmt {
                raw: stmt,
                db: self,
            })
        }
    }

    struct SqliteStmt<'a> {
        raw: *mut sqlite3_stmt,
        db: &'a SqliteDb,
    }

    impl<'a> Drop for SqliteStmt<'a> {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = sqlite3_finalize(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    impl<'a> SqliteStmt<'a> {
        fn bind_i64(&self, idx: c_int, val: i64) -> Result<(), String> {
            let rc = unsafe { sqlite3_bind_int64(self.raw, idx, val) };
            if rc != SQLITE_OK {
                return Err(format!("SQLite bind_int64({idx}): {}", self.db.err_msg()));
            }
            Ok(())
        }

        fn step_row(&self) -> Result<bool, String> {
            let rc = unsafe { sqlite3_step(self.raw) };
            match rc {
                SQLITE_ROW => Ok(true),
                SQLITE_DONE => Ok(false),
                _ => Err(format!("SQLite step error ({rc}): {}", self.db.err_msg())),
            }
        }

        fn col_i64(&self, col: c_int) -> i64 {
            unsafe { sqlite3_column_int64(self.raw, col) }
        }

        fn col_usize(&self, col: c_int) -> Result<usize, String> {
            let v = self.col_i64(col);
            usize::try_from(v).map_err(|_| format!("Negative integer {v} at SQLite column {col}"))
        }

        fn col_opt_usize(&self, col: c_int) -> Result<Option<usize>, String> {
            if unsafe { sqlite3_column_type(self.raw, col) } == SQLITE_NULL {
                Ok(None)
            } else {
                self.col_usize(col).map(Some)
            }
        }

        fn col_f64(&self, col: c_int) -> f64 {
            unsafe { sqlite3_column_double(self.raw, col) }
        }

        fn col_text(&self, col: c_int) -> String {
            if unsafe { sqlite3_column_type(self.raw, col) } == SQLITE_NULL {
                return String::new();
            }
            let ptr = unsafe { sqlite3_column_text(self.raw, col) };
            let len = unsafe { sqlite3_column_bytes(self.raw, col) }.max(0) as usize;
            if ptr.is_null() || len == 0 {
                return String::new();
            }
            let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
            String::from_utf8_lossy(slice).into_owned()
        }

        fn col_opt_text(&self, col: c_int) -> Option<String> {
            if unsafe { sqlite3_column_type(self.raw, col) } == SQLITE_NULL {
                None
            } else {
                Some(self.col_text(col))
            }
        }
    }

    pub(super) fn read_hdb_archive(path: &Path) -> Result<SquintArchive, String> {
        let db = SqliteDb::open_readonly(path)?;

        let mut meta = HashMap::new();
        let st_meta = db.prepare("SELECT key, val FROM meta;")?;
        while st_meta.step_row()? {
            meta.insert(st_meta.col_text(0), st_meta.col_text(1));
        }

        let format_version: u32 = meta
            .get("format_version")
            .ok_or_else(|| "Missing format_version in .hdb meta table".to_string())?
            .parse()
            .map_err(|e| format!("Invalid .hdb format_version: {e}"))?;
        if format_version != 1 {
            return Err(format!(
                "Unsupported SQUINT .hdb format_version={format_version} (expected 1)"
            ));
        }
        let mode = str_to_mode(
            meta.get("mode")
                .ok_or_else(|| "Missing mode in .hdb meta table".to_string())?,
        )?;
        let mito_tga_trp: bool = meta
            .get("mito_tga_trp")
            .and_then(|s| s.parse().ok())
            .unwrap_or(false);
        let raw_null_cohort_nats: f64 = meta
            .get("raw_null_cohort_nats")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let provenance_cohort_nats: f64 = meta
            .get("provenance_cohort_nats")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let net_cohort_gain_nats: f64 = meta
            .get("net_cohort_gain_nats")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);

        // Check whether `blocks` has optional `p_coding_csv` column
        let mut has_p_coding_col = false;
        let st_ti = db.prepare("PRAGMA table_info(blocks);")?;
        while st_ti.step_row()? {
            if st_ti.col_text(1) == "p_coding_csv" {
                has_p_coding_col = true;
            }
        }

        let mut seqs = Vec::new();
        let st_s = db.prepare(
            "SELECT seq_id, name, comp_id, local_seq_idx, orig_offset, seq_len, raw_seq FROM sequences ORDER BY seq_id;",
        )?;
        while st_s.step_row()? {
            seqs.push(SquintSeq {
                seq_id: st_s.col_usize(0)?,
                name: st_s.col_text(1),
                comp_id: st_s.col_usize(2)?,
                local_seq_idx: st_s.col_usize(3)?,
                orig_offset: st_s.col_usize(4)?,
                seq_len: st_s.col_usize(5)?,
                raw_seq: st_s.col_text(6),
            });
        }

        let mut comp_ids = Vec::new();
        let st_cid = db.prepare("SELECT comp_id FROM components ORDER BY comp_id;")?;
        while st_cid.step_row()? {
            comp_ids.push(st_cid.col_usize(0)?);
        }

        let mut components = Vec::with_capacity(comp_ids.len());
        for comp_id in comp_ids {
            let st_c = db.prepare(
                "SELECT root_node_id, num_columns, num_global_fine_cols, num_clade_local_cols, num_lineage_private_cols, mean_core_posterior, seq_ids_csv, newick_tree FROM components WHERE comp_id = ?1;",
            )?;
            st_c.bind_i64(1, comp_id as i64)?;
            if !st_c.step_row()? {
                return Err(format!("Component {comp_id} missing in .hdb"));
            }
            let root_node_id = st_c.col_usize(0)?;
            let num_columns = st_c.col_usize(1)?;
            let num_global_fine_cols = st_c.col_usize(2)?;
            let num_clade_local_cols = st_c.col_usize(3)?;
            let num_lineage_private_cols = st_c.col_usize(4)?;
            let mean_core_posterior = st_c.col_f64(5);
            let seq_ids_csv = st_c.col_text(6);
            let newick_tree = st_c.col_text(7);
            let seq_ids: Vec<usize> = if seq_ids_csv.trim().is_empty() {
                Vec::new()
            } else {
                seq_ids_csv
                    .split(',')
                    .map(|t| t.trim().parse::<usize>().map_err(|e| format!("{e}")))
                    .collect::<Result<Vec<_>, _>>()?
            };

            let mut tree_nodes = Vec::new();
            let st_n = db.prepare(
                "SELECT node_id, is_leaf, label, left_node_id, right_node_id, len_left, len_right, local_seq_idx FROM tree_nodes WHERE comp_id = ?1 ORDER BY node_id;",
            )?;
            st_n.bind_i64(1, comp_id as i64)?;
            while st_n.step_row()? {
                tree_nodes.push(SquintTreeNode {
                    node_id: st_n.col_usize(0)?,
                    is_leaf: st_n.col_i64(1) != 0,
                    label: st_n.col_text(2),
                    left_node_id: st_n.col_opt_usize(3)?,
                    right_node_id: st_n.col_opt_usize(4)?,
                    len_left: st_n.col_f64(5),
                    len_right: st_n.col_f64(6),
                    local_seq_idx: st_n.col_opt_usize(7)?,
                });
            }

            let mut blocks = Vec::new();
            let mut blk_idx_by_id = HashMap::new();
            let blk_sql = if has_p_coding_col {
                "SELECT block_id, col_start, col_len, scale, owner_node_id, fine_posteriors_csv, bubble_posteriors_csv, p_coding_csv FROM blocks WHERE comp_id = ?1 ORDER BY col_start, block_id;"
            } else {
                "SELECT block_id, col_start, col_len, scale, owner_node_id, fine_posteriors_csv, bubble_posteriors_csv FROM blocks WHERE comp_id = ?1 ORDER BY col_start, block_id;"
            };
            let st_b = db.prepare(blk_sql)?;
            st_b.bind_i64(1, comp_id as i64)?;
            while st_b.step_row()? {
                let bid = st_b.col_usize(0)?;
                let coding_posteriors = if has_p_coding_col {
                    match st_b.col_opt_text(7) {
                        Some(s) if !s.trim().is_empty() => Some(parse_f64_csv(&s)?),
                        _ => None,
                    }
                } else {
                    None
                };
                blk_idx_by_id.insert(bid, blocks.len());
                blocks.push(SquintBlock {
                    block_id: bid,
                    col_start: st_b.col_usize(1)?,
                    col_len: st_b.col_usize(2)?,
                    scale: str_to_scale(&st_b.col_text(3))?,
                    owner_node_id: st_b.col_usize(4)?,
                    segments: Vec::new(),
                    fine_posteriors: parse_f64_csv(&st_b.col_text(5))?,
                    bubble_posteriors: parse_f64_csv(&st_b.col_text(6))?,
                    coding_posteriors,
                });
            }

            let st_seg = db.prepare(
                "SELECT block_id, local_seq_idx, seq_id, start_pos, end_pos FROM block_segments WHERE comp_id = ?1 ORDER BY block_id, local_seq_idx;",
            )?;
            st_seg.bind_i64(1, comp_id as i64)?;
            while st_seg.step_row()? {
                let bid = st_seg.col_usize(0)?;
                if let Some(&idx) = blk_idx_by_id.get(&bid) {
                    blocks[idx].segments.push(SquintSegment {
                        local_seq_idx: st_seg.col_usize(1)?,
                        seq_id: st_seg.col_usize(2)?,
                        start_pos: st_seg.col_usize(3)?,
                        end_pos: st_seg.col_usize(4)?,
                    });
                }
            }

            let mut horizon_bubbles = Vec::new();
            let st_hb = db.prepare(
                "SELECT tree_merge_step, split_node_id, left_node_id, right_node_id, left_clade_size, right_clade_size, left_col_span, right_col_span, left_intervals_str, right_intervals_str, dominant_biophys_class, macro_biophys_gain_nats, delta_hydropathy, delta_charge FROM horizon_bubbles WHERE comp_id = ?1 ORDER BY bubble_idx;",
            )?;
            st_hb.bind_i64(1, comp_id as i64)?;
            while st_hb.step_row()? {
                horizon_bubbles.push(SquintHorizonBubble {
                    tree_merge_step: st_hb.col_usize(0)?,
                    split_node_id: st_hb.col_usize(1)?,
                    left_node_id: st_hb.col_usize(2)?,
                    right_node_id: st_hb.col_usize(3)?,
                    left_clade_size: st_hb.col_usize(4)?,
                    right_clade_size: st_hb.col_usize(5)?,
                    left_col_span: st_hb.col_usize(6)?,
                    right_col_span: st_hb.col_usize(7)?,
                    left_intervals: parse_intervals(&st_hb.col_text(8))?,
                    right_intervals: parse_intervals(&st_hb.col_text(9))?,
                    dominant_biophys_class: st_hb.col_opt_text(10).filter(|s| s != "-" && !s.is_empty()),
                    macro_biophys_gain_nats: st_hb.col_f64(11),
                    delta_hydropathy: st_hb.col_f64(12),
                    delta_charge: st_hb.col_f64(13),
                });
            }

            let mut frameshifts_repaired = Vec::new();
            let st_fs = db.prepare(
                "SELECT seq_id, approx_codon_pos, nt_pos, phase_shift, mdl_gain_nats FROM frameshifts WHERE comp_id = ?1 ORDER BY fs_idx;",
            )?;
            st_fs.bind_i64(1, comp_id as i64)?;
            while st_fs.step_row()? {
                frameshifts_repaired.push(SquintFrameshift {
                    seq_id: st_fs.col_text(0),
                    approx_codon_pos: st_fs.col_usize(1)?,
                    nt_pos: st_fs.col_usize(2)?,
                    phase_shift: st_fs.col_usize(3)? as u8,
                    mdl_gain_nats: st_fs.col_f64(4),
                });
            }

            components.push(SquintComponent {
                comp_id,
                root_node_id,
                num_columns,
                num_global_fine_cols,
                num_clade_local_cols,
                num_lineage_private_cols,
                mean_core_posterior,
                seq_ids,
                newick_tree,
                tree_nodes,
                blocks,
                horizon_bubbles,
                frameshifts_repaired,
            });
        }

        let arch = SquintArchive {
            format_version,
            mode,
            mito_tga_trp,
            raw_null_cohort_nats,
            provenance_cohort_nats,
            net_cohort_gain_nats,
            seqs,
            components,
        };
        validate_squint_archive(&arch)?;
        Ok(arch)
    }
}

pub fn read_hdb_file(path: &Path) -> Result<SquintArchive, String> {
    #[cfg(all(not(target_arch = "wasm32"), feature = "sqlite"))]
    {
        hdb_sqlite::read_hdb_archive(path)
    }
    #[cfg(not(all(not(target_arch = "wasm32"), feature = "sqlite")))]
    {
        let _ = path;
        Err(
            "SQUINT .hdb SQLite archives require building bushwhacker with '--features sqlite' (or convert via 'squint convert input.hdb -o input.hnex')."
                .to_string(),
        )
    }
}

// ---------------------------------------------------------------------------
// Slicing, Materialization & Multi-Scale Non-Circular MDL Induction
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ColumnDescriptor {
    _comp_col: usize,
    block_id: usize,
    scale: HomologyScale,
    p_fine: f64,
    p_bub: f64,
    /// `tokens[admitted_taxon_idx]` holds either the 1-char or 3-char slice in `raw_seq`, or `None` for gap.
    tokens: Vec<Option<(usize, usize)>>,
}

/// Resolve an optional `--region` specification into a half-open component column window `[col_lo, col_hi)`.
/// Supported forms:
/// - `<start>-<end>`: 1-based inclusive component column coordinates
/// - `<seq_name>:<start>-<end>`: 1-based inclusive token coordinates on `<seq_name>`
/// - `nt:<seq_name>:<start>-<end>`: 1-based inclusive original nucleotide coordinates on `<seq_name>`
fn resolve_region_window(
    region_spec: &str,
    comp: &SquintComponent,
    seq_by_id: &HashMap<usize, &SquintSeq>,
    step: usize,
) -> Result<Option<(usize, usize)>, String> {
    let spec = region_spec.trim();
    if spec.is_empty() {
        return Ok(None);
    }

    let parse_range_1based = |r: &str| -> Result<(usize, usize), String> {
        let (a_s, b_s) = r.split_once('-').ok_or_else(|| {
            format!("Invalid --region range '{r}' (expected START-END, 1-based inclusive)")
        })?;
        let start_1: usize = a_s
            .trim()
            .parse()
            .map_err(|e| format!("Invalid --region start '{a_s}': {e}"))?;
        let end_1: usize = b_s
            .trim()
            .parse()
            .map_err(|e| format!("Invalid --region end '{b_s}': {e}"))?;
        if start_1 == 0 || end_1 < start_1 {
            return Err(format!(
                "Invalid --region range '{r}' (requires 1 <= START <= END)"
            ));
        }
        Ok((start_1 - 1, end_1))
    };

    if !spec.contains(':') {
        let (lo, hi) = parse_range_1based(spec)?;
        return Ok(Some((lo.min(comp.num_columns), hi.min(comp.num_columns))));
    }

    let (is_nt, seq_name, range_str) = if let Some(rest) = spec.strip_prefix("nt:") {
        let (nm, rg) = rest.rsplit_once(':').ok_or_else(|| {
            format!("Invalid --region '{spec}' (expected nt:<SEQ>:<START>-<END>)")
        })?;
        (true, nm.trim(), rg.trim())
    } else {
        let (nm, rg) = spec
            .rsplit_once(':')
            .ok_or_else(|| format!("Invalid --region '{spec}' (expected <SEQ>:<START>-<END>)"))?;
        (false, nm.trim(), rg.trim())
    };

    let (raw_lo, raw_hi) = parse_range_1based(range_str)?;

    // Check if `seq_name` belongs to this component
    let Some(&target_sid) = comp.seq_ids.iter().find(|&&sid| {
        seq_by_id
            .get(&sid)
            .map(|sq| sq.name == seq_name)
            .unwrap_or(false)
    }) else {
        return Ok(Some((0, 0)));
    };
    let sq = seq_by_id[&target_sid];

    let (tok_lo, tok_hi) = if is_nt {
        let adj_lo = raw_lo.saturating_sub(sq.orig_offset) / step;
        let adj_hi = (raw_hi.saturating_sub(sq.orig_offset) + step - 1) / step;
        (adj_lo, adj_hi)
    } else {
        (raw_lo, raw_hi)
    };

    let mut min_col = usize::MAX;
    let mut max_col = 0usize;
    for blk in &comp.blocks {
        for seg in &blk.segments {
            if seg.seq_id == target_sid {
                let ov_lo = seg.start_pos.max(tok_lo);
                let ov_hi = seg.end_pos.min(tok_hi);
                if ov_lo < ov_hi {
                    let c_lo = blk.col_start + (ov_lo - seg.start_pos);
                    let c_hi = blk.col_start + (ov_hi - seg.start_pos);
                    min_col = min_col.min(c_lo);
                    max_col = max_col.max(c_hi);
                }
            }
        }
    }
    if min_col >= max_col {
        Ok(Some((0, 0)))
    } else {
        Ok(Some((min_col, max_col)))
    }
}

#[inline]
fn translate_codon_str(codon_3nt: &[u8], mito_tga_trp: bool) -> u8 {
    if codon_3nt.len() < 3 {
        return b'-';
    }
    let b_map = |c: u8| -> i8 {
        match c.to_ascii_uppercase() {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' | b'U' => 3,
            _ => -1,
        }
    };
    let b0 = b_map(codon_3nt[0]);
    let b1 = b_map(codon_3nt[1]);
    let b2 = b_map(codon_3nt[2]);
    if b0 < 0 || b1 < 0 || b2 < 0 {
        return if codon_3nt.iter().all(|&x| x == b'-') {
            b'-'
        } else {
            b'X'
        };
    }
    let aa = translate_bases_code(b0, b1, b2, mito_tga_trp);
    if aa == b'*' {
        b'-'
    } else {
        aa
    }
}

fn materialize_columns(
    cols: &[ColumnDescriptor],
    col_indices: &[usize],
    admitted_seqs: &[&SquintSeq],
    taxon_subset: &[usize],
    step: usize,
    translate_to_aa: bool,
    mito_tga_trp: bool,
    mask_high_pbub: bool,
) -> (Vec<String>, Vec<usize>) {
    let site_factor = if step == 3 && !translate_to_aa { 3 } else { 1 };
    let out_len = col_indices.len() * site_factor;
    let mut out_seqs: Vec<String> = vec![String::with_capacity(out_len); taxon_subset.len()];
    let mut sub_site_to_comp_site: Vec<usize> = Vec::with_capacity(out_len);

    for &ci in col_indices {
        for sf in 0..site_factor {
            sub_site_to_comp_site.push(ci * site_factor + sf);
        }
        let cd = &cols[ci];
        let masked = mask_high_pbub && cd.p_bub >= 0.35;
        for (sub_t, &adm_t) in taxon_subset.iter().enumerate() {
            if masked {
                for _ in 0..site_factor {
                    out_seqs[sub_t].push('-');
                }
                continue;
            }
            if let Some((byte_lo, byte_hi)) = cd.tokens[adm_t] {
                let raw = &admitted_seqs[adm_t].raw_seq.as_bytes()[byte_lo..byte_hi];
                if translate_to_aa && step == 3 {
                    out_seqs[sub_t].push(translate_codon_str(raw, mito_tga_trp) as char);
                } else {
                    for &b in raw {
                        out_seqs[sub_t].push((b as char).to_ascii_uppercase());
                    }
                }
            } else {
                for _ in 0..site_factor {
                    out_seqs[sub_t].push('-');
                }
            }
        }
    }

    (out_seqs, sub_site_to_comp_site)
}

/// Collect the leaf indices (`< n_leaves`) reachable from `start` without crossing `blocked`.
fn collect_side_leaves(
    adj: &BTreeMap<usize, Vec<usize>>,
    start: usize,
    blocked: usize,
    n_leaves: usize,
) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    let mut q = VecDeque::from([start]);
    let mut seen = HashSet::from([blocked, start]);
    while let Some(u) = q.pop_front() {
        if u < n_leaves {
            out.insert(u);
        }
        if let Some(nbs) = adj.get(&u) {
            for &v in nbs {
                if seen.insert(v) {
                    q.push_back(v);
                }
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
enum CladeCompatibility {
    /// Exact cut-edge `(parent_side, clade_root)` in `adj` separates `V \ C` from `C`.
    ExactCutEdge {
        parent_node: usize,
        _clade_node: usize,
    },
    /// Exact union of `>= 2` branches incident to polytomy hub `hub_node` (`deg >= 4`).
    PolytomyHubSubset { hub_node: usize },
    /// Conflicts with at least one certified split in `adj`.
    Incompatible,
}

fn check_clade_compatibility(
    adj: &BTreeMap<usize, Vec<usize>>,
    clade: &BTreeSet<usize>,
    n_leaves: usize,
) -> CladeCompatibility {
    if clade.is_empty() || clade.len() >= n_leaves {
        return CladeCompatibility::Incompatible;
    }

    // 1. Check every directed edge `(u -> v)` in `adj`
    for (&u, nbs) in adj {
        for &v in nbs {
            let side = collect_side_leaves(adj, v, u, n_leaves);
            if &side == clade {
                return CladeCompatibility::ExactCutEdge {
                    parent_node: u,
                    _clade_node: v,
                };
            }
        }
    }

    // 2. Check if `clade` is a union of >= 2 branches around a single polytomy hub `h` (`deg >= 4`)
    for (&h, nbs) in adj {
        if h >= n_leaves && nbs.len() >= 4 {
            let mut union_leaves = BTreeSet::new();
            let mut matched_branches = 0usize;
            let mut clean = true;
            for &nb in nbs {
                let br_leaves = collect_side_leaves(adj, nb, h, n_leaves);
                let intersects = br_leaves.iter().any(|x| clade.contains(x));
                if intersects {
                    if br_leaves.is_subset(clade) {
                        union_leaves.extend(br_leaves);
                        matched_branches += 1;
                    } else {
                        clean = false;
                        break;
                    }
                }
            }
            if clean && matched_branches >= 2 && &union_leaves == clade {
                return CladeCompatibility::PolytomyHubSubset { hub_node: h };
            }
        }
    }

    CladeCompatibility::Incompatible
}

/// Find the smallest cut-edge clade `E` (`clade ⊆ E`, `|E| < n_leaves`) in `adj` containing `clade`,
/// if one exists. Returns `(parent_node, clade_node, E)`.
fn find_enclosing_cut_edge_clade(
    adj: &BTreeMap<usize, Vec<usize>>,
    clade: &BTreeSet<usize>,
    n_leaves: usize,
) -> Option<(usize, usize, BTreeSet<usize>)> {
    let mut best: Option<(usize, usize, BTreeSet<usize>)> = None;
    for (&u, nbs) in adj {
        for &v in nbs {
            let side = collect_side_leaves(adj, v, u, n_leaves);
            if side.len() < n_leaves && clade.is_subset(&side) {
                let take = match &best {
                    None => true,
                    Some((_, _, prev)) => side.len() < prev.len(),
                };
                if take {
                    best = Some((u, v, side));
                }
            }
        }
    }
    best
}

/// Build an unresolved star-hub result when a component has `0` `GlobalFine` columns (`n_global == 0`).
fn build_unresolved_star_result(
    names: &[String],
    n_sites: usize,
    use_protein: bool,
) -> BushwhackerResult {
    let n = names.len();
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut labels: BTreeMap<usize, String> = BTreeMap::new();
    for (i, nm) in names.iter().enumerate() {
        labels.insert(i, nm.clone());
    }
    let mut branches = Vec::new();
    if n == 1 {
        adj.insert(0, Vec::new());
    } else if n == 2 {
        adj.insert(0, vec![1]);
        adj.insert(1, vec![0]);
        branches.push(BranchRecord {
            u: 0,
            v: 1,
            is_internal: false,
            mutation_count: 0.0,
            branch_length: 0.0,
            mdl_gain_nats: 0.0,
            mdl_support: 0.0,
            synapomorphy_sites: Vec::new(),
        });
    } else {
        let hub = n;
        labels.insert(hub, format!("N{hub}"));
        adj.insert(hub, (0..n).collect());
        for i in 0..n {
            adj.insert(i, vec![hub]);
            branches.push(BranchRecord {
                u: hub,
                v: i,
                is_internal: false,
                mutation_count: 0.0,
                branch_length: 0.0,
                mdl_gain_nats: 0.0,
                mdl_support: 0.0,
                synapomorphy_sites: Vec::new(),
            });
        }
    }
    let dummy_engine = BushwhackerEngine::default();
    let newick = if use_protein {
        protein::serialize_protein_newick(&adj, names, &branches, n)
    } else {
        dummy_engine.serialize_newick(&adj, names, &branches, n)
    };
    let alpha_ln = if use_protein {
        20.0_f64.ln()
    } else {
        4.0_f64.ln()
    };
    let l_eff = (n_sites.max(1)) as f64;
    BushwhackerResult {
        names: names.to_vec(),
        n_taxa: n,
        n_sites,
        l_eff,
        newick: newick.clone(),
        binary_newick: newick,
        adjacency: adj,
        node_labels: labels,
        branches,
        shunts: Vec::new(),
        n_internal_branches: 0,
        max_binary_internal_branches: n.saturating_sub(3),
        polytomy_nodes: usize::from(n > 3),
        max_polytomy_degree: if n >= 3 { n } else { 0 },
        raw_uncompressed_nats: (n as f64) * l_eff * alpha_ln,
        star_tree_nats: l_eff * alpha_ln,
        backbone_tree_nats: l_eff * alpha_ln,
        full_graph_nats: l_eff * alpha_ln,
        runtime_sec: 0.0,
        site_weights: vec![1.0; n_sites],
        terminal_loads: vec![0.0; n],
        squint_meta: None,
        search_meta: None,
    }
}

fn remap_branch_and_shunt_sites(res: &mut BushwhackerResult, site_map: &[usize], full_n_sites: usize) {
    for b in &mut res.branches {
        for s in &mut b.synapomorphy_sites {
            if let Some(&mapped) = site_map.get(*s) {
                *s = mapped;
            }
        }
    }
    for sh in &mut res.shunts {
        for s in &mut sh.sites {
            if let Some(&mapped) = site_map.get(*s) {
                *s = mapped;
            }
        }
        if let Some((a, b)) = sh.interval_span {
            if let (Some(&ma), Some(&mb)) = (site_map.get(a), site_map.get(b)) {
                sh.interval_span = Some((ma.min(mb), ma.max(mb)));
            }
        }
    }
    let mut full_weights = vec![1.0_f64; full_n_sites];
    for (sub_i, &w) in res.site_weights.iter().enumerate() {
        if let Some(&comp_i) = site_map.get(sub_i) {
            if comp_i < full_n_sites {
                full_weights[comp_i] = w;
            }
        }
    }
    res.site_weights = full_weights;
    res.n_sites = full_n_sites;
}

/// Induce MDL phylogenetic compression graphs across one or all homology components of a SQUINT archive.
pub fn infer_squint_archive(
    arch: &SquintArchive,
    base_engine: &BushwhackerEngine,
    data_mode: &str,
    starting_newick: Option<&str>,
    filters: &SquintFilterOptions,
) -> Result<SquintArchiveInference, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0_all = std::time::Instant::now();

    let mode_norm = data_mode.trim().to_ascii_lowercase();
    if matches!(mode_norm.as_str(), "binary" | "discrete" | "unordered" | "ordered" | "cna") {
        return Err(format!(
            "Discrete/single-cell flag '{data_mode}' is incompatible with SQUINT sequence archive (mode='{}').",
            arch.mode.as_str()
        ));
    }

    let scale_policy = filters.scale.unwrap_or(SquintScaleMode::All);
    let step = arch.mode.token_step();
    let translate_to_aa = match arch.mode {
        SquintMode::Protein => false,
        SquintMode::Codon => {
            base_engine.translate_coding
                || base_engine.force_protein
                || matches!(
                    mode_norm.as_str(),
                    "protein" | "aa" | "translate" | "codon_translate"
                )
        }
        SquintMode::Dna | SquintMode::Hybrid => {
            if base_engine.translate_coding
                || matches!(mode_norm.as_str(), "translate" | "codon_translate")
            {
                return Err(format!(
                    "--translate requires a 'codon' SQUINT archive, found mode='{}'.",
                    arch.mode.as_str()
                ));
            }
            false
        }
    };
    let use_protein = arch.mode == SquintMode::Protein
        || translate_to_aa
        || base_engine.force_protein
        || matches!(mode_norm.as_str(), "protein" | "aa");

    let alphabet_mode: &'static str = if translate_to_aa {
        "translate"
    } else if use_protein {
        "protein"
    } else {
        "nucleotide"
    };
    let k_states: usize = if use_protein { 20 } else { 4 };

    let mut engine = BushwhackerEngine {
        coding_aware: if arch.mode == SquintMode::Codon && !use_protein {
            base_engine.coding_aware
        } else {
            false
        },
        detect_shunts: base_engine.detect_shunts,
        min_shunt_sites: base_engine.min_shunt_sites.max(1),
        force_protein: use_protein,
        translate_coding: false, // SQUINT codons are already translated cleanly per-block if requested
        discrete_mode: None,
        no_mult_pen: base_engine.no_mult_pen,
        empirical_alpha: base_engine.empirical_alpha,
        mito_tga_trp: arch.mito_tga_trp,
        window_spr: base_engine.window_spr,
        starts: base_engine.starts,
        auto_starts: base_engine.auto_starts,
        seed: base_engine.seed,
        early_stop: base_engine.early_stop,
        fast_mode: base_engine.fast_mode,
    };
    let _ = &mut engine;

    let seq_by_id: HashMap<usize, &SquintSeq> = arch.seqs.iter().map(|s| (s.seq_id, s)).collect();
    let taxa_filter_set: Option<HashSet<&str>> = filters
        .taxa
        .as_ref()
        .map(|v| v.iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect());

    if let Some(req_cid) = filters.component {
        if !arch.components.iter().any(|c| c.comp_id == req_cid) {
            let valid_ids: Vec<String> =
                arch.components.iter().map(|c| c.comp_id.to_string()).collect();
            return Err(format!(
                "Requested --component {req_cid} not found in SQUINT archive (available: [{}]).",
                valid_ids.join(", ")
            ));
        }
    }

    let start_opt: Option<(&str, bool)> = starting_newick
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| (s, false));

    let run_engine_on = |names: &[String],
                         seqs: &[String],
                         st_nwk: Option<(&str, bool)>|
     -> Result<BushwhackerResult, String> {
        if use_protein {
            protein::infer_protein_mdl(&engine, names, seqs, st_nwk)
        } else if let Some((nwk, exp)) = st_nwk {
            engine.infer_with_starting_newick(names, seqs, nwk, exp)
        } else {
            engine.infer(names, seqs)
        }
    };

    let mut runs: Vec<SquintComponentRun> = Vec::new();
    let mut skipped: Vec<SkippedComponentInfo> = Vec::new();

    for comp in &arch.components {
        if let Some(req_cid) = filters.component {
            if comp.comp_id != req_cid {
                continue;
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        let t0_comp = std::time::Instant::now();

        // 1. Filter admitted sequences in this component (`--taxa`)
        let mut comp_seqs: Vec<&SquintSeq> = comp
            .seq_ids
            .iter()
            .filter_map(|sid| seq_by_id.get(sid).copied())
            .collect();
        comp_seqs.sort_by_key(|s| s.local_seq_idx);

        if let Some(ref keep_names) = taxa_filter_set {
            comp_seqs.retain(|s| keep_names.contains(s.name.as_str()));
        }

        let n = comp_seqs.len();
        if n == 0 {
            skipped.push(SkippedComponentInfo {
                comp_id: comp.comp_id,
                n_taxa_after_filter: 0,
                reason: "Zero sequences matched --taxa filter".to_string(),
            });
            continue;
        }

        let sid_to_adm: HashMap<usize, usize> = comp_seqs
            .iter()
            .enumerate()
            .map(|(adm_i, sq)| (sq.seq_id, adm_i))
            .collect();
        let local_to_adm: HashMap<usize, usize> = comp_seqs
            .iter()
            .enumerate()
            .map(|(adm_i, sq)| (sq.local_seq_idx, adm_i))
            .collect();
        let names: Vec<String> = comp_seqs.iter().map(|s| s.name.clone()).collect();

        // 2. Resolve optional `--region` column window
        let col_window = if let Some(ref reg) = filters.region {
            resolve_region_window(reg, comp, &seq_by_id, step)?
        } else {
            None
        };
        if let Some((w_lo, w_hi)) = col_window {
            if w_lo >= w_hi {
                skipped.push(SkippedComponentInfo {
                    comp_id: comp.comp_id,
                    n_taxa_after_filter: n,
                    reason: format!("Zero columns overlapped --region '{}'", filters.region.as_deref().unwrap_or("")),
                });
                continue;
            }
        }

        // 3. Build active column table (`ColumnDescriptor`) across blocks in window
        let mut cols: Vec<ColumnDescriptor> = Vec::new();
        let mut n_global_cols = 0usize;
        let mut n_clade_cols = 0usize;
        let mut n_priv_cols = 0usize;
        let mut bubble_shielded_columns = 0usize;
        let mut landmarks: Vec<SquintLandmark> = Vec::new();
        let site_factor = if step == 3 && !translate_to_aa { 3 } else { 1 };

        for blk in &comp.blocks {
            if scale_policy == SquintScaleMode::GlobalCore && blk.scale != HomologyScale::GlobalFine {
                continue;
            }
            let blk_end = blk.col_start + blk.col_len;
            let (ov_lo, ov_hi) = match col_window {
                Some((w_lo, w_hi)) => (blk.col_start.max(w_lo), blk_end.min(w_hi)),
                None => (blk.col_start, blk_end),
            };
            if ov_lo >= ov_hi {
                continue;
            }

            // Active admitted taxa in this block
            let mut active_adm_count = 0usize;
            for seg in &blk.segments {
                if sid_to_adm.contains_key(&seg.seq_id) {
                    active_adm_count += 1;
                }
            }
            if active_adm_count == 0 {
                continue;
            }

            let lm_start_site = cols.len() * site_factor + 1;
            let mut sum_pf = 0.0;
            let mut sum_pb = 0.0;
            let slice_len = ov_hi - ov_lo;

            for c_abs in ov_lo..ov_hi {
                let off = c_abs - blk.col_start;
                let pf = blk.fine_posteriors.get(off).copied().unwrap_or(1.0);
                let pb = blk.bubble_posteriors.get(off).copied().unwrap_or(0.0);
                sum_pf += pf;
                sum_pb += pb;
                if blk.scale == HomologyScale::GlobalFine && pb >= 0.35 {
                    bubble_shielded_columns += 1;
                }

                // Reclassify effective scale after `--taxa` slicing: if a CladeLocalFine block now
                // covers all `n` admitted taxa, it acts as a full-cohort core block on this slice.
                let eff_scale = if active_adm_count == n && n >= 2 && blk.scale == HomologyScale::CladeLocalFine {
                    HomologyScale::GlobalFine
                } else if active_adm_count <= 1 {
                    HomologyScale::LineagePrivate
                } else {
                    blk.scale
                };
                match eff_scale {
                    HomologyScale::GlobalFine => n_global_cols += 1,
                    HomologyScale::CladeLocalFine => n_clade_cols += 1,
                    HomologyScale::LineagePrivate => n_priv_cols += 1,
                }

                let mut tokens = vec![None; n];
                for seg in &blk.segments {
                    if let Some(&adm_i) = sid_to_adm.get(&seg.seq_id) {
                        let tok_pos = seg.start_pos + off;
                        let byte_lo = tok_pos * step;
                        let byte_hi = byte_lo + step;
                        tokens[adm_i] = Some((byte_lo, byte_hi));
                    }
                }
                cols.push(ColumnDescriptor {
                    _comp_col: c_abs,
                    block_id: blk.block_id,
                    scale: eff_scale,
                    p_fine: pf,
                    p_bub: pb,
                    tokens,
                });
            }

            let lm_end_site = cols.len() * site_factor;
            landmarks.push(SquintLandmark {
                start_site: lm_start_site,
                end_site: lm_end_site,
                scale: blk.scale.as_str().to_string(),
                label: format!("B{} ({})", blk.block_id, blk.scale.as_str()),
                mean_p_fine: sum_pf / (slice_len as f64),
                mean_p_bub: sum_pb / (slice_len as f64),
                active_taxa: active_adm_count,
            });
        }

        if cols.is_empty() {
            skipped.push(SkippedComponentInfo {
                comp_id: comp.comp_id,
                n_taxa_after_filter: n,
                reason: "Zero active homology columns after filtering".to_string(),
            });
            continue;
        }

        let all_taxa_idx: Vec<usize> = (0..n).collect();
        let all_col_idx: Vec<usize> = (0..cols.len()).collect();
        let (full_seqs, _) = materialize_columns(
            &cols,
            &all_col_idx,
            &comp_seqs,
            &all_taxa_idx,
            step,
            translate_to_aa,
            arch.mito_tga_trp,
            false,
        );
        let full_n_sites = full_seqs[0].len();

        // 4. Stage A: Strictly Non-Circular `GlobalFine` Backbone Induction
        let mut global_col_indices: Vec<usize> = cols
            .iter()
            .enumerate()
            .filter(|(_, cd)| cd.scale == HomologyScale::GlobalFine && cd.p_fine >= 0.25)
            .map(|(i, _)| i)
            .collect();
        if global_col_indices.is_empty() {
            global_col_indices = cols
                .iter()
                .enumerate()
                .filter(|(_, cd)| cd.scale == HomologyScale::GlobalFine)
                .map(|(i, _)| i)
                .collect();
        }

        let mut res = if global_col_indices.is_empty() {
            if let Some((nwk, exp)) = start_opt {
                run_engine_on(&names, &full_seqs, Some((nwk, exp)))?
            } else {
                build_unresolved_star_result(&names, full_n_sites, use_protein)
            }
        } else {
            let (glob_seqs, glob_site_map) = materialize_columns(
                &cols,
                &global_col_indices,
                &comp_seqs,
                &all_taxa_idx,
                step,
                translate_to_aa,
                arch.mito_tga_trp,
                false,
            );
            let mut stage_a = run_engine_on(&names, &glob_seqs, start_opt)?;

            // Boundary shunt shielding: if any shunt hits a high-`p_bub` (`>= 0.35`) loop-boundary
            // column, re-evaluate shunts on the Stage A backbone with `p_bub >= 0.35` masked to `-`.
            if engine.detect_shunts && !stage_a.shunts.is_empty() {
                let hits_frayed_boundary = stage_a.shunts.iter().any(|sh| {
                    sh.sites.iter().any(|&s| {
                        glob_site_map
                            .get(s)
                            .and_then(|&comp_s| cols.get(comp_s / site_factor))
                            .map(|cd| cd.p_bub >= 0.35)
                            .unwrap_or(false)
                    })
                });
                if hits_frayed_boundary {
                    let non_shielded_count = global_col_indices
                        .iter()
                        .filter(|&&ci| cols[ci].p_bub < 0.35)
                        .count();
                    if non_shielded_count >= engine.min_shunt_sites {
                        let (shielded_seqs, _) = materialize_columns(
                            &cols,
                            &global_col_indices,
                            &comp_seqs,
                            &all_taxa_idx,
                            step,
                            translate_to_aa,
                            arch.mito_tga_trp,
                            true,
                        );
                        if let Ok(shielded_res) =
                            run_engine_on(&names, &shielded_seqs, Some((&stage_a.newick, false)))
                        {
                            stage_a.shunts = shielded_res.shunts;
                            let shunt_gain_total: f64 =
                                stage_a.shunts.iter().map(|s| s.net_mdl_gain_nats).sum();
                            let alpha_ln = (k_states as f64).ln();
                            stage_a.full_graph_nats = (stage_a.l_eff * alpha_ln)
                                .max(stage_a.backbone_tree_nats - shunt_gain_total);
                        }
                    } else {
                        stage_a.shunts.clear();
                        stage_a.full_graph_nats = stage_a.backbone_tree_nats;
                    }
                }
            }

            remap_branch_and_shunt_sites(&mut stage_a, &glob_site_map, full_n_sites);
            stage_a
        };

        // 5. Stage B: Compatibility-Checked `CladeLocalFine` Polytomy-Hub & Shunt Refinement
        let mut clade_refinements: Vec<CladeRefinementRecord> = Vec::new();
        if scale_policy == SquintScaleMode::All && start_opt.is_none() && n >= 4 && n_clade_cols > 0
        {
            // Group `CladeLocalFine` columns by block and compute active admitted taxon sets
            let mut clade_blocks_map: BTreeMap<usize, (BTreeSet<usize>, Vec<usize>)> =
                BTreeMap::new();
            for (ci, cd) in cols.iter().enumerate() {
                if cd.scale == HomologyScale::CladeLocalFine {
                    let entry = clade_blocks_map
                        .entry(cd.block_id)
                        .or_insert_with(|| (BTreeSet::new(), Vec::new()));
                    for (t_i, tok) in cd.tokens.iter().enumerate() {
                        if tok.is_some() {
                            entry.0.insert(t_i);
                        }
                    }
                    entry.1.push(ci);
                }
            }

            // Partition blocks into incompatible vs compatible, and group compatible blocks by
            // their enclosing certified cut-edge clade `(parent_node, clade_node, E)` in Stage A's `adj`.
            let stage_a_adj = res.adjacency.clone();
            let mut enclosing_groups: BTreeMap<
                BTreeSet<usize>,
                (usize, Vec<usize>, Vec<usize>),
            > = BTreeMap::new();

            for (bid, (blk_taxa, blk_cols)) in clade_blocks_map {
                if blk_taxa.len() < 3 {
                    clade_refinements.push(CladeRefinementRecord {
                        block_ids: vec![bid],
                        n_clade_taxa: blk_taxa.len(),
                        clade_columns: blk_cols.len(),
                        status: "fewer_than_3_taxa".to_string(),
                        resolved_splits_added: 0,
                        shunts_added: 0,
                    });
                    continue;
                }
                match check_clade_compatibility(&stage_a_adj, &blk_taxa, n) {
                    CladeCompatibility::Incompatible => {
                        clade_refinements.push(CladeRefinementRecord {
                            block_ids: vec![bid],
                            n_clade_taxa: blk_taxa.len(),
                            clade_columns: blk_cols.len(),
                            status: "incompatible_with_backbone".to_string(),
                            resolved_splits_added: 0,
                            shunts_added: 0,
                        });
                    }
                    CladeCompatibility::ExactCutEdge { parent_node, .. } => {
                        let entry = enclosing_groups
                            .entry(blk_taxa.clone())
                            .or_insert_with(|| (parent_node, Vec::new(), Vec::new()));
                        entry.1.push(bid);
                        entry.2.extend(blk_cols);
                    }
                    CladeCompatibility::PolytomyHubSubset { .. } => {
                        if let Some((p_node, _, enc_clade)) =
                            find_enclosing_cut_edge_clade(&stage_a_adj, &blk_taxa, n)
                        {
                            let entry = enclosing_groups
                                .entry(enc_clade)
                                .or_insert_with(|| (p_node, Vec::new(), Vec::new()));
                            entry.1.push(bid);
                            entry.2.extend(blk_cols);
                        } else {
                            // Unanchored root polytomy (no outgroup cut-edge from GlobalFine):
                            // record honestly without risking paraphyletic root placement.
                            clade_refinements.push(CladeRefinementRecord {
                                block_ids: vec![bid],
                                n_clade_taxa: blk_taxa.len(),
                                clade_columns: blk_cols.len(),
                                status: "unanchored_basal_polytomy".to_string(),
                                resolved_splits_added: 0,
                                shunts_added: 0,
                            });
                        }
                    }
                }
            }

            // Process enclosing certified clades (largest to smallest so parent hubs refine cleanly)
            let mut ordered_groups: Vec<(BTreeSet<usize>, usize, Vec<usize>, Vec<usize>)> =
                enclosing_groups
                    .into_iter()
                    .map(|(c, (p, bids, ccols))| (c, p, bids, ccols))
                    .collect();
            ordered_groups.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.2.cmp(&b.2)));

            let mut any_graph_updated = false;
            for (clade_set, parent_hint, mut group_bids, _) in ordered_groups {
                group_bids.sort_unstable();
                group_bids.dedup();

                // Pick 1 nearest outgroup witness `o_star` outside `clade_set` (minimum terminal load)
                let outgroup_opt = (0..n)
                    .filter(|t| !clade_set.contains(t))
                    .min_by(|&a, &b| {
                        let la = res.terminal_loads.get(a).copied().unwrap_or(0.0);
                        let lb = res.terminal_loads.get(b).copied().unwrap_or(0.0);
                        la.partial_cmp(&lb).unwrap_or(std::cmp::Ordering::Equal)
                    });
                let _ = parent_hint;

                let mut sub_taxa: Vec<usize> = clade_set.iter().copied().collect();
                let outgroup_sub_idx = outgroup_opt.map(|og| {
                    let idx = sub_taxa.len();
                    sub_taxa.push(og);
                    idx
                });
                let sub_names: Vec<String> = sub_taxa.iter().map(|&t| names[t].clone()).collect();

                // Combine GlobalFine columns + all compatible CladeLocalFine columns whose active
                // taxa lie inside `clade_set`
                let mut sub_col_indices: Vec<usize> = Vec::new();
                let mut clade_only_col_set: HashSet<usize> = HashSet::new();
                for (ci, cd) in cols.iter().enumerate() {
                    if cd.scale == HomologyScale::GlobalFine && cd.p_fine >= 0.25 {
                        sub_col_indices.push(ci);
                    } else if cd.scale == HomologyScale::CladeLocalFine {
                        let subset_ok = cd
                            .tokens
                            .iter()
                            .enumerate()
                            .all(|(t_i, tok)| tok.is_none() || clade_set.contains(&t_i));
                        let active_in_c = cd
                            .tokens
                            .iter()
                            .enumerate()
                            .filter(|(t_i, tok)| tok.is_some() && clade_set.contains(t_i))
                            .count();
                        if subset_ok && active_in_c >= 3 && cd.p_fine >= 0.25 {
                            sub_col_indices.push(ci);
                            clade_only_col_set.insert(ci);
                        }
                    }
                }

                if clade_only_col_set.is_empty() {
                    clade_refinements.push(CladeRefinementRecord {
                        block_ids: group_bids,
                        n_clade_taxa: clade_set.len(),
                        clade_columns: 0,
                        status: "below_posterior_threshold".to_string(),
                        resolved_splits_added: 0,
                        shunts_added: 0,
                    });
                    continue;
                }

                let (sub_seqs, sub_site_map) = materialize_columns(
                    &cols,
                    &sub_col_indices,
                    &comp_seqs,
                    &sub_taxa,
                    step,
                    translate_to_aa,
                    arch.mito_tga_trp,
                    false,
                );

                let Ok(mut sub_res) = run_engine_on(&sub_names, &sub_seqs, None) else {
                    clade_refinements.push(CladeRefinementRecord {
                        block_ids: group_bids,
                        n_clade_taxa: clade_set.len(),
                        clade_columns: clade_only_col_set.len(),
                        status: "sub_inference_skipped".to_string(),
                        resolved_splits_added: 0,
                        shunts_added: 0,
                    });
                    continue;
                };

                // Shield high-`p_bub` columns on sub-clade shunts as well
                if engine.detect_shunts && !sub_res.shunts.is_empty() {
                    let hits_fray = sub_res.shunts.iter().any(|sh| {
                        sh.sites.iter().any(|&s| {
                            sub_site_map
                                .get(s)
                                .and_then(|&cs| cols.get(cs / site_factor))
                                .map(|cd| cd.p_bub >= 0.35)
                                .unwrap_or(false)
                        })
                    });
                    if hits_fray {
                        let (sh_seqs, _) = materialize_columns(
                            &cols,
                            &sub_col_indices,
                            &comp_seqs,
                            &sub_taxa,
                            step,
                            translate_to_aa,
                            arch.mito_tga_trp,
                            true,
                        );
                        if let Ok(sh_res) =
                            run_engine_on(&sub_names, &sh_seqs, Some((&sub_res.newick, false)))
                        {
                            sub_res.shunts = sh_res.shunts;
                        }
                    }
                }

                let mut splits_added = 0usize;
                let mut shunts_added = 0usize;

                // Try grafting certified internal branches of `sub_res` into unresolved polytomy hubs of `res.adjacency`
                let sub_n = sub_taxa.len();
                for b_sub in &sub_res.branches {
                    if !b_sub.is_internal || b_sub.mdl_gain_nats <= 0.0 {
                        continue;
                    }
                    let side_v = collect_side_leaves(&sub_res.adjacency, b_sub.v, b_sub.u, sub_n);
                    let side_u = collect_side_leaves(&sub_res.adjacency, b_sub.u, b_sub.v, sub_n);
                    let crown_sub_leaves = match outgroup_sub_idx {
                        Some(og_i) if side_v.contains(&og_i) => &side_u,
                        Some(og_i) if side_u.contains(&og_i) => &side_v,
                        _ => {
                            if side_v.len() <= side_u.len() {
                                &side_v
                            } else {
                                &side_u
                            }
                        }
                    };
                    if crown_sub_leaves.len() < 2 || crown_sub_leaves.len() >= clade_set.len() {
                        continue;
                    }
                    let global_split_leaves: BTreeSet<usize> =
                        crown_sub_leaves.iter().map(|&si| sub_taxa[si]).collect();

                    // Check if `global_split_leaves` refines a polytomy hub `h` in `res.adjacency`
                    if let CladeCompatibility::PolytomyHubSubset { hub_node: h } =
                        check_clade_compatibility(&res.adjacency, &global_split_leaves, n)
                    {
                        let hub_nbs = res.adjacency[&h].clone();
                        let mut move_nbs = Vec::new();
                        let mut stay_nbs = Vec::new();
                        for nb in hub_nbs {
                            let br_l = collect_side_leaves(&res.adjacency, nb, h, n);
                            if br_l.is_subset(&global_split_leaves) {
                                move_nbs.push(nb);
                            } else {
                                stay_nbs.push(nb);
                            }
                        }
                        if move_nbs.len() >= 2 && stay_nbs.len() >= 2 {
                            let sub_deg_u = sub_res.adjacency[&b_sub.u].len().saturating_sub(1);
                            let sub_deg_v = sub_res.adjacency[&b_sub.v].len().saturating_sub(1);
                            let sub_topo_cost = split_topology_cost_nats(sub_deg_u, sub_deg_v);
                            let glob_topo_cost =
                                split_topology_cost_nats(move_nbs.len(), stay_nbs.len());
                            let adjusted_gain =
                                b_sub.mdl_gain_nats + sub_topo_cost - glob_topo_cost;
                            if adjusted_gain > 0.0 {
                                let new_node =
                                    res.adjacency.keys().copied().max().unwrap_or(n) + 1;
                                res.node_labels.insert(new_node, format!("N{new_node}"));

                                // Rewire `move_nbs` from `h` onto `new_node` and connect `(h, new_node)`
                                stay_nbs.push(new_node);
                                stay_nbs.sort_unstable();
                                res.adjacency.insert(h, stay_nbs);

                                let mut new_nbs = move_nbs.clone();
                                new_nbs.push(h);
                                new_nbs.sort_unstable();
                                res.adjacency.insert(new_node, new_nbs);

                                for &mv in &move_nbs {
                                    if let Some(mv_list) = res.adjacency.get_mut(&mv) {
                                        for x in mv_list.iter_mut() {
                                            if *x == h {
                                                *x = new_node;
                                            }
                                        }
                                        mv_list.sort_unstable();
                                    }
                                    for br in &mut res.branches {
                                        if br.u == h && br.v == mv {
                                            br.u = new_node;
                                        } else if br.v == h && br.u == mv {
                                            br.v = new_node;
                                        }
                                    }
                                }

                                let mapped_syn: Vec<usize> = b_sub
                                    .synapomorphy_sites
                                    .iter()
                                    .filter_map(|&s| sub_site_map.get(s).copied())
                                    .collect();
                                let mdl_support = 1.0 / (1.0 + (-adjusted_gain).exp());
                                res.branches.push(BranchRecord {
                                    u: h,
                                    v: new_node,
                                    is_internal: true,
                                    mutation_count: b_sub.mutation_count,
                                    branch_length: b_sub.branch_length,
                                    mdl_gain_nats: adjusted_gain,
                                    mdl_support,
                                    synapomorphy_sites: mapped_syn,
                                });
                                res.backbone_tree_nats =
                                    (res.backbone_tree_nats - adjusted_gain).max(0.0);
                                splits_added += 1;
                                any_graph_updated = true;
                            }
                        }
                    }
                }

                // Map certified within-clade shunts involving `CladeLocalFine` sites onto global `res`
                let n_global_vertices = res.adjacency.len().max(n + 1);
                let global_ep_cost = 2.0 * (n_global_vertices as f64).ln();

                let map_sub_node_to_global =
                    |sub_u: usize,
                     sub_adj: &BTreeMap<usize, Vec<usize>>,
                     glob_adj: &BTreeMap<usize, Vec<usize>>|
                     -> Option<usize> {
                        if sub_u < sub_n {
                            if Some(sub_u) == outgroup_sub_idx {
                                return None;
                            }
                            return Some(sub_taxa[sub_u]);
                        }
                        let og_i = outgroup_sub_idx?;
                        // Find neighbor of `sub_u` pointing toward `og_i`
                        let nbs = sub_adj.get(&sub_u)?;
                        let mut toward_og = None;
                        for &nb in nbs {
                            let lset = collect_side_leaves(sub_adj, nb, sub_u, sub_n);
                            if lset.contains(&og_i) {
                                toward_og = Some(nb);
                                break;
                            }
                        }
                        let p_nb = toward_og?;
                        let sub_clade_l = collect_side_leaves(sub_adj, sub_u, p_nb, sub_n);
                        let target_glob: BTreeSet<usize> =
                            sub_clade_l.into_iter().map(|si| sub_taxa[si]).collect();
                        for (&gu, gnbs) in glob_adj {
                            if gu >= n {
                                for &gnb in gnbs {
                                    let gl = collect_side_leaves(glob_adj, gu, gnb, n);
                                    if gl == target_glob {
                                        return Some(gu);
                                    }
                                }
                            }
                        }
                        None
                    };

                for sh in &sub_res.shunts {
                    let touches_clade_col = sh.sites.iter().any(|&s| {
                        sub_site_map
                            .get(s)
                            .map(|&cs| clade_only_col_set.contains(&(cs / site_factor)))
                            .unwrap_or(false)
                    });
                    if !touches_clade_col {
                        continue;
                    }
                    let ( Some(gu), Some(gv) ) = (
                        map_sub_node_to_global(sh.node_u, &sub_res.adjacency, &res.adjacency),
                        map_sub_node_to_global(sh.node_v, &sub_res.adjacency, &res.adjacency),
                    ) else {
                        continue;
                    };
                    if gu == gv {
                        continue;
                    }
                    let pair_key = (gu.min(gv), gu.max(gv));
                    if res
                        .shunts
                        .iter()
                        .any(|ex| (ex.node_u.min(ex.node_v), ex.node_u.max(ex.node_v)) == pair_key)
                    {
                        continue;
                    }

                    let ep_delta = (global_ep_cost - sh.endpoint_cost_nats).max(0.0);
                    let adj_net_gain = sh.net_mdl_gain_nats - ep_delta;
                    if adj_net_gain <= 0.0 {
                        continue;
                    }
                    let mapped_sites: Vec<usize> = sh
                        .sites
                        .iter()
                        .filter_map(|&s| sub_site_map.get(s).copied())
                        .collect();
                    let mapped_span = sh.interval_span.and_then(|(a, b)| {
                        let ma = *sub_site_map.get(a)?;
                        let mb = *sub_site_map.get(b)?;
                        Some((ma.min(mb), ma.max(mb)))
                    });
                    let label_u = res
                        .node_labels
                        .get(&gu)
                        .cloned()
                        .unwrap_or_else(|| format!("N{gu}"));
                    let label_v = res
                        .node_labels
                        .get(&gv)
                        .cloned()
                        .unwrap_or_else(|| format!("N{gv}"));
                    let post = 1.0 / (1.0 + (-adj_net_gain).exp());
                    res.shunts.push(ShuntEdge {
                        node_u: gu,
                        node_v: gv,
                        label_u,
                        label_v,
                        mode: sh.mode.clone(),
                        sites: mapped_sites,
                        interval_span: mapped_span,
                        shared_mutations: sh.shared_mutations,
                        data_savings_nats: sh.data_savings_nats,
                        mask_cost_nats: sh.mask_cost_nats,
                        endpoint_cost_nats: sh.endpoint_cost_nats + ep_delta,
                        net_mdl_gain_nats: adj_net_gain,
                        posterior_prob: post,
                    });
                    shunts_added += 1;
                    any_graph_updated = true;
                }

                let status = if splits_added > 0 || shunts_added > 0 {
                    "refined"
                } else {
                    "compatible_no_additional_splits"
                };
                clade_refinements.push(CladeRefinementRecord {
                    block_ids: group_bids,
                    n_clade_taxa: clade_set.len(),
                    clade_columns: clade_only_col_set.len(),
                    status: status.to_string(),
                    resolved_splits_added: splits_added,
                    shunts_added,
                });
            }

            if any_graph_updated {
                res.shunts.sort_by(|a, b| {
                    b.net_mdl_gain_nats
                        .partial_cmp(&a.net_mdl_gain_nats)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut poly_degs = Vec::new();
                for (&u, nbs) in &res.adjacency {
                    if u >= n && nbs.len() > 3 {
                        poly_degs.push(nbs.len());
                    }
                }
                res.n_internal_branches = res.branches.iter().filter(|b| b.is_internal).count();
                res.polytomy_nodes = poly_degs.len();
                res.max_polytomy_degree = poly_degs.into_iter().max().unwrap_or(3);
                res.newick = if use_protein {
                    protein::serialize_protein_newick(&res.adjacency, &names, &res.branches, n)
                } else {
                    engine.serialize_newick(&res.adjacency, &names, &res.branches, n)
                };
                let shunt_gain_total: f64 = res.shunts.iter().map(|s| s.net_mdl_gain_nats).sum();
                let alpha_ln = (k_states as f64).ln();
                res.full_graph_nats =
                    (res.l_eff * alpha_ln).max(res.backbone_tree_nats - shunt_gain_total);
            }
        }

        // 6. Stage C: `HorizonBubble` Polytomy Diagnostics (`data_starved` vs `horizon_saturated`)
        let mut polytomy_diagnostics: Vec<PolytomyHubDiagnostic> = Vec::new();
        let bubble_sides: Vec<(BTreeSet<usize>, BTreeSet<usize>, &SquintHorizonBubble)> = comp
            .horizon_bubbles
            .iter()
            .map(|hb| {
                let l_adm: BTreeSet<usize> = hb
                    .left_intervals
                    .iter()
                    .filter_map(|&(loc_i, _, _)| local_to_adm.get(&loc_i).copied())
                    .collect();
                let r_adm: BTreeSet<usize> = hb
                    .right_intervals
                    .iter()
                    .filter_map(|&(loc_i, _, _)| local_to_adm.get(&loc_i).copied())
                    .collect();
                (l_adm, r_adm, hb)
            })
            .filter(|(l_s, r_s, _)| !l_s.is_empty() && !r_s.is_empty())
            .collect();

        for (&u, nbs) in &res.adjacency {
            if u >= n && nbs.len() >= 4 {
                let branch_sets: Vec<BTreeSet<usize>> = nbs
                    .iter()
                    .map(|&nb| collect_side_leaves(&res.adjacency, nb, u, n))
                    .collect();
                let mut spanning_count = 0usize;
                let mut span_tokens = 0usize;
                let mut classes: BTreeSet<String> = BTreeSet::new();

                for (l_adm, r_adm, hb) in &bubble_sides {
                    let l_branches: BTreeSet<usize> = branch_sets
                        .iter()
                        .enumerate()
                        .filter(|(_, bs)| bs.iter().any(|x| l_adm.contains(x)))
                        .map(|(bi, _)| bi)
                        .collect();
                    let r_branches: BTreeSet<usize> = branch_sets
                        .iter()
                        .enumerate()
                        .filter(|(_, bs)| bs.iter().any(|x| r_adm.contains(x)))
                        .map(|(bi, _)| bi)
                        .collect();
                    // Spans hub `u` iff `l_adm ∪ r_adm` touches >= 2 distinct incident branches of `u`
                    // AND is not strictly contained inside a single resolved child branch of `u`!
                    let mut all_touched = l_branches.clone();
                    all_touched.extend(r_branches.iter().copied());
                    let cross_branch = all_touched.len() >= 2
                        && l_branches
                            .iter()
                            .any(|lb| r_branches.iter().any(|rb| lb != rb));
                    if cross_branch {
                        spanning_count += 1;
                        span_tokens += hb.left_col_span.max(hb.right_col_span);
                        if let Some(ref cls) = hb.dominant_biophys_class {
                            classes.insert(cls.clone());
                        }
                    }
                }

                let classification = if spanning_count > 0 {
                    "horizon_saturated"
                } else {
                    "data_starved"
                };
                let hub_label = res
                    .node_labels
                    .get(&u)
                    .cloned()
                    .unwrap_or_else(|| format!("N{u}"));
                polytomy_diagnostics.push(PolytomyHubDiagnostic {
                    hub_node: u,
                    hub_label,
                    degree: nbs.len(),
                    classification: classification.to_string(),
                    spanning_bubbles: spanning_count,
                    bubble_token_span: span_tokens,
                    dominant_biophys_classes: classes.into_iter().collect(),
                });
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            res.runtime_sec = t0_comp.elapsed().as_secs_f64();
        }

        let admitted_name_set: HashSet<&str> = names.iter().map(|s| s.as_str()).collect();
        let comp_fs: Vec<SquintFrameshift> = comp
            .frameshifts_repaired
            .iter()
            .filter(|fs| admitted_name_set.contains(fs.seq_id.as_str()))
            .cloned()
            .collect();

        res.squint_meta = Some(SquintResultMeta {
            format_version: arch.format_version,
            squint_mode: arch.mode.as_str().to_string(),
            mito_tga_trp: arch.mito_tga_trp,
            scale_policy: scale_policy.as_str().to_string(),
            comp_id: comp.comp_id,
            total_components: arch.components.len(),
            n_global_cols,
            n_clade_local_cols: n_clade_cols,
            n_lineage_private_cols: n_priv_cols,
            mean_core_posterior: comp.mean_core_posterior,
            squint_net_cohort_gain_nats: arch.net_cohort_gain_nats,
            frameshifts_repaired: comp_fs,
            horizon_bubbles_total: comp.horizon_bubbles.len(),
            bubble_shielded_columns,
            clade_refinements,
            polytomy_diagnostics,
            landmarks,
            available_components: Vec::new(),
        });

        runs.push(SquintComponentRun {
            comp_id: comp.comp_id,
            names,
            materialized_seqs: full_seqs,
            alphabet_mode,
            k_states,
            result: res,
        });
    }

    if runs.is_empty() {
        return Err(
            "No valid SQUINT homology components remained after applying component/taxa/region filters."
                .to_string(),
        );
    }

    // Populate `available_components` summary across all produced runs so UI / JSON consumers see full K-component roster
    let briefs: Vec<SquintComponentBrief> = runs
        .iter()
        .map(|r| {
            let sm = r.result.squint_meta.as_ref();
            SquintComponentBrief {
                comp_id: r.comp_id,
                n_taxa: r.result.n_taxa,
                n_sites: r.result.n_sites,
                n_global_cols: sm.map(|m| m.n_global_cols).unwrap_or(0),
                n_clade_local_cols: sm.map(|m| m.n_clade_local_cols).unwrap_or(0),
                n_lineage_private_cols: sm.map(|m| m.n_lineage_private_cols).unwrap_or(0),
                resolved_internal_splits: r.result.n_internal_branches,
                max_binary_splits: r.result.max_binary_internal_branches,
                shunts_detected: r.result.shunts.len(),
            }
        })
        .collect();
    for r in &mut runs {
        if let Some(ref mut sm) = r.result.squint_meta {
            sm.available_components = briefs.clone();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let _ = t0_all;

    Ok(SquintArchiveInference {
        format_version: arch.format_version,
        mode: arch.mode,
        mito_tga_trp: arch.mito_tga_trp,
        total_components: arch.components.len(),
        runs,
        skipped,
    })
}

/// Materialize sequences `(names, seqs)` for a specific component (defaulting to component 0 or the
/// component matching `res.names`) so `.bwz` compression works seamlessly on `.hnex` inputs.
pub fn materialize_hnex_for_bwz(
    hnex_text: &str,
    target_names: &[String],
    use_protein_or_translate: Option<bool>,
) -> Result<(Vec<String>, Vec<String>), String> {
    let arch = read_hnex_str(hnex_text)?;
    let seq_by_id: HashMap<usize, &SquintSeq> = arch.seqs.iter().map(|s| (s.seq_id, s)).collect();
    let target_set: HashSet<&str> = target_names.iter().map(|s| s.as_str()).collect();

    // Pick the component containing `target_names` (or component 0 if empty)
    let comp = arch
        .components
        .iter()
        .find(|c| {
            let c_names: HashSet<&str> = c
                .seq_ids
                .iter()
                .filter_map(|sid| seq_by_id.get(sid).map(|sq| sq.name.as_str()))
                .collect();
            !target_set.is_empty() && target_set.is_subset(&c_names)
        })
        .or_else(|| arch.components.first())
        .ok_or_else(|| "Empty SQUINT .hnex archive (0 components).".to_string())?;

    let mut name_to_seq: HashMap<&str, &SquintSeq> = HashMap::new();
    for &sid in &comp.seq_ids {
        if let Some(&sq) = seq_by_id.get(&sid) {
            name_to_seq.insert(sq.name.as_str(), sq);
        }
    }

    let ordered_seqs: Vec<&SquintSeq> = if !target_names.is_empty()
        && target_names
            .iter()
            .all(|nm| name_to_seq.contains_key(nm.as_str()))
    {
        target_names
            .iter()
            .map(|nm| name_to_seq[nm.as_str()])
            .collect()
    } else {
        let mut v: Vec<&SquintSeq> = comp
            .seq_ids
            .iter()
            .filter_map(|sid| seq_by_id.get(sid).copied())
            .collect();
        v.sort_by_key(|s| s.local_seq_idx);
        v
    };

    let n = ordered_seqs.len();
    let sid_to_adm: HashMap<usize, usize> = ordered_seqs
        .iter()
        .enumerate()
        .map(|(i, sq)| (sq.seq_id, i))
        .collect();
    let step = arch.mode.token_step();
    let translate_to_aa =
        arch.mode == SquintMode::Codon && use_protein_or_translate.unwrap_or(false);

    let mut cols: Vec<ColumnDescriptor> = Vec::new();
    for blk in &comp.blocks {
        let active = blk
            .segments
            .iter()
            .any(|seg| sid_to_adm.contains_key(&seg.seq_id));
        if !active {
            continue;
        }
        for off in 0..blk.col_len {
            let mut tokens = vec![None; n];
            for seg in &blk.segments {
                if let Some(&adm_i) = sid_to_adm.get(&seg.seq_id) {
                    let tp = seg.start_pos + off;
                    tokens[adm_i] = Some((tp * step, (tp + 1) * step));
                }
            }
            cols.push(ColumnDescriptor {
                _comp_col: blk.col_start + off,
                block_id: blk.block_id,
                scale: blk.scale,
                p_fine: blk.fine_posteriors.get(off).copied().unwrap_or(1.0),
                p_bub: blk.bubble_posteriors.get(off).copied().unwrap_or(0.0),
                tokens,
            });
        }
    }
    let all_c: Vec<usize> = (0..cols.len()).collect();
    let all_t: Vec<usize> = (0..n).collect();
    let (seqs, _) = materialize_columns(
        &cols,
        &all_c,
        &ordered_seqs,
        &all_t,
        step,
        translate_to_aa,
        arch.mito_tga_trp,
        false,
    );
    let names = ordered_seqs.iter().map(|s| s.name.clone()).collect();
    Ok((names, seqs))
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compress_any_alignment_to_bwz, decompress_alignment_from_bwz,
        infer_any_alignment_with_squint_options_json,
    };

    #[test]
    fn test_hnex_single_pass_unescape_and_k2_components() {
        assert_eq!(hnex_unescape("a%2522b%3Bc%5Bd%5D"), "a%22b;c[d]");

        // Build a K=2 multi-component protein .hnex archive (no flattened MATRIX block)
        let base_c0 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL";
        let mut c0_s0 = base_c0.as_bytes().to_vec();
        let mut c0_s1 = base_c0.as_bytes().to_vec();
        let mut c0_s2 = base_c0.as_bytes().to_vec();
        let mut c0_s3 = base_c0.as_bytes().to_vec();
        for pos in [10, 25, 40, 55, 70, 85, 100, 115] {
            c0_s0[pos] = b'W';
            c0_s1[pos] = b'W';
            c0_s2[pos] = b'Y';
            c0_s3[pos] = b'Y';
        }
        c0_s0[2] = b'F';
        c0_s1[3] = b'F';
        c0_s2[4] = b'F';
        c0_s3[5] = b'F';
        let l0 = c0_s0.len();
        let pf0 = vec!["0.99"; l0].join(",");
        let pb0 = vec!["0.01"; l0].join(",");

        let base_c1 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let mut c1_s0 = base_c1.as_bytes().to_vec();
        let mut c1_s1 = base_c1.as_bytes().to_vec();
        let c1_s2 = base_c1.as_bytes().to_vec();
        let c1_s3 = base_c1.as_bytes().to_vec();
        for pos in [5, 15, 35, 55, 75, 95] {
            c1_s0[pos] = b'W';
            c1_s1[pos] = b'W';
        }
        let l1 = c1_s0.len();
        let pf1 = vec!["0.98"; l1].join(",");
        let pb1 = vec!["0.02"; l1].join(",");

        let hnex = format!(
            "#NEXUS\n\
             [ Multi-component SQUINT archive K=2 ]\n\
             BEGIN HOMOLOGY;\n\
               META version=1 mode=protein mito_tga_trp=false raw_null_nats=2000.0 prov_nats=800.0 net_gain_nats=1200.0 nseqs=8 ncomps=2;\n\
               SEQ id=0 name=\"FamA_1\" comp=0 local=0 orig_offset=0 len={l0} raw=\"{}\";\n\
               SEQ id=1 name=\"FamA_2\" comp=0 local=1 orig_offset=0 len={l0} raw=\"{}\";\n\
               SEQ id=2 name=\"FamA_3\" comp=0 local=2 orig_offset=0 len={l0} raw=\"{}\";\n\
               SEQ id=3 name=\"FamA_4\" comp=0 local=3 orig_offset=0 len={l0} raw=\"{}\";\n\
               SEQ id=4 name=\"FamB_1\" comp=1 local=0 orig_offset=0 len={l1} raw=\"{}\";\n\
               SEQ id=5 name=\"FamB_2\" comp=1 local=1 orig_offset=0 len={l1} raw=\"{}\";\n\
               SEQ id=6 name=\"FamB_3\" comp=1 local=2 orig_offset=0 len={l1} raw=\"{}\";\n\
               SEQ id=7 name=\"FamB_4\" comp=1 local=3 orig_offset=0 len={l1} raw=\"{}\";\n\
               COMP id=0 root=6 n_cols={l0} n_global={l0} n_clade=0 n_priv=0 mean_p_core=0.99 seq_ids=\"0,1,2,3\" newick=\"((FamA_1:0.1,FamA_3:0.1):0.1,(FamA_2:0.1,FamA_4:0.1):0.1);\";\n\
               BLOCK comp=0 id=0 col_start=0 col_len={l0} scale=GlobalFine owner=6 segs=\"0:0:0:{l0},1:1:0:{l0},2:2:0:{l0},3:3:0:{l0}\" p_fine=\"{pf0}\" p_bub=\"{pb0}\";\n\
               COMP id=1 root=6 n_cols={l1} n_global={l1} n_clade=0 n_priv=0 mean_p_core=0.98 seq_ids=\"4,5,6,7\" newick=\"((FamB_1:0.1,FamB_2:0.1):0.1,(FamB_3:0.1,FamB_4:0.1):0.1);\";\n\
               BLOCK comp=1 id=0 col_start=0 col_len={l1} scale=GlobalFine owner=6 segs=\"0:4:0:{l1},1:5:0:{l1},2:6:0:{l1},3:7:0:{l1}\" p_fine=\"{pf1}\" p_bub=\"{pb1}\";\n\
             END;\n",
            String::from_utf8(c0_s0).unwrap(),
            String::from_utf8(c0_s1).unwrap(),
            String::from_utf8(c0_s2).unwrap(),
            String::from_utf8(c0_s3).unwrap(),
            String::from_utf8(c1_s0).unwrap(),
            String::from_utf8(c1_s1).unwrap(),
            String::from_utf8(c1_s2).unwrap(),
            String::from_utf8(c1_s3).unwrap(),
        );

        assert!(is_hnex_str(&hnex));
        let json_all = infer_any_alignment_with_squint_options_json(
            &hnex, "auto", true, true, 2, false, false, None, None,
        )
        .unwrap();
        let v_all: serde_json::Value = serde_json::from_str(&json_all).unwrap();
        assert_eq!(v_all["components"].as_array().unwrap().len(), 2);
        assert_eq!(v_all["n_internal_branches"].as_u64(), Some(1));

        // Selecting `--component 1` returns FamB directly
        let flt_c1 = SquintFilterOptions {
            component: Some(1),
            ..Default::default()
        };
        let json_c1 = infer_any_alignment_with_squint_options_json(
            &hnex,
            "auto",
            true,
            true,
            2,
            false,
            false,
            None,
            Some(&flt_c1),
        )
        .unwrap();
        let v_c1: serde_json::Value = serde_json::from_str(&json_c1).unwrap();
        assert_eq!(v_c1["comp_id"].as_u64(), Some(1));
        assert_eq!(v_c1["names"][0].as_str(), Some("FamB_1"));
    }

    #[test]
    fn test_noncircular_clade_local_refines_crown_polytomy_and_rejects_incompatible() {
        // 6 taxa: O1, O2 (outgroups) + A1, A2, A3, A4 (crown clade).
        // GlobalFine (120 codons = 360 bp) separates {O1, O2} | {A1..A4} cleanly, with 0 informative
        // mutations inside {A1..A4}.
        // CladeLocalFine Block 1 (80 codons = 240 bp) on {A1, A2, A3, A4} unites {A1, A2} vs {A3, A4}.
        // CladeLocalFine Block 2 (40 codons = 120 bp) on {O1, A1, A2, A3} CROSSES the {O1, O2} | {A1..A4}
        // split and MUST be rejected as `incompatible_with_backbone`!
        let n_glob_cod = 120usize;
        let n_clade_cod = 80usize;
        let n_bad_cod = 40usize;

        let mk_codons = |n_cod: usize, codon: &[u8; 3]| -> Vec<u8> {
            let mut v = Vec::with_capacity(n_cod * 3);
            for _ in 0..n_cod {
                v.extend_from_slice(codon);
            }
            v
        };

        let mut g_o1 = mk_codons(n_glob_cod, b"GCT");
        let mut g_o2 = mk_codons(n_glob_cod, b"GCT");
        let mut g_a1 = mk_codons(n_glob_cod, b"GCT");
        let mut g_a2 = mk_codons(n_glob_cod, b"GCT");
        let mut g_a3 = mk_codons(n_glob_cod, b"GCT");
        let mut g_a4 = mk_codons(n_glob_cod, b"GCT");
        // 15 clean nonsynonymous synapomorphies separating {O1, O2} from {A1..A4}
        for c in (5..80).step_by(5) {
            g_o1[3 * c] = b'T';
            g_o1[3 * c + 1] = b'G';
            g_o1[3 * c + 2] = b'G';
            g_o2[3 * c] = b'T';
            g_o2[3 * c + 1] = b'G';
            g_o2[3 * c + 2] = b'G';
        }
        g_o1[0] = b'A';
        g_o2[3] = b'A';
        g_a1[6] = b'A';
        g_a2[9] = b'A';
        g_a3[12] = b'A';
        g_a4[15] = b'A';

        let mut cl_a1 = mk_codons(n_clade_cod, b"CTG");
        let mut cl_a2 = mk_codons(n_clade_cod, b"CTG");
        let cl_a3 = mk_codons(n_clade_cod, b"CTG");
        let cl_a4 = mk_codons(n_clade_cod, b"CTG");
        // 14 clean synapomorphies uniting {A1, A2} inside the CladeLocalFine domain
        for c in (4..60).step_by(4) {
            cl_a1[3 * c] = b'T';
            cl_a1[3 * c + 1] = b'T';
            cl_a1[3 * c + 2] = b'C';
            cl_a2[3 * c] = b'T';
            cl_a2[3 * c + 1] = b'T';
            cl_a2[3 * c + 2] = b'C';
        }

        // Incompatible block on {O1, A1, A2, A3} trying to group O1 with A1!
        let mut bad_o1 = mk_codons(n_bad_cod, b"AAC");
        let mut bad_a1 = mk_codons(n_bad_cod, b"AAC");
        let bad_a2 = mk_codons(n_bad_cod, b"AAC");
        let bad_a3 = mk_codons(n_bad_cod, b"AAC");
        for c in (2..38).step_by(3) {
            bad_o1[3 * c] = b'G';
            bad_a1[3 * c] = b'G';
        }

        let raw_o1 = [g_o1, bad_o1].concat();
        let raw_o2 = g_o2;
        let raw_a1 = [g_a1, cl_a1, bad_a1].concat();
        let raw_a2 = [g_a2, cl_a2, bad_a2].concat();
        let raw_a3 = [g_a3, cl_a3, bad_a3].concat();
        let raw_a4 = [g_a4, cl_a4].concat();

        let pf_g = vec!["0.99"; n_glob_cod].join(",");
        let pb_g = vec!["0.01"; n_glob_cod].join(",");
        let pf_c = vec!["0.97"; n_clade_cod].join(",");
        let pb_c = vec!["0.02"; n_clade_cod].join(",");
        let pf_b = vec!["0.95"; n_bad_cod].join(",");
        let pb_b = vec!["0.03"; n_bad_cod].join(",");
        let tot_cols = n_glob_cod + n_clade_cod + n_bad_cod;

        let hnex = format!(
            "#NEXUS\n\
             BEGIN HOMOLOGY;\n\
               META version=1 mode=codon mito_tga_trp=false raw_null_nats=3000.0 prov_nats=1000.0 net_gain_nats=2000.0 nseqs=6 ncomps=1;\n\
               SEQ id=0 name=\"O1\" comp=0 local=0 orig_offset=0 len={} raw=\"{}\";\n\
               SEQ id=1 name=\"O2\" comp=0 local=1 orig_offset=0 len={} raw=\"{}\";\n\
               SEQ id=2 name=\"A1\" comp=0 local=2 orig_offset=0 len={} raw=\"{}\";\n\
               SEQ id=3 name=\"A2\" comp=0 local=3 orig_offset=0 len={} raw=\"{}\";\n\
               SEQ id=4 name=\"A3\" comp=0 local=4 orig_offset=0 len={} raw=\"{}\";\n\
               SEQ id=5 name=\"A4\" comp=0 local=5 orig_offset=0 len={} raw=\"{}\";\n\
               COMP id=0 root=10 n_cols={tot_cols} n_global={n_glob_cod} n_clade={} n_priv=0 mean_p_core=0.98 seq_ids=\"0,1,2,3,4,5\" newick=\"((O1:0.1,A1:0.1):0.1,(O2:0.1,(A2:0.1,(A3:0.1,A4:0.1):0.1):0.1):0.1);\";\n\
               BLOCK comp=0 id=0 col_start=0 col_len={n_glob_cod} scale=GlobalFine owner=10 segs=\"0:0:0:{n_glob_cod},1:1:0:{n_glob_cod},2:2:0:{n_glob_cod},3:3:0:{n_glob_cod},4:4:0:{n_glob_cod},5:5:0:{n_glob_cod}\" p_fine=\"{pf_g}\" p_bub=\"{pb_g}\";\n\
               BLOCK comp=0 id=1 col_start={n_glob_cod} col_len={n_clade_cod} scale=CladeLocalFine owner=8 segs=\"2:2:{n_glob_cod}:{},3:3:{n_glob_cod}:{},4:4:{n_glob_cod}:{},5:5:{n_glob_cod}:{}\" p_fine=\"{pf_c}\" p_bub=\"{pb_c}\";\n\
               BLOCK comp=0 id=2 col_start={} col_len={n_bad_cod} scale=CladeLocalFine owner=9 segs=\"0:0:{n_glob_cod}:{},2:2:{}:{},3:3:{}:{},4:4:{}:{}\" p_fine=\"{pf_b}\" p_bub=\"{pb_b}\";\n\
             END;\n",
            raw_o1.len() / 3,
            String::from_utf8(raw_o1).unwrap(),
            raw_o2.len() / 3,
            String::from_utf8(raw_o2).unwrap(),
            raw_a1.len() / 3,
            String::from_utf8(raw_a1).unwrap(),
            raw_a2.len() / 3,
            String::from_utf8(raw_a2).unwrap(),
            raw_a3.len() / 3,
            String::from_utf8(raw_a3).unwrap(),
            raw_a4.len() / 3,
            String::from_utf8(raw_a4).unwrap(),
            n_clade_cod + n_bad_cod,
            n_glob_cod + n_clade_cod,
            n_glob_cod + n_clade_cod,
            n_glob_cod + n_clade_cod,
            n_glob_cod + n_clade_cod,
            n_glob_cod + n_clade_cod,
            n_glob_cod + n_bad_cod,
            n_glob_cod + n_clade_cod,
            tot_cols,
            n_glob_cod + n_clade_cod,
            tot_cols,
            n_glob_cod + n_clade_cod,
            tot_cols,
        );

        let arch = read_hnex_str(&hnex).unwrap();
        let engine = BushwhackerEngine::default();

        // 1. Global-core only: resolves {O1, O2} | {A1..A4} (1 split), crown remains a polytomy!
        let inf_core = infer_squint_archive(
            &arch,
            &engine,
            "auto",
            None,
            &SquintFilterOptions {
                scale: Some(SquintScaleMode::GlobalCore),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(inf_core.runs[0].result.n_internal_branches, 1);

        // 2. All scales (default): compatible Block 1 refines crown polytomy (+1 split -> >= 2 splits),
        // while incompatible Block 2 is rejected!
        let inf_all = infer_squint_archive(
            &arch,
            &engine,
            "auto",
            None,
            &SquintFilterOptions::default(),
        )
        .unwrap();
        let r_all = &inf_all.runs[0].result;
        assert!(
            r_all.n_internal_branches >= 2,
            "Expected >= 2 splits with CladeLocalFine refinement, got {}",
            r_all.n_internal_branches
        );
        let sm = r_all.squint_meta.as_ref().unwrap();
        assert!(sm
            .clade_refinements
            .iter()
            .any(|c| c.block_ids == vec![2] && c.status == "incompatible_with_backbone"));
        assert!(sm
            .clade_refinements
            .iter()
            .any(|c| c.block_ids == vec![1] && c.resolved_splits_added >= 1));

        // 3. Lossless .bwz round-trip on the .hnex archive!
        let res_json = serde_json::to_string(r_all).unwrap();
        let bwz = compress_any_alignment_to_bwz(&hnex, &res_json).unwrap();
        let (dec_names, dec_seqs, _) = decompress_alignment_from_bwz(&bwz).unwrap();
        assert_eq!(dec_names, inf_all.runs[0].names);
        assert_eq!(dec_seqs, inf_all.runs[0].materialized_seqs);
    }

    #[test]
    fn test_pbub_boundary_shields_false_shunt_and_bubble_polytomy_classification() {
        // 6 taxa: {A1, A2, A3} vs {B1, B2, B3}, unresolved 3-taxon fans on each side? Wait: 3 leaves
        // attached to an internal node has degree 4 (`p, A1, A2, A3`) -> a 4-way polytomy hub!
        // Put a HorizonBubble between A1 and A2 (spanning hub_A!) while hub_B has 0 bubbles!
        // Also put 6 coincidental shared mutations between A1 and B1 ONLY in high-`p_bub` (`0.85`)
        // boundary columns and verify `p_bub` shielding suppresses the false shunt!
        let l = 200usize;
        let base = vec![b'A'; l];
        let mut s_a1 = base.clone();
        let mut s_a2 = base.clone();
        let mut s_a3 = base.clone();
        let mut s_b1 = base.clone();
        let mut s_b2 = base.clone();
        let mut s_b3 = base.clone();

        // Strong split {A1,A2,A3} | {B1,B2,B3} across interior GlobalFine columns
        for pos in (10..90).step_by(5) {
            s_a1[pos] = b'W';
            s_a2[pos] = b'W';
            s_a3[pos] = b'W';
            s_b1[pos] = b'F';
            s_b2[pos] = b'F';
            s_b3[pos] = b'F';
        }
        // Terminal diffs
        s_a1[1] = b'L';
        s_a2[2] = b'L';
        s_a3[3] = b'L';
        s_b1[4] = b'L';
        s_b2[5] = b'L';
        s_b3[6] = b'L';

        // Coincidental shared residue 'H' in A1 and B1 ONLY at frayed boundary columns 190..198 (`p_bub = 0.85`)
        let mut p_fine_vec = vec![0.99_f64; l];
        let mut p_bub_vec = vec![0.01_f64; l];
        for pos in 190..198 {
            s_a1[pos] = b'H';
            s_b1[pos] = b'H';
            p_fine_vec[pos] = 0.30;
            p_bub_vec[pos] = 0.85;
        }
        let pf_str = p_fine_vec
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
            .join(",");
        let pb_str = p_bub_vec
            .iter()
            .map(|v| format!("{v:.2}"))
            .collect::<Vec<_>>()
            .join(",");

        let hnex = format!(
            "#NEXUS\n\
             BEGIN HOMOLOGY;\n\
               META version=1 mode=protein mito_tga_trp=false raw_null_nats=2000.0 prov_nats=800.0 net_gain_nats=1200.0 nseqs=6 ncomps=1;\n\
               SEQ id=0 name=\"A1\" comp=0 local=0 orig_offset=0 len={l} raw=\"{}\";\n\
               SEQ id=1 name=\"A2\" comp=0 local=1 orig_offset=0 len={l} raw=\"{}\";\n\
               SEQ id=2 name=\"A3\" comp=0 local=2 orig_offset=0 len={l} raw=\"{}\";\n\
               SEQ id=3 name=\"B1\" comp=0 local=3 orig_offset=0 len={l} raw=\"{}\";\n\
               SEQ id=4 name=\"B2\" comp=0 local=4 orig_offset=0 len={l} raw=\"{}\";\n\
               SEQ id=5 name=\"B3\" comp=0 local=5 orig_offset=0 len={l} raw=\"{}\";\n\
               COMP id=0 root=10 n_cols={l} n_global={l} n_clade=0 n_priv=0 mean_p_core=0.95 seq_ids=\"0,1,2,3,4,5\" newick=\"((A1:0.1,A2:0.1,A3:0.1):0.1,(B1:0.1,B2:0.1,B3:0.1):0.1);\";\n\
               BLOCK comp=0 id=0 col_start=0 col_len={l} scale=GlobalFine owner=10 segs=\"0:0:0:{l},1:1:0:{l},2:2:0:{l},3:3:0:{l},4:4:0:{l},5:5:0:{l}\" p_fine=\"{pf_str}\" p_bub=\"{pb_str}\";\n\
               BUBBLE comp=0 step=1 split=7 left_node=0 right_node=1 l_size=1 r_size=2 l_span=35 r_span=28 l_iv=\"0:100:35\" r_iv=\"1:100:28,2:100:28\" class=\"polar-loop\" gain=11.4 d_hydro=-0.8 d_chg=0.5;\n\
             END;\n",
            String::from_utf8(s_a1).unwrap(),
            String::from_utf8(s_a2).unwrap(),
            String::from_utf8(s_a3).unwrap(),
            String::from_utf8(s_b1).unwrap(),
            String::from_utf8(s_b2).unwrap(),
            String::from_utf8(s_b3).unwrap(),
        );

        let arch = read_hnex_str(&hnex).unwrap();
        let engine = BushwhackerEngine::default();
        let inf = infer_squint_archive(
            &arch,
            &engine,
            "auto",
            None,
            &SquintFilterOptions::default(),
        )
        .unwrap();
        let res = &inf.runs[0].result;
        assert!(
            res.shunts.is_empty(),
            "Expected p_bub boundary shielding to block false loop-edge shunt, got {:?}",
            res.shunts
        );
        let sm = res.squint_meta.as_ref().unwrap();
        assert_eq!(sm.polytomy_diagnostics.len(), 2);
        assert!(sm
            .polytomy_diagnostics
            .iter()
            .any(|d| d.classification == "horizon_saturated" && d.spanning_bubbles == 1));
        assert!(sm
            .polytomy_diagnostics
            .iter()
            .any(|d| d.classification == "data_starved" && d.spanning_bubbles == 0));
    }

    #[test]
    fn test_mito_tga_trp_translation_in_squint() {
        // 4 mitochondrial coding sequences containing internal `TGA` (Trp) codons
        let n_cod = 60usize;
        let mut base = Vec::with_capacity(n_cod * 3);
        for c in 0..n_cod {
            if c % 10 == 3 {
                base.extend_from_slice(b"TGA"); // mitochondrial Trp!
            } else {
                base.extend_from_slice(b"GCT");
            }
        }
        let mut s0 = base.clone();
        let mut s1 = base.clone();
        let s2 = base.clone();
        let s3 = base.clone();
        for c in [5, 12, 22, 32, 42, 52] {
            s0[3 * c] = b'T';
            s0[3 * c + 1] = b'T';
            s0[3 * c + 2] = b'C';
            s1[3 * c] = b'T';
            s1[3 * c + 1] = b'T';
            s1[3 * c + 2] = b'C';
        }
        let pf = vec!["0.99"; n_cod].join(",");
        let pb = vec!["0.01"; n_cod].join(",");
        let hnex = format!(
            "#NEXUS\n\
             BEGIN HOMOLOGY;\n\
               META version=1 mode=codon mito_tga_trp=true raw_null_nats=900.0 prov_nats=300.0 net_gain_nats=600.0 nseqs=4 ncomps=1;\n\
               SEQ id=0 name=\"Mito_1\" comp=0 local=0 orig_offset=0 len={n_cod} raw=\"{}\";\n\
               SEQ id=1 name=\"Mito_2\" comp=0 local=1 orig_offset=0 len={n_cod} raw=\"{}\";\n\
               SEQ id=2 name=\"Mito_3\" comp=0 local=2 orig_offset=0 len={n_cod} raw=\"{}\";\n\
               SEQ id=3 name=\"Mito_4\" comp=0 local=3 orig_offset=0 len={n_cod} raw=\"{}\";\n\
               COMP id=0 root=6 n_cols={n_cod} n_global={n_cod} n_clade=0 n_priv=0 mean_p_core=0.99 seq_ids=\"0,1,2,3\" newick=\"((Mito_1:0.1,Mito_2:0.1):0.1,(Mito_3:0.1,Mito_4:0.1):0.1);\";\n\
               BLOCK comp=0 id=0 col_start=0 col_len={n_cod} scale=GlobalFine owner=6 segs=\"0:0:0:{n_cod},1:1:0:{n_cod},2:2:0:{n_cod},3:3:0:{n_cod}\" p_fine=\"{pf}\" p_bub=\"{pb}\";\n\
             END;\n",
            String::from_utf8(s0).unwrap(),
            String::from_utf8(s1).unwrap(),
            String::from_utf8(s2).unwrap(),
            String::from_utf8(s3).unwrap(),
        );
        let arch = read_hnex_str(&hnex).unwrap();
        let engine = BushwhackerEngine::default();
        let inf = infer_squint_archive(
            &arch,
            &engine,
            "translate",
            None,
            &SquintFilterOptions::default(),
        )
        .unwrap();
        // Verify codon 3 (`TGA`) materialized to 'W', not gap '-'!
        assert_eq!(inf.runs[0].materialized_seqs[0].as_bytes()[3], b'W');
        assert_eq!(inf.runs[0].result.n_internal_branches, 1);
    }
}

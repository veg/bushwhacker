use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::path::Path;
use std::process;

use bushwhacker::discrete::{
    encode_discrete_sequences, infer_discrete_mdl, parse_discrete_file, parse_discrete_str,
    DiscreteMode,
};
use bushwhacker::squint::{
    infer_squint_archive, is_hnex_str, is_sqlite_bytes, read_hdb_file, read_hnex_str,
    SquintComponentRun, SquintFilterOptions, SquintScaleMode,
};
use bushwhacker::{
    compress_alignment_to_bwz, configure_thread_pool, decompress_alignment_from_bwz,
    detect_sequence_alphabet_kind, discrete_matrix_to_symbol_seqs,
    looks_like_csv_or_tsv_matrix, parse_alignment_str, BushwhackerEngine, BushwhackerResult,
};

fn print_usage(prog: &str) {
    eprintln!(
        "BUSHWHACKER: First-Principles Kolmogorov / MDL Phylogenetic Graph Induction Engine\n\
         (Bipartition Unification, Shunt Hunting, & Weighted Hub Aggregation via\n\
          Combinadic Kolmogorov Entropy Reduction)\n\n\
         Usage:\n  \
           {prog} <input.fasta|phylip|nexus|hnex|hdb|csv|tsv|bwz> [options]\n\n\
         Supported Input Formats (auto-detected):\n  \
           - FASTA   (.fa, .fasta, .fna)\n  \
           - PHYLIP  (.phy, .phylip; strict 10-char or relaxed, sequential or interleaved)\n  \
           - NEXUS   (.nex, .nexus, .nxs; DATA or CHARACTERS blocks, sequential or interleaved)\n  \
           - SQUINT  (.hnex Hierarchical NEXUS everywhere; .hdb SQLite archive with --features sqlite)\n  \
           - CSV/TSV (.csv, .tsv; K-state discrete or ordered copy-number / genotype matrices)\n  \
           - BWZ     (.bwz; Bushwhacker lossless phylogenetic archive for --decompress)\n\n\
         Options:\n  \
           -o, --out-newick <PATH>      Output Newick file path (with MDL branch supports & lengths)\n  \
           -b, --out-binary <PATH>      Output strictly binary Newick file path (for iqtree3 -t;\n  \
                                         annotated MDL tree still prints to stdout unless -o/-c)\n  \
           -t, --contract-tree <PATH>   Contract unsupported splits & peel shunts on an input\n  \
                                         Newick tree (positional alignment argument required)\n  \
           -j, --out-json <PATH>        Output JSON report path (full MDL ledger, splits, & shunts)\n  \
           -c, --compress <PATH>        Write lossless .bwz phylogenetic archive to <PATH>\n  \
           -d, --decompress <PATH>      Decompress input .bwz archive into FASTA at <PATH>\n  \
           --protein                    Force 20-state amino-acid MDL mode (auto-detected by default)\n  \
           --translate                  Translate in-frame nucleotide CDS to 20-state protein before MDL\n  \
           --binary                     Force unordered 2-state (0/1) discrete character MDL\n  \
           --discrete                   Unordered K-state discrete character-matrix MDL (2 <= K <= 32)\n  \
           --ordered                    Ordered Wagner K-state copy-number / genotype MDL (0..K-1)\n  \
           --no-coding                  Disable automatic coding-frame 3rd-position entropy weighting\n  \
           --no-shunts                  Disable Stage 4 reticulate shunt peeling\n  \
           --min-shunt-sites <N>        Minimum parallel mutations to evaluate a shunt (default: 2)\n  \
           --no-mult-pen                Ablation: omit Rissanen branch multiplicity penalty\n  \
           --empirical-alpha            Ablation: estimate Gamma(alpha, alpha) rate shape from Fitch steps\n  \
           --window-spr                 Opt-in: multi-scale condensed-subtree windowed GTR+CAT8 SPR\n  \
                                         refinement for large nucleotide trees (default: off)\n  \
           --starts <K|auto>            Multi-start search with K starting trees + 128-bit XOR\n  \
                                         clade-hashed tree fusing, or 'auto' for analytical\n  \
                                         inverted-U difficulty-aware allocation (default: 1)\n  \
           --auto-starts                Alias for --starts auto\n  \
           --early-stop                 Enable Kishino-Hasegawa (KH) paired site-SE early stopping\n  \
                                         across NNI, window-SPR, SPR2, and multi-start rounds\n  \
           --fast                       Fast anti-over-optimization mode (implies --early-stop;\n  \
                                         caps NNI/window-SPR & skips secondary SPR2 cascade)\n  \
           --seed <S>                   Deterministic PRNG seed for --starts > 1/auto (default: 0)\n  \
           --component <ID>             SQUINT: run specific homology component ID (default: all)\n  \
           --squint-scale <SCALE>       SQUINT: 'all' (GlobalFine + CladeLocalFine) or 'global-core'\n  \
           --region <SPEC>              SQUINT: slice columns (START-END, SEQ:START-END, nt:SEQ:START-END)\n  \
           --taxa <T1,T2,...>           SQUINT: restrict component sequences to comma-separated taxa\n  \
           -T, --threads <N>            Worker threads for parallel MDL induction (default: all cores)\n  \
           -h, --help                   Print this help message\n  \
           -V, --version                Print version information\n\n\
         Auto-dispatch (no mode flag needed):\n  \
           - CSV/TSV matrices with K<=2 states -> unordered binary MDL (as --binary);\n  \
             K>2 states -> ordered Wagner MDL (as --ordered). Pass --discrete to force\n  \
             unordered multi-state inference.\n  \
           - Sequence-format 0/1 or 0..K-1 alignments -> discrete engine automatically.\n\n\
         Note: --decompress only accepts -o/--out-newick (to extract the embedded tree);\n  \
           inference and other output flags are rejected in that mode."
    );
}

/// JSON-quote a string via serde_json so every control character (`\\b`, `\\f`,
/// `\\x00`-`\\x1f`) is escaped per RFC 8259; the previous hand-rolled escaper
/// silently emitted invalid JSON for those characters.
fn json_escape(s: &str) -> String {
    serde_json::to_string(s).expect("serializing a string to JSON cannot fail")
}

/// Flags that only affect the nucleotide/protein sequence engines. The
/// discrete character engine silently ignores them, so passing any of them on
/// a discrete-mode invocation (explicit or auto-dispatched) is a user error
/// worth rejecting rather than accepting.
fn discrete_ignored_flag(
    force_protein: bool,
    translate_coding: bool,
    no_coding: bool,
    no_mult_pen: bool,
    empirical_alpha: bool,
    window_spr: bool,
) -> Option<&'static str> {
    [
        ("--protein", force_protein),
        ("--translate", translate_coding),
        ("--no-coding", no_coding),
        ("--no-mult-pen", no_mult_pen),
        ("--empirical-alpha", empirical_alpha),
        ("--window-spr", window_spr),
    ]
    .into_iter()
    .find(|(_, set)| *set)
    .map(|(flag, _)| flag)
}

fn reject_discrete_ignored_flags(
    force_protein: bool,
    translate_coding: bool,
    no_coding: bool,
    no_mult_pen: bool,
    empirical_alpha: bool,
    window_spr: bool,
) {
    if let Some(flag) = discrete_ignored_flag(
        force_protein,
        translate_coding,
        no_coding,
        no_mult_pen,
        empirical_alpha,
        window_spr,
    ) {
        eprintln!(
            "Error: {flag} applies only to the nucleotide/protein MDL engines \
             and has no effect on discrete character input."
        );
        process::exit(1);
    }
}

fn clade_leaves_for_shunt_endpoint(
    adj: &BTreeMap<usize, Vec<usize>>,
    names: &[String],
    n: usize,
    u: usize,
    other: usize,
) -> (usize, Vec<String>) {
    if u < n {
        return (1, vec![names[u].clone()]);
    }
    // Find neighbor of `u` on the path toward `other`
    let mut parent: HashMap<usize, usize> = HashMap::new();
    let mut q = VecDeque::from([u]);
    let mut visited: HashSet<usize> = HashSet::from([u]);
    while let Some(curr) = q.pop_front() {
        if curr == other {
            break;
        }
        if let Some(nbs) = adj.get(&curr) {
            for &nb in nbs {
                if visited.insert(nb) {
                    parent.insert(nb, curr);
                    q.push_back(nb);
                }
            }
        }
    }
    let mut step_to_other = None;
    let mut cur = other;
    while let Some(&p) = parent.get(&cur) {
        if p == u {
            step_to_other = Some(cur);
            break;
        }
        cur = p;
    }

    // Collect leaves in each branch attached to `u` except `step_to_other`
    let mut branch_leaf_sets: Vec<Vec<String>> = Vec::new();
    if let Some(nbs) = adj.get(&u) {
        for &nb in nbs {
            if Some(nb) == step_to_other {
                continue;
            }
            let mut leaves = Vec::new();
            let mut bq = VecDeque::from([nb]);
            let mut bvis = HashSet::from([u, nb]);
            while let Some(x) = bq.pop_front() {
                if x < n {
                    leaves.push(names[x].clone());
                } else if let Some(xnbs) = adj.get(&x) {
                    for &y in xnbs {
                        if bvis.insert(y) {
                            bq.push_back(y);
                        }
                    }
                }
            }
            if !leaves.is_empty() {
                branch_leaf_sets.push(leaves);
            }
        }
    }
    let total_away: usize = branch_leaf_sets.iter().map(|v| v.len()).sum();
    if total_away > 0 && total_away <= n / 2 {
        let mut all_away: Vec<String> = branch_leaf_sets.into_iter().flatten().collect();
        let full_sz = all_away.len();
        all_away.sort();
        all_away.truncate(64);
        return (full_sz, all_away);
    }
    if let Some(mut smallest) = branch_leaf_sets.into_iter().min_by_key(|v| v.len()) {
        let full_sz = smallest.len();
        smallest.sort();
        smallest.truncate(64);
        return (full_sz, smallest);
    }
    (0, Vec::new())
}

fn serialize_json(
    res: &BushwhackerResult,
    fasta_path: &str,
    alphabet_label: &str,
    k_states: usize,
    feature_names: &[String],
    multi_components: Option<&[SquintComponentRun]>,
    starts: usize,
    seed: u64,
) -> String {
    let one_to_one_sites = alphabet_label != "nucleotide";
    let feature_names_json = if feature_names.is_empty() {
        "null".to_string()
    } else {
        format!(
            "[{}]",
            feature_names
                .iter()
                .map(|x| json_escape(x))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let internal_branches: Vec<_> = res
        .branches
        .iter()
        .filter(|b| b.is_internal)
        .map(|b| {
            format!(
                "    {{\"u\": {}, \"v\": {}, \"mutations\": {:.2}, \"branch_length\": {:.6}, \"mdl_gain_nats\": {:.3}, \"mdl_support\": {:.4}, \"num_synapomorphies\": {}}}",
                b.u,
                b.v,
                b.mutation_count,
                b.branch_length,
                b.mdl_gain_nats,
                b.mdl_support,
                b.synapomorphy_sites.len()
            )
        })
        .collect();

    let shunt_entries: Vec<_> = res
        .shunts
        .iter()
        .map(|s| {
            let sites_str = s
                .sites
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let codons_str = s
                .sites
                .iter()
                .map(|x| {
                    if one_to_one_sites {
                        (x + 1).to_string()
                    } else {
                        (x / 3 + 1).to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            // Residues are always raw 1-based alignment positions; previously
            // this emitted `codons_str` a second time, reporting codon indices
            // for nucleotide input.
            let residues_str = s
                .sites
                .iter()
                .map(|x| (x + 1).to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let span_str = match s.interval_span {
                Some((a, b)) => format!("[{a}, {b}]"),
                None => "null".to_string(),
            };
            let (sz_u, leaves_u_vec) = clade_leaves_for_shunt_endpoint(
                &res.adjacency,
                &res.names,
                res.n_taxa,
                s.node_u,
                s.node_v,
            );
            let leaves_u = leaves_u_vec
                .into_iter()
                .map(|x| json_escape(&x))
                .collect::<Vec<_>>()
                .join(", ");
            let (sz_v, leaves_v_vec) = clade_leaves_for_shunt_endpoint(
                &res.adjacency,
                &res.names,
                res.n_taxa,
                s.node_v,
                s.node_u,
            );
            let leaves_v = leaves_v_vec
                .into_iter()
                .map(|x| json_escape(&x))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "    {{\n      \"node_u\": {},\n      \"node_v\": {},\n      \"label_u\": {},\n      \"label_v\": {},\n      \"clade_size_u\": {},\n      \"clade_size_v\": {},\n      \"leaves_u\": [{}],\n      \"leaves_v\": [{}],\n      \"mode\": {},\n      \"shared_mutations\": {},\n      \"sites_0based\": [{}],\n      \"codons_1based\": [{}],\n      \"residues_1based\": [{}],\n      \"interval_span\": {},\n      \"data_savings_nats\": {:.3},\n      \"mask_cost_nats\": {:.3},\n      \"endpoint_cost_nats\": {:.3},\n      \"net_mdl_gain_nats\": {:.3},\n      \"posterior_prob\": {:.4}\n    }}",
                s.node_u,
                s.node_v,
                json_escape(&s.label_u),
                json_escape(&s.label_v),
                sz_u,
                sz_v,
                leaves_u,
                leaves_v,
                json_escape(&s.mode),
                s.shared_mutations,
                sites_str,
                codons_str,
                residues_str,
                span_str,
                s.data_savings_nats,
                s.mask_cost_nats,
                s.endpoint_cost_nats,
                s.net_mdl_gain_nats,
                s.posterior_prob
            )
        })
        .collect();

    let mut extra_tail = String::new();
    if let Some(ref sm) = res.search_meta {
        if sm.starts_mode == "auto" || sm.starts_requested > 1 {
            extra_tail.push_str(&format!(
                ",\n  \"starts\": {},\n  \"seed\": {}",
                sm.starts_executed, sm.seed
            ));
        }
        if let Ok(sm_json) = serde_json::to_string_pretty(sm) {
            let indented = sm_json.replace('\n', "\n  ");
            extra_tail.push_str(&format!(",\n  \"search_meta\": {indented}"));
        }
    } else if starts > 1 {
        extra_tail.push_str(&format!(",\n  \"starts\": {starts},\n  \"seed\": {seed}"));
    }
    if let Some(ref sm) = res.squint_meta {
        if let Ok(sm_json) = serde_json::to_string_pretty(sm) {
            let indented = sm_json.replace('\n', "\n  ");
            extra_tail.push_str(&format!(",\n  \"squint_meta\": {indented}"));
        }
    }
    if let Some(comp_runs) = multi_components {
        if comp_runs.len() > 1 {
            let comp_items: Vec<String> = comp_runs
                .iter()
                .map(|cr| {
                    let inner = serialize_json(
                        &cr.result,
                        fasta_path,
                        cr.alphabet_mode,
                        cr.k_states,
                        &[],
                        None,
                        starts,
                        seed,
                    );
                    let trimmed = inner.trim().replace('\n', "\n    ");
                    format!("    {trimmed}")
                })
                .collect();
            extra_tail.push_str(&format!(",\n  \"components\": [\n{}\n  ]", comp_items.join(",\n")));
        }
    }

    format!(
        "{{\n  \"tool\": \"BUSHWHACKER\",\n  \"version\": {},\n  \"input\": {},\n  \"alphabet\": {},\n  \"alphabet_mode\": {},\n  \"k_states\": {},\n  \"feature_names\": {},\n  \"n_taxa\": {},\n  \"seq_len\": {},\n  \"raw_Description_Length_nats\": {:.2},\n  \"star_tree_MDL_nats\": {:.2},\n  \"tree_MDL_nats\": {:.2},\n  \"network_MDL_nats\": {:.2},\n  \"compression_ratio_vs_star\": {:.4},\n  \"resolved_internal_splits\": {},\n  \"max_binary_splits\": {},\n  \"polytomy_nodes\": {},\n  \"certified_shunts\": {},\n  \"runtime_sec\": {:.4},\n  \"newick\": {},\n  \"binary_newick\": {},\n  \"internal_branches\": [\n{}\n  ],\n  \"shunts\": [\n{}\n  ]{}\n}}\n",
        json_escape(env!("CARGO_PKG_VERSION")),
        json_escape(fasta_path),
        json_escape(alphabet_label),
        json_escape(alphabet_label),
        k_states,
        feature_names_json,
        res.n_taxa,
        res.n_sites,
        res.raw_uncompressed_nats,
        res.star_tree_nats,
        res.backbone_tree_nats,
        res.full_graph_nats,
        res.full_graph_nats / res.star_tree_nats.max(1e-9),
        res.n_internal_branches,
        res.max_binary_internal_branches,
        res.polytomy_nodes,
        res.shunts.len(),
        res.runtime_sec,
        json_escape(&res.newick),
        json_escape(&res.binary_newick),
        internal_branches.join(",\n"),
        shunt_entries.join(",\n"),
        extra_tail
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let prog = args.first().map(|s| s.as_str()).unwrap_or("bushwhacker");

    if args.len() < 2 {
        print_usage(prog);
        process::exit(1);
    }

    let mut fasta_path: Option<String> = None;
    let mut out_newick: Option<String> = None;
    let mut out_binary: Option<String> = None;
    let mut contract_tree: Option<String> = None;
    let mut out_json: Option<String> = None;
    let mut out_compress: Option<String> = None;
    let mut out_decompress: Option<String> = None;
    let mut no_coding = false;
    let mut no_shunts = false;
    let mut force_protein = false;
    let mut translate_coding = false;
    let mut discrete_mode: Option<DiscreteMode> = None;
    // Output `alphabet` label for the flagged discrete path; matches the
    // `alphabet_mode` vocabulary emitted by the WASM dispatcher.
    let mut discrete_label: &str = "discrete";
    let mut min_shunt_sites: usize = 2;
    let mut min_shunt_sites_set = false;
    let mut no_mult_pen = false;
    let mut empirical_alpha = false;
    let mut window_spr = false;
    let mut starts: usize = 1;
    let mut auto_starts = false;
    let mut starts_set = false;
    let mut early_stop = false;
    let mut fast_mode = false;
    let mut seed: u64 = 0;
    let mut seed_set = false;
    let mut num_threads: Option<usize> = None;
    let mut squint_filters = SquintFilterOptions::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage(prog);
                process::exit(0);
            }
            "-V" | "--version" => {
                println!("bushwhacker {}", env!("CARGO_PKG_VERSION"));
                process::exit(0);
            }
            "-o" | "--out-newick" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for {}", args[i - 1]);
                    process::exit(1);
                }
                out_newick = Some(args[i].clone());
            }
            "-b" | "--out-binary" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for {}", args[i - 1]);
                    process::exit(1);
                }
                out_binary = Some(args[i].clone());
            }
            "-t" | "--contract-tree" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for {}", args[i - 1]);
                    process::exit(1);
                }
                contract_tree = Some(args[i].clone());
            }
            "-j" | "--out-json" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for {}", args[i - 1]);
                    process::exit(1);
                }
                out_json = Some(args[i].clone());
            }
            "-c" | "--compress" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for {}", args[i - 1]);
                    process::exit(1);
                }
                out_compress = Some(args[i].clone());
            }
            "-d" | "--decompress" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for {}", args[i - 1]);
                    process::exit(1);
                }
                out_decompress = Some(args[i].clone());
            }
            "--protein" => {
                force_protein = true;
            }
            "--translate" => {
                translate_coding = true;
            }
            "--binary" => {
                discrete_mode = Some(DiscreteMode::Unordered);
                discrete_label = "binary";
            }
            "--discrete" => {
                discrete_mode = Some(DiscreteMode::Unordered);
                discrete_label = "discrete";
            }
            "--ordered" => {
                discrete_mode = Some(DiscreteMode::Ordered);
                discrete_label = "ordered";
            }
            "--no-coding" => {
                no_coding = true;
            }
            "--no-shunts" => {
                no_shunts = true;
            }
            "--no-mult-pen" => {
                no_mult_pen = true;
            }
            "--empirical-alpha" => {
                empirical_alpha = true;
            }
            "--window-spr" => {
                window_spr = true;
            }
            "--component" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for --component");
                    process::exit(1);
                }
                let cid: usize = args[i].parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid non-negative integer for --component: {}", args[i]);
                    process::exit(1);
                });
                squint_filters.component = Some(cid);
            }
            "--squint-scale" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for --squint-scale");
                    process::exit(1);
                }
                let sc = SquintScaleMode::from_cli(&args[i]).unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    process::exit(1);
                });
                squint_filters.scale = Some(sc);
            }
            "--region" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for --region");
                    process::exit(1);
                }
                squint_filters.region = Some(args[i].clone());
            }
            "--taxa" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for --taxa");
                    process::exit(1);
                }
                let tvec: Vec<String> = args[i]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if tvec.is_empty() {
                    eprintln!("Error: --taxa list cannot be empty");
                    process::exit(1);
                }
                squint_filters.taxa = Some(tvec);
            }
            "--min-shunt-sites" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for --min-shunt-sites");
                    process::exit(1);
                }
                min_shunt_sites = args[i].parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid integer for --min-shunt-sites: {}", args[i]);
                    process::exit(1);
                });
                min_shunt_sites_set = true;
            }
            "--starts" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for --starts");
                    process::exit(1);
                }
                if args[i].eq_ignore_ascii_case("auto") {
                    auto_starts = true;
                } else {
                    starts = args[i].parse().unwrap_or_else(|_| {
                        eprintln!(
                            "Error: invalid integer or 'auto' for --starts: {}",
                            args[i]
                        );
                        process::exit(1);
                    });
                    if starts == 0 {
                        eprintln!("Error: --starts must be >= 1 or 'auto'");
                        process::exit(1);
                    }
                    auto_starts = false;
                }
                starts_set = true;
            }
            "--auto-starts" => {
                auto_starts = true;
                starts_set = true;
            }
            "--early-stop" => {
                early_stop = true;
            }
            "--fast" => {
                fast_mode = true;
                early_stop = true;
            }
            "--seed" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for --seed");
                    process::exit(1);
                }
                seed = args[i].parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid non-negative integer for --seed: {}", args[i]);
                    process::exit(1);
                });
                seed_set = true;
            }
            "-T" | "--threads" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: missing argument for {}", args[i - 1]);
                    process::exit(1);
                }
                let t: usize = args[i].parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid integer for --threads: {}", args[i]);
                    process::exit(1);
                });
                if t == 0 {
                    eprintln!("Error: --threads must be >= 1");
                    process::exit(1);
                }
                num_threads = Some(t);
            }
            arg if arg.starts_with('-') => {
                eprintln!("Error: unknown option '{arg}'");
                print_usage(prog);
                process::exit(1);
            }
            arg => {
                if fasta_path.is_none() {
                    fasta_path = Some(arg.to_string());
                } else {
                    eprintln!("Error: unexpected positional argument '{arg}'");
                    process::exit(1);
                }
            }
        }
        i += 1;
    }

    let Some(fasta) = fasta_path else {
        print_usage(prog);
        process::exit(1);
    };

    // Reject flag combinations that would otherwise be silently ignored:
    // --decompress is a pure codec path honoring only -o (embedded tree), and
    // --protein/--translate are meaningless on discrete character matrices.
    if out_decompress.is_some() {
        let conflicts: &[(&str, bool)] = &[
            ("-b/--out-binary", out_binary.is_some()),
            ("-t/--contract-tree", contract_tree.is_some()),
            ("-j/--out-json", out_json.is_some()),
            ("-c/--compress", out_compress.is_some()),
            ("--protein", force_protein),
            ("--translate", translate_coding),
            ("--binary/--discrete/--ordered", discrete_mode.is_some()),
            ("--no-coding", no_coding),
            ("--no-shunts", no_shunts),
            ("--min-shunt-sites", min_shunt_sites_set),
            ("--no-mult-pen", no_mult_pen),
            ("--empirical-alpha", empirical_alpha),
            ("--window-spr", window_spr),
            ("--starts", starts_set),
            ("--early-stop", early_stop),
            ("--fast", fast_mode),
            ("--seed", seed_set),
            ("--component", squint_filters.component.is_some()),
            ("--squint-scale", squint_filters.scale.is_some()),
            ("--region", squint_filters.region.is_some()),
            ("--taxa", squint_filters.taxa.is_some()),
            ("-T/--threads", num_threads.is_some()),
        ];
        if let Some((flag, _)) = conflicts.iter().find(|(_, set)| *set) {
            eprintln!(
                "Error: {flag} has no effect with --decompress \
                 (usage: bushwhacker <in.bwz> -d <out.fa> [-o tree.nwk])."
            );
            process::exit(1);
        }
    }
    if discrete_mode.is_some() {
        reject_discrete_ignored_flags(
            force_protein,
            translate_coding,
            no_coding,
            no_mult_pen,
            empirical_alpha,
            window_spr,
        );
    }

    if let Some(t) = num_threads {
        configure_thread_pool(t);
    }

    if let Some(dec_fasta_out) = out_decompress {
        let bwz_bytes = fs::read(&fasta).unwrap_or_else(|e| {
            eprintln!("Error reading .bwz archive '{fasta}': {e}");
            process::exit(1);
        });
        let (names, seqs, newick) = decompress_alignment_from_bwz(&bwz_bytes).unwrap_or_else(|e| {
            eprintln!("Error decompressing '{fasta}': {e}");
            process::exit(1);
        });
        let mut out_str = String::with_capacity(names.len() * (seqs[0].len() + 32));
        for (nm, sq) in names.iter().zip(&seqs) {
            out_str.push('>');
            out_str.push_str(nm);
            out_str.push('\n');
            out_str.push_str(sq);
            out_str.push('\n');
        }
        fs::write(&dec_fasta_out, out_str).unwrap_or_else(|e| {
            eprintln!("Error writing decompressed FASTA to '{dec_fasta_out}': {e}");
            process::exit(1);
        });
        println!(
            "Decompressed {} taxa x {} sites from '{}' -> '{}'",
            names.len(),
            seqs.first().map(|s| s.len()).unwrap_or(0),
            fasta,
            dec_fasta_out
        );
        if let Some(nwk_path) = out_newick {
            fs::write(&nwk_path, format!("{newick}\n")).unwrap_or_else(|e| {
                eprintln!("Error writing Newick to '{nwk_path}': {e}");
                process::exit(1);
            });
            println!("Extracted embedded Newick tree to: {nwk_path}");
        }
        return;
    }

    // Clamp the shunt threshold like the WASM dispatcher does: 0 would admit
    // every candidate endpoint pair as a shunt.
    let mut engine = BushwhackerEngine::new(!no_coding, !no_shunts, min_shunt_sites.max(1));
    engine.force_protein = force_protein;
    engine.translate_coding = translate_coding;
    engine.discrete_mode = discrete_mode;
    engine.no_mult_pen = no_mult_pen;
    engine.empirical_alpha = empirical_alpha;
    engine.window_spr = window_spr;
    engine.starts = starts;
    engine.auto_starts = auto_starts;
    engine.seed = seed;
    engine.early_stop = early_stop;
    engine.fast_mode = fast_mode;

    // The contract-tree input is shared by every inference path below; read it
    // once instead of duplicating the load in each branch.
    let starting_tree: Option<String> = contract_tree.as_ref().map(|p| {
        fs::read_to_string(p).unwrap_or_else(|e| {
            eprintln!("Error reading input tree '{p}': {e}");
            process::exit(1);
        })
    });
    let starting_newick: Option<(&str, bool)> = starting_tree.as_deref().map(|s| (s, false));

    let has_squint_flag = squint_filters.component.is_some()
        || squint_filters.scale.is_some()
        || squint_filters.region.is_some()
        || squint_filters.taxa.is_some();

    let mut squint_multi_runs: Option<Vec<SquintComponentRun>> = None;

    let (names, seqs_opt, alphabet_label, k_states, feature_names, res) =
        if let Some(d_mode) = discrete_mode {
            if has_squint_flag {
                eprintln!(
                    "Error: SQUINT slicing flags (--component/--squint-scale/--region/--taxa) \
                     apply only to SQUINT .hnex/.hdb inputs, not discrete matrices."
                );
                process::exit(1);
            }
            let cm = parse_discrete_file(Path::new(&fasta)).unwrap_or_else(|e| {
                eprintln!("Error reading discrete character matrix '{fasta}': {e}");
                process::exit(1);
            });
            if discrete_label == "binary" && cm.k_states > 2 {
                eprintln!(
                    "Error: --binary expects at most 2 states (0/1), but '{}' has K={} states (use --discrete or --ordered).",
                    fasta, cm.k_states
                );
                process::exit(1);
            }
            let r = infer_discrete_mdl(&engine, &cm, d_mode, starting_newick).unwrap_or_else(|e| {
                eprintln!("Error running discrete BUSHWHACKER on '{fasta}': {e}");
                process::exit(1);
            });
            let sym_seqs = discrete_matrix_to_symbol_seqs(&cm);
            (
                cm.names,
                Some(sym_seqs),
                discrete_label,
                cm.k_states,
                cm.feature_names,
                r,
            )
        } else {
            // Read raw bytes first so binary `.hdb` SQLite3 and `.bwz` archives are detected
            // cleanly before UTF-8 conversion.
            let raw_bytes = fs::read(&fasta).unwrap_or_else(|e| {
                eprintln!("Error reading input '{fasta}': {e}");
                process::exit(1);
            });
            if raw_bytes.starts_with(b"BWZ1") {
                eprintln!(
                    "Error: '{fasta}' is a .bwz archive; restore it with -d/--decompress <out.fa>."
                );
                process::exit(1);
            }

            let is_hdb = is_sqlite_bytes(&raw_bytes)
                || Path::new(&fasta)
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("hdb"))
                    .unwrap_or(false);

            let maybe_squint_arch = if is_hdb {
                Some(read_hdb_file(Path::new(&fasta)).unwrap_or_else(|e| {
                    eprintln!("Error reading SQUINT .hdb '{fasta}': {e}");
                    process::exit(1);
                }))
            } else if let Ok(txt) = std::str::from_utf8(&raw_bytes) {
                if is_hnex_str(txt) {
                    Some(read_hnex_str(txt).unwrap_or_else(|e| {
                        eprintln!("Error reading SQUINT .hnex '{fasta}': {e}");
                        process::exit(1);
                    }))
                } else {
                    None
                }
            } else {
                eprintln!("Error reading alignment '{fasta}': input is not valid UTF-8 text or SQUINT .hdb");
                process::exit(1);
            };

            if let Some(arch) = maybe_squint_arch {
                let d_mode_str = if translate_coding {
                    "translate"
                } else if force_protein {
                    "protein"
                } else {
                    "auto"
                };
                let sq_inf = infer_squint_archive(
                    &arch,
                    &engine,
                    d_mode_str,
                    starting_tree.as_deref(),
                    &squint_filters,
                )
                .unwrap_or_else(|e| {
                    eprintln!("Error running BUSHWHACKER on SQUINT archive '{fasta}': {e}");
                    process::exit(1);
                });

                if out_compress.is_some() && sq_inf.runs.len() > 1 {
                    eprintln!(
                        "Error: '{fasta}' contains {} separate homology components; pass --component <ID> to compress a single component into .bwz.",
                        sq_inf.runs.len()
                    );
                    process::exit(1);
                }

                let primary_idx = if squint_filters.component.is_some() {
                    0
                } else {
                    sq_inf
                        .runs
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, r)| (r.result.n_taxa, r.result.n_sites))
                        .map(|(idx, _)| idx)
                        .unwrap_or(0)
                };
                let primary = sq_inf.runs[primary_idx].clone();
                if sq_inf.runs.len() > 1 {
                    squint_multi_runs = Some(sq_inf.runs);
                }
                (
                    primary.names,
                    Some(primary.materialized_seqs),
                    primary.alphabet_mode,
                    primary.k_states,
                    Vec::new(),
                    primary.result,
                )
            } else {
                if has_squint_flag {
                    eprintln!(
                        "Error: SQUINT slicing flags (--component/--squint-scale/--region/--taxa) \
                         require a SQUINT .hnex or .hdb input archive."
                    );
                    process::exit(1);
                }
                let input_text = String::from_utf8(raw_bytes).unwrap_or_else(|e| {
                    eprintln!("Error reading alignment '{fasta}': {e}");
                    process::exit(1);
                });
                if looks_like_csv_or_tsv_matrix(&input_text) {
                    reject_discrete_ignored_flags(
                        force_protein,
                        translate_coding,
                        no_coding,
                        no_mult_pen,
                        empirical_alpha,
                        window_spr,
                    );
                    let cm = parse_discrete_str(&input_text).unwrap_or_else(|e| {
                        eprintln!("Error reading discrete character matrix '{fasta}': {e}");
                        process::exit(1);
                    });
                    let (d_mode, lbl) = if cm.k_states <= 2 {
                        (DiscreteMode::Unordered, "binary")
                    } else {
                        (DiscreteMode::Ordered, "ordered")
                    };
                    engine.discrete_mode = Some(d_mode);
                    let r = infer_discrete_mdl(&engine, &cm, d_mode, starting_newick)
                        .unwrap_or_else(|e| {
                            eprintln!("Error running discrete BUSHWHACKER on '{fasta}': {e}");
                            process::exit(1);
                        });
                    let sym_seqs = discrete_matrix_to_symbol_seqs(&cm);
                    (
                        cm.names,
                        Some(sym_seqs),
                        lbl,
                        cm.k_states,
                        cm.feature_names,
                        r,
                    )
                } else {
                    let (nms, sqs) = parse_alignment_str(&input_text).unwrap_or_else(|e| {
                        eprintln!("Error reading alignment '{fasta}': {e}");
                        process::exit(1);
                    });
                    let alphabet_kind = detect_sequence_alphabet_kind(&sqs);
                    let is_prot =
                        force_protein || translate_coding || alphabet_kind == "protein";
                    if !is_prot && matches!(alphabet_kind, "binary" | "ordered") {
                        reject_discrete_ignored_flags(
                            force_protein,
                            translate_coding,
                            no_coding,
                            no_mult_pen,
                            empirical_alpha,
                            window_spr,
                        );
                        let cm = encode_discrete_sequences(&nms, &sqs).unwrap_or_else(|e| {
                            eprintln!("Error encoding discrete characters in '{fasta}': {e}");
                            process::exit(1);
                        });
                        let d_mode = if alphabet_kind == "ordered" {
                            DiscreteMode::Ordered
                        } else {
                            DiscreteMode::Unordered
                        };
                        engine.discrete_mode = Some(d_mode);
                        let r = infer_discrete_mdl(&engine, &cm, d_mode, starting_newick)
                            .unwrap_or_else(|e| {
                                eprintln!("Error running discrete BUSHWHACKER on '{fasta}': {e}");
                                process::exit(1);
                            });
                        (
                            cm.names,
                            Some(sqs),
                            alphabet_kind,
                            cm.k_states,
                            cm.feature_names,
                            r,
                        )
                    } else {
                        let r = if let Some((in_nwk, unrooted)) = starting_newick {
                            engine
                                .infer_with_starting_newick(&nms, &sqs, in_nwk, unrooted)
                                .unwrap_or_else(|e| {
                                    eprintln!(
                                        "Error contracting tree '{}' on '{fasta}': {e}",
                                        contract_tree.as_deref().unwrap_or_default()
                                    );
                                    process::exit(1);
                                })
                        } else {
                            engine.infer(&nms, &sqs).unwrap_or_else(|e| {
                                eprintln!("Error running BUSHWHACKER on '{fasta}': {e}");
                                process::exit(1);
                            })
                        };
                        let label = if translate_coding {
                            "translate"
                        } else if is_prot {
                            "protein"
                        } else {
                            "nucleotide"
                        };
                        let k = if is_prot { 20 } else { 4 };
                        (nms, Some(sqs), label, k, Vec::new(), r)
                    }
                }
            }
        };
    let print_single_summary = |r: &BushwhackerResult, lbl: &str, hdr_suffix: &str| {
        let one_to_one = lbl != "nucleotide";
        println!("{}", "=".repeat(78));
        println!(
            "BUSHWHACKER Summary: {}{}  (N={} taxa, L={} sites)",
            fasta, hdr_suffix, r.n_taxa, r.n_sites
        );
        println!("{}", "-".repeat(78));
        if let Some(ref sm) = r.squint_meta {
            let refined_splits: usize = sm
                .clade_refinements
                .iter()
                .map(|c| c.resolved_splits_added)
                .sum();
            let incomp_blocks = sm
                .clade_refinements
                .iter()
                .filter(|c| c.status == "incompatible_with_backbone")
                .count();
            println!(
                "  SQUINT Homology       : comp {}/{} (mode={}, scale={}, Global={}, CladeLocal={}, Private={})",
                sm.comp_id,
                sm.total_components,
                sm.squint_mode,
                sm.scale_policy,
                sm.n_global_cols,
                sm.n_clade_local_cols,
                sm.n_lineage_private_cols
            );
            if refined_splits > 0 || incomp_blocks > 0 {
                println!(
                    "  Clade-Local Refinement: +{} crown splits ({} guide-incompatible blocks rejected)",
                    refined_splits, incomp_blocks
                );
            }
            if !sm.polytomy_diagnostics.is_empty() {
                let n_sat = sm
                    .polytomy_diagnostics
                    .iter()
                    .filter(|d| d.classification == "horizon_saturated")
                    .count();
                let n_starved = sm.polytomy_diagnostics.len() - n_sat;
                println!(
                    "  Polytomy Diagnostics  : {} data-starved, {} horizon-saturated ({} bubbles)",
                    n_starved, n_sat, sm.horizon_bubbles_total
                );
            }
        }
        println!("  Raw Uncompressed DL   : {:12.1} nats", r.raw_uncompressed_nats);
        println!("  Star Tree MDL (Null)  : {:12.1} nats", r.star_tree_nats);
        println!(
            "  Induced Tree MDL      : {:12.1} nats  ({:.2}% of Star)",
            r.backbone_tree_nats,
            100.0 * r.backbone_tree_nats / r.star_tree_nats.max(1e-9)
        );
        println!(
            "  Induced Network MDL   : {:12.1} nats  ({:.2}% of Star)",
            r.full_graph_nats,
            100.0 * r.full_graph_nats / r.star_tree_nats.max(1e-9)
        );
        println!(
            "  Resolved Splits       : {:4} / {:4} binary splits ({} polytomy hubs)",
            r.n_internal_branches, r.max_binary_internal_branches, r.polytomy_nodes
        );
        println!("  Certified Shunts      : {:4}", r.shunts.len());
        for (idx, s) in r.shunts.iter().enumerate() {
            let codons: Vec<usize> = s
                .sites
                .iter()
                .map(|&x| if one_to_one { x + 1 } else { x / 3 + 1 })
                .collect();
            println!(
                "    [{}] {}  {} <-> {}  (+{:.2} nats, P={:.1}%, m={} sites, {}={:?})",
                idx + 1,
                s.mode,
                s.label_u,
                s.label_v,
                s.net_mdl_gain_nats,
                100.0 * s.posterior_prob,
                s.shared_mutations,
                match lbl {
                    "protein" | "translate" => "residues",
                    "nucleotide" => "codons",
                    _ => "features_1based",
                },
                codons
            );
        }
        println!("  Runtime               : {:.4} s", r.runtime_sec);
        println!("{}", "=".repeat(78));
    };

    if let Some(ref mruns) = squint_multi_runs {
        for cr in mruns {
            print_single_summary(
                &cr.result,
                cr.alphabet_mode,
                &format!(" [component {}]", cr.comp_id),
            );
        }
    } else {
        print_single_summary(&res, alphabet_label, "");
    }

    let formatted_newick_out = if let Some(ref mruns) = squint_multi_runs {
        mruns
            .iter()
            .map(|cr| format!("# Component {} (N={})\n{}", cr.comp_id, cr.result.n_taxa, cr.result.newick))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        res.newick.clone()
    };

    let formatted_binary_out = if let Some(ref mruns) = squint_multi_runs {
        mruns
            .iter()
            .map(|cr| format!("# Component {} (N={})\n{}", cr.comp_id, cr.result.n_taxa, cr.result.binary_newick))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        res.binary_newick.clone()
    };

    if let Some(nwk_path) = out_newick {
        fs::write(&nwk_path, format!("{formatted_newick_out}\n")).unwrap_or_else(|e| {
            eprintln!("Error writing Newick to '{nwk_path}': {e}");
            process::exit(1);
        });
        println!("Wrote Newick tree to: {nwk_path}");
    } else if out_compress.is_none() {
        println!("\nNewick Tree:\n{formatted_newick_out}");
    }

    if let Some(bin_path) = out_binary {
        fs::write(&bin_path, format!("{formatted_binary_out}\n")).unwrap_or_else(|e| {
            eprintln!("Error writing binary Newick to '{bin_path}': {e}");
            process::exit(1);
        });
        println!("Wrote strictly binary Newick tree to: {bin_path}");
    }

    if let Some(json_path) = out_json {
        let json_str = serialize_json(
            &res,
            &fasta,
            alphabet_label,
            k_states,
            &feature_names,
            squint_multi_runs.as_deref(),
            starts,
            seed,
        );
        fs::write(&json_path, json_str).unwrap_or_else(|e| {
            eprintln!("Error writing JSON to '{json_path}': {e}");
            process::exit(1);
        });
        println!("Wrote JSON report to: {json_path}");
    }

    if let Some(bwz_path) = out_compress {
        let Some(seqs) = seqs_opt else {
            eprintln!("Error: .bwz compression requires alignment or character-matrix input.");
            process::exit(1);
        };
        let (bwz_bytes, stats) =
            compress_alignment_to_bwz(&names, &seqs, &res).unwrap_or_else(|e| {
                eprintln!("Error compressing alignment to BWZ: {e}");
                process::exit(1);
            });
        fs::write(&bwz_path, &bwz_bytes).unwrap_or_else(|e| {
            eprintln!("Error writing BWZ archive to '{bwz_path}': {e}");
            process::exit(1);
        });
        println!(
            "Wrote lossless BWZ archive to: {bwz_path}\n  Sequence Payload : {:8} B ({:9.1} nats, {:5.1}x vs raw ASCII {:8} B)\n  Taxon Headers    : {:8} B\n  Total Archive    : {:8} B",
            stats.compressed_seq_bytes,
            stats.seq_mdl_nats,
            stats.raw_seq_bytes as f64 / stats.compressed_seq_bytes.max(1) as f64,
            stats.raw_seq_bytes,
            stats.compressed_header_bytes,
            stats.total_bwz_bytes
        );
    }
}

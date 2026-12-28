//! Deterministic byte-indexed Masonry Lattice Compiler and 3-phase Seam Localizer.
//!
//! Compiles raw UTF-8 text into three interlocked structural layers:
//! - **Green frames**: sentence-level spans soft-capped at `max_green_bytes`.
//! - **Pink chunks**: atomic word and punctuation spans capped at `max_pink_bytes`.
//! - **Blue bridges**: staggered interlocking spans between adjacent Pinks whose width
//!   adapts to corpus PMI (`TightStraddle` for high surprise, `WideCollocation` for
//!   high cohesion), while enforcing non-empty byte overlap between adjacent bridges.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

/// Default smoothing floor added to numerator and denominator in PMI estimation.
const PMI_EPS: f64 = 1e-6;

/// Embedding dimensionality used by [`SeamLocalizer`].
const SEAM_DIM: usize = 32;

/// Number of byte values in an ASCII/UTF-8 byte embedding table.
const BYTE_ALPHABET: usize = 256;

/// Fixed deterministic seed for the projection matrices in [`SeamLocalizer`].
const LOCALIZER_SEED: u64 = 0x4D41_534F_4E52_5901;

/// Gain applied by the top-down Green FiLM modulation so global context informs
/// bridges softly without drowning out local seam discrepancies.
const FILM_GAIN: f64 = 0.04;

/// Built-in English corpus giving `"pleased to"`, `"to announce"`, and
/// `"announce that"` high PMI while keeping `"we are"` and `"are very"` lower.
const DEMO_CORPUS: &[&str] = &[
    "we build reliable systems every single day.",
    "we run fast deterministic tests in parallel.",
    "we test every edge case before release.",
    "we ship clean code without external crates.",
    "we keep our memory layout compact and flat.",
    "we read raw bytes directly from storage.",
    "they are ready for the morning review.",
    "you are welcome to inspect the benchmark.",
    "these checks are clear and easy to follow.",
    "most bridges are small and tightly coupled.",
    "our results are stable across all seeds.",
    "some tokens are rare and surprising.",
    "it is very fast on local hardware.",
    "the layout is very clean and predictable.",
    "each frame stays very small in memory.",
    "the interface is very simple for callers.",
    "every seam stays very clear under load.",
    "we are happy with the current draft.",
    "the team is pleased to announce that release notes are live.",
    "organizers are pleased to announce that registration opens today.",
    "engineers are pleased to announce that benchmarks passed cleanly.",
    "maintainers are pleased to announce that version two ships soon.",
    "directors are pleased to announce that funding reached target.",
    "authors are pleased to announce that source code is published.",
    "the board is pleased to announce that audits found zero issues.",
    "partners are pleased to announce that testing starts monday.",
    "that detail matters more than expected.",
    "that check catches disjoint spans early.",
    "that signal spikes sharply at the seam.",
    "fn compile(text: &str) -> Lattice { let out = parse(text); out }",
    "fn verify(lat: &Lattice) -> Result<(), String> { lat.check() }",
    "let mut spans = Vec::new(); spans.push(next_span);",
];

/// Half-open byte span `[start, end)` indexing a UTF-8 buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteSpan {
    /// Inclusive start byte offset.
    pub start: usize,
    /// Exclusive end byte offset.
    pub end: usize,
}

impl ByteSpan {
    /// Creates a new half-open byte span `[start, end)`.
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Returns the span length in bytes (zero if `end <= start`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` when the span covers zero bytes.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    /// Returns the non-empty byte intersection of `self` and `other`, if any.
    #[must_use]
    pub const fn overlap(&self, other: &Self) -> Option<Self> {
        let start = if self.start > other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end < other.end {
            self.end
        } else {
            other.end
        };
        if start < end {
            Some(Self { start, end })
        } else {
            None
        }
    }

    /// Returns `true` when `self` completely encloses `other`.
    #[must_use]
    pub const fn contains_span(&self, other: &Self) -> bool {
        self.start <= other.start && other.end <= self.end
    }
}

impl fmt::Display for ByteSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}..{})", self.start, self.end)
    }
}

/// Structural regime chosen for a [`BlueBridge`] based on corpus PMI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BridgeKind {
    /// High-surprise seam (`PMI < tau`): slices across the crack between adjacent Pinks.
    TightStraddle,
    /// High-cohesion collocation (`PMI >= tau`): spans two or three full adjacent Pinks.
    WideCollocation,
}

impl fmt::Display for BridgeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TightStraddle => f.write_str("Tight"),
            Self::WideCollocation => f.write_str("Wide"),
        }
    }
}

/// Atomic word or punctuation span inside a [`GreenFrame`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinkChunk {
    /// Sequential chunk identifier matching its index in [`MasonryLattice::pinks`].
    pub id: usize,
    /// Byte span in [`MasonryLattice::text`].
    pub span: ByteSpan,
    /// Owning frame identifier.
    pub green_id: usize,
}

/// Staggered bridge spanning across adjacent [`PinkChunk`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct BlueBridge {
    /// Sequential bridge identifier matching its index in [`MasonryLattice::blues`].
    pub id: usize,
    /// Byte span in [`MasonryLattice::text`].
    pub span: ByteSpan,
    /// Bridge width regime selected by PMI threshold comparison.
    pub kind: BridgeKind,
    /// Corpus PMI score of the leading Pink pair for this bridge.
    pub pmi: f64,
    /// Sorted IDs of [`PinkChunk`]s overlapping this bridge.
    pub pink_ids: Vec<usize>,
    /// Owning frame identifier.
    pub green_id: usize,
}

/// Sentence-level frame grouping contiguous [`PinkChunk`]s and [`BlueBridge`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GreenFrame {
    /// Sequential frame identifier matching its index in [`MasonryLattice::greens`].
    pub id: usize,
    /// Byte span in [`MasonryLattice::text`].
    pub span: ByteSpan,
    /// Ordered IDs of child [`PinkChunk`]s.
    pub pink_ids: Vec<usize>,
    /// Ordered IDs of child [`BlueBridge`]s.
    pub blue_ids: Vec<usize>,
}

/// Compiled three-tier byte-indexed masonry lattice over an owned UTF-8 string.
#[derive(Debug, Clone, PartialEq)]
pub struct MasonryLattice {
    /// Source UTF-8 text indexed by all spans.
    pub text: String,
    /// Atomic word/punctuation chunks.
    pub pinks: Vec<PinkChunk>,
    /// Interlocking staggered bridges.
    pub blues: Vec<BlueBridge>,
    /// Sentence-level frames.
    pub greens: Vec<GreenFrame>,
}

impl MasonryLattice {
    /// Verifies byte bounds, UTF-8 char boundaries, full Pink coverage, and the
    /// hard interlock invariant (`c_{k+1} < d_k`) for every adjacent Blue pair.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string on the first violated invariant.
    pub fn verify_invariants(&self) -> Result<(), String> {
        let len = self.text.len();

        let check_span = |label: &str, id: usize, span: ByteSpan| -> Result<(), String> {
            if span.start > span.end {
                return Err(format!("{label} {id}: inverted span {span}"));
            }
            if span.is_empty() {
                return Err(format!("{label} {id}: empty span {span}"));
            }
            if span.end > len {
                return Err(format!(
                    "{label} {id}: span {span} exceeds text length {len}"
                ));
            }
            if !self.text.is_char_boundary(span.start) {
                return Err(format!(
                    "{label} {id}: start {} is not a UTF-8 char boundary",
                    span.start
                ));
            }
            if !self.text.is_char_boundary(span.end) {
                return Err(format!(
                    "{label} {id}: end {} is not a UTF-8 char boundary",
                    span.end
                ));
            }
            Ok(())
        };

        for (idx, green) in self.greens.iter().enumerate() {
            if green.id != idx {
                return Err(format!(
                    "green frame index mismatch: expected id {idx}, found {}",
                    green.id
                ));
            }
            check_span("green", green.id, green.span)?;

            if green.pink_ids.is_empty() {
                return Err(format!("green {}: contains no pink chunks", green.id));
            }
            if green.blue_ids.is_empty() {
                return Err(format!("green {}: contains no blue bridges", green.id));
            }

            // Validate child Pink references and containment.
            for &pid in &green.pink_ids {
                let pink = self
                    .pinks
                    .get(pid)
                    .ok_or_else(|| format!("green {}: invalid pink id {pid}", green.id))?;
                if pink.green_id != green.id {
                    return Err(format!(
                        "pink {pid}: green_id {} does not match owning green {}",
                        pink.green_id, green.id
                    ));
                }
                if !green.span.contains_span(&pink.span) {
                    return Err(format!(
                        "pink {pid}: span {} escapes green {} span {}",
                        pink.span, green.id, green.span
                    ));
                }
            }

            // Validate child Blue references and containment.
            for &bid in &green.blue_ids {
                let blue = self
                    .blues
                    .get(bid)
                    .ok_or_else(|| format!("green {}: invalid blue id {bid}", green.id))?;
                if blue.green_id != green.id {
                    return Err(format!(
                        "blue {bid}: green_id {} does not match owning green {}",
                        blue.green_id, green.id
                    ));
                }
                if !green.span.contains_span(&blue.span) {
                    return Err(format!(
                        "blue {bid}: span {} escapes green {} span {}",
                        blue.span, green.id, green.span
                    ));
                }
            }

            // Hard interlock invariant: every adjacent Blue pair must overlap strictly.
            for pair in green.blue_ids.windows(2) {
                let left = &self.blues[pair[0]];
                let right = &self.blues[pair[1]];
                if left.span.overlap(&right.span).is_none() || right.span.start >= left.span.end {
                    return Err(format!(
                        "green {}: disjoint adjacent blues {} {} and {} {} (violates c_{{k+1}} < d_k)",
                        green.id, left.id, left.span, right.id, right.span
                    ));
                }
            }
        }

        for (idx, pink) in self.pinks.iter().enumerate() {
            if pink.id != idx {
                return Err(format!(
                    "pink chunk index mismatch: expected id {idx}, found {}",
                    pink.id
                ));
            }
            check_span("pink", pink.id, pink.span)?;

            let green = self
                .greens
                .get(pink.green_id)
                .ok_or_else(|| format!("pink {}: invalid green id {}", pink.id, pink.green_id))?;

            let mut intervals: Vec<ByteSpan> = green
                .blue_ids
                .iter()
                .filter_map(|&bid| pink.span.overlap(&self.blues[bid].span))
                .collect();
            if intervals.is_empty() {
                return Err(format!(
                    "pink {} {}: not covered by any blue bridge in green {}",
                    pink.id, pink.span, green.id
                ));
            }

            // Confirm the union of overlapping Blue bridges covers 100% of this Pink's bytes.
            intervals.sort_by_key(|s| (s.start, s.end));
            let mut covered_until = pink.span.start;
            for seg in intervals {
                if seg.start > covered_until {
                    return Err(format!(
                        "pink {} {}: uncovered byte gap [{}..{})",
                        pink.id, pink.span, covered_until, seg.start
                    ));
                }
                if seg.end > covered_until {
                    covered_until = seg.end;
                }
            }
            if covered_until < pink.span.end {
                return Err(format!(
                    "pink {} {}: uncovered trailing bytes [{}..{})",
                    pink.id, pink.span, covered_until, pink.span.end
                ));
            }
        }

        for (idx, blue) in self.blues.iter().enumerate() {
            if blue.id != idx {
                return Err(format!(
                    "blue bridge index mismatch: expected id {idx}, found {}",
                    blue.id
                ));
            }
            check_span("blue", blue.id, blue.span)?;
            if blue.green_id >= self.greens.len() {
                return Err(format!(
                    "blue {}: invalid green id {}",
                    blue.id, blue.green_id
                ));
            }
            if blue.pink_ids.is_empty() {
                return Err(format!("blue {}: references no pink chunks", blue.id));
            }
            for &pid in &blue.pink_ids {
                if pid >= self.pinks.len() {
                    return Err(format!("blue {}: invalid pink id {pid}", blue.id));
                }
            }
        }

        Ok(())
    }

    /// Renders raw text, Green frames, staggered Blue bridge lanes, Pink boxes,
    /// and a PMI/overlap summary table as deterministic ASCII text.
    #[must_use]
    pub fn render_ascii_lattice(&self) -> String {
        let mut out = String::new();
        if self.greens.is_empty() {
            out.push_str("(empty lattice)\n");
            return out;
        }

        for green in &self.greens {
            let g_start_char = self.text[..green.span.start].chars().count();
            let frame_text = &self.text[green.span.start..green.span.end];
            let display_text: String = frame_text
                .chars()
                .map(|c| if c == '\n' { '↵' } else { c })
                .collect();
            let width = display_text.chars().count().max(1);

            let to_col = |byte_idx: usize| -> usize {
                let clamped = byte_idx.clamp(green.span.start, green.span.end);
                self.text[..clamped]
                    .chars()
                    .count()
                    .saturating_sub(g_start_char)
            };

            let _ = writeln!(
                out,
                "Green G{} {} (pinks={}, blues={})",
                green.id,
                green.span,
                green.pink_ids.len(),
                green.blue_ids.len()
            );
            let _ = writeln!(out, "  TEXT : {display_text}");

            // Green bracket bar.
            let g_bar = render_bracket_line(width, 0, width, format!("G{}", green.id).as_str());
            let _ = writeln!(out, "  GREEN: {g_bar}");

            // Pack overlapping Blue bridges into alternating horizontal lanes.
            let mut lanes: Vec<(usize, Vec<char>)> = Vec::new();
            for &bid in &green.blue_ids {
                let blue = &self.blues[bid];
                let c0 = to_col(blue.span.start);
                let c1 = to_col(blue.span.end).max(c0 + 1).min(width);
                let kind_ch = match blue.kind {
                    BridgeKind::TightStraddle => 'T',
                    BridgeKind::WideCollocation => 'W',
                };
                let label = format!("B{bid}:{kind_ch}");

                let lane_idx = lanes
                    .iter()
                    .position(|(last_end, _)| *last_end < c0)
                    .unwrap_or_else(|| {
                        lanes.push((0, vec![' '; width]));
                        lanes.len() - 1
                    });
                let (last_end, row) = &mut lanes[lane_idx];
                stamp_span(row, c0, c1, '=', '[', ']', &label);
                *last_end = c1;
            }
            for (lane_idx, (_, row)) in lanes.iter().enumerate() {
                let line: String = row.iter().collect();
                let _ = writeln!(out, "  BLUE{lane_idx}: {line}");
            }

            // Pink atomic boxes row (using two rows if adjacent Pinks touch directly).
            let mut pink_lanes: Vec<(usize, Vec<char>)> = Vec::new();
            for &pid in &green.pink_ids {
                let pink = &self.pinks[pid];
                let c0 = to_col(pink.span.start);
                let c1 = to_col(pink.span.end).max(c0 + 1).min(width);
                let lane_idx = pink_lanes
                    .iter()
                    .position(|(last_end, _)| *last_end <= c0)
                    .unwrap_or_else(|| {
                        pink_lanes.push((0, vec![' '; width]));
                        pink_lanes.len() - 1
                    });
                let (last_end, row) = &mut pink_lanes[lane_idx];
                stamp_pink(row, c0, c1, pid);
                *last_end = c1;
            }
            for (lane_idx, (_, row)) in pink_lanes.iter().enumerate() {
                let line: String = row.iter().collect();
                let _ = writeln!(out, "  PINK{lane_idx}: {line}");
            }

            // Per-bridge PMI and overlap summary.
            let _ = writeln!(
                out,
                "  {:<5} {:<11} {:<6} {:>7}  {:<24} {:>7}",
                "Blue", "Span", "Kind", "PMI", "Slice", "OvlPrev"
            );
            let mut prev_span: Option<ByteSpan> = None;
            for &bid in &green.blue_ids {
                let blue = &self.blues[bid];
                let ovl = prev_span
                    .and_then(|p| p.overlap(&blue.span))
                    .map_or(0, |s| s.len());
                let slice_text = escape_preview(&self.text[blue.span.start..blue.span.end]);
                let _ = writeln!(
                    out,
                    "  B{:<4} {:<11} {:<6} {:>+7.2}  {:<24} {:>6}B",
                    blue.id,
                    blue.span.to_string(),
                    blue.kind.to_string(),
                    blue.pmi,
                    slice_text,
                    ovl
                );
                prev_span = Some(blue.span);
            }
        }

        out
    }
}

/// Corpus-derived pointwise mutual information table over normalized Pink tokens.
#[derive(Debug, Clone)]
pub struct PmiTable {
    unigrams: BTreeMap<String, usize>,
    bigrams: BTreeMap<(String, String), usize>,
    total_unigrams: usize,
    total_bigrams: usize,
}

impl PmiTable {
    /// Builds a PMI table by counting lowercased Pink words and adjacent bigrams across `docs`.
    #[must_use]
    pub fn from_corpus(docs: &[&str]) -> Self {
        let mut unigrams: BTreeMap<String, usize> = BTreeMap::new();
        let mut bigrams: BTreeMap<(String, String), usize> = BTreeMap::new();
        let mut total_unigrams = 0usize;
        let mut total_bigrams = 0usize;

        for doc in docs {
            let tokens = tokenize_normalized_words(doc);
            for tok in &tokens {
                *unigrams.entry(tok.clone()).or_insert(0) += 1;
                total_unigrams += 1;
            }
            for pair in tokens.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                *bigrams.entry(key).or_insert(0) += 1;
                total_bigrams += 1;
            }
        }

        Self {
            unigrams,
            bigrams,
            total_unigrams,
            total_bigrams,
        }
    }

    /// Computes `ln((P(left, right) + eps) / (P(left) * P(right) + eps))`.
    #[must_use]
    pub fn pmi(&self, left: &str, right: &str) -> f64 {
        if self.total_unigrams == 0 || self.total_bigrams == 0 {
            return 0.0;
        }
        let l = normalize_token(left);
        let r = normalize_token(right);
        let c_l = *self.unigrams.get(&l).unwrap_or(&0) as f64;
        let c_r = *self.unigrams.get(&r).unwrap_or(&0) as f64;
        let c_lr = *self.bigrams.get(&(l, r)).unwrap_or(&0) as f64;

        let p_l = c_l / self.total_unigrams as f64;
        let p_r = c_r / self.total_unigrams as f64;
        let p_lr = c_lr / self.total_bigrams as f64;

        ((p_lr + PMI_EPS) / (p_l * p_r + PMI_EPS)).ln()
    }
}

/// Configuration parameters for [`MasonryCompiler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MasonryConfig {
    /// PMI threshold separating `TightStraddle` (`< tau`) from `WideCollocation` (`>= tau`).
    pub pmi_tau: f64,
    /// Maximum byte width for a single atomic [`PinkChunk`].
    pub max_pink_bytes: usize,
    /// Soft byte cap for a single sentence-level [`GreenFrame`].
    pub max_green_bytes: usize,
}

impl Default for MasonryConfig {
    fn default() -> Self {
        Self {
            pmi_tau: 1.5,
            max_pink_bytes: 24,
            max_green_bytes: 256,
        }
    }
}

/// Deterministic compiler turning raw UTF-8 strings into a [`MasonryLattice`].
#[derive(Debug, Clone)]
pub struct MasonryCompiler {
    table: PmiTable,
    config: MasonryConfig,
}

impl MasonryCompiler {
    /// Creates a new compiler backed by `table` and `config`.
    #[must_use]
    pub fn new(table: PmiTable, config: MasonryConfig) -> Self {
        Self { table, config }
    }

    /// Returns a reference to the backing [`PmiTable`].
    #[must_use]
    pub fn table(&self) -> &PmiTable {
        &self.table
    }

    /// Returns the compiler's [`MasonryConfig`].
    #[must_use]
    pub fn config(&self) -> MasonryConfig {
        self.config
    }

    /// Compiles `text` into a byte-indexed [`MasonryLattice`] satisfying all invariants.
    #[must_use]
    pub fn compile(&self, text: &str) -> MasonryLattice {
        let green_spans = split_green_spans(text, self.config.max_green_bytes.max(1));
        let mut greens = Vec::with_capacity(green_spans.len());
        let mut pinks: Vec<PinkChunk> = Vec::new();
        let mut blues: Vec<BlueBridge> = Vec::new();

        for g_span in green_spans {
            let green_id = greens.len();
            let frame_pink_spans =
                split_pink_spans(text, g_span, self.config.max_pink_bytes.max(1));
            if frame_pink_spans.is_empty() {
                continue;
            }

            let mut pink_ids = Vec::with_capacity(frame_pink_spans.len());
            for p_span in frame_pink_spans {
                let id = pinks.len();
                pinks.push(PinkChunk {
                    id,
                    span: p_span,
                    green_id,
                });
                pink_ids.push(id);
            }

            let blue_ids =
                self.build_blue_bridges(text, g_span, green_id, &pink_ids, &pinks, &mut blues);

            greens.push(GreenFrame {
                id: green_id,
                span: g_span,
                pink_ids,
                blue_ids,
            });
        }

        MasonryLattice {
            text: text.to_owned(),
            pinks,
            blues,
            greens,
        }
    }

    fn build_blue_bridges(
        &self,
        text: &str,
        green_span: ByteSpan,
        green_id: usize,
        pink_ids: &[usize],
        pinks: &[PinkChunk],
        blues: &mut Vec<BlueBridge>,
    ) -> Vec<usize> {
        if pink_ids.len() == 1 {
            let p = &pinks[pink_ids[0]];
            let id = blues.len();
            blues.push(BlueBridge {
                id,
                span: p.span,
                kind: BridgeKind::WideCollocation,
                pmi: 0.0,
                pink_ids: vec![p.id],
                green_id,
            });
            return vec![id];
        }

        let n = pink_ids.len();
        let pair_pmis: Vec<f64> = (0..n - 1)
            .map(|i| {
                let left = &text[pinks[pink_ids[i]].span.start..pinks[pink_ids[i]].span.end];
                let right =
                    &text[pinks[pink_ids[i + 1]].span.start..pinks[pink_ids[i + 1]].span.end];
                self.table.pmi(left, right)
            })
            .collect();

        let start_idx = blues.len();
        let mut frame_blue_ids = Vec::with_capacity(n - 1);

        for i in 0..n - 1 {
            let p_left = &pinks[pink_ids[i]];
            let p_right = &pinks[pink_ids[i + 1]];
            let pmi = pair_pmis[i];
            let is_wide = pmi >= self.config.pmi_tau;

            let (kind, start, end) = if is_wide {
                // Widen up to 3 Pinks when the following pair is also high-PMI.
                let end_idx = if i + 2 < n && pair_pmis[i + 1] >= self.config.pmi_tau {
                    i + 2
                } else {
                    i + 1
                };
                (
                    BridgeKind::WideCollocation,
                    p_left.span.start,
                    pinks[pink_ids[end_idx]].span.end,
                )
            } else {
                // Tight straddle slices across the crack between P_i and P_{i+1}.
                // Pin outer edges on the first and last pairs so every Pink byte is covered.
                let s = if i == 0 {
                    p_left.span.start
                } else {
                    trailing_half_start(text, p_left.span)
                };
                let e = if i + 1 == n - 1 {
                    p_right.span.end
                } else {
                    leading_half_end(text, p_right.span)
                };
                (BridgeKind::TightStraddle, s, e)
            };

            let id = blues.len();
            blues.push(BlueBridge {
                id,
                span: ByteSpan::new(start, end.max(start)),
                kind,
                pmi,
                pink_ids: Vec::new(),
                green_id,
            });
            frame_blue_ids.push(id);
        }

        // Enforce exact outer coverage of first and last Pink bytes inside the Green frame.
        let first_pink = &pinks[pink_ids[0]];
        if blues[start_idx].span.start > first_pink.span.start {
            blues[start_idx].span.start = first_pink.span.start;
        }
        let last_blue_idx = blues.len() - 1;
        let last_pink = &pinks[pink_ids[n - 1]];
        if blues[last_blue_idx].span.end < last_pink.span.end {
            blues[last_blue_idx].span.end = last_pink.span.end;
        }

        // Enforce Hard Interlock Invariant: c_{k+1} < d_k for every adjacent Blue pair.
        for offset in 0..frame_blue_ids.len().saturating_sub(1) {
            let left_idx = frame_blue_ids[offset];
            let right_idx = frame_blue_ids[offset + 1];
            enforce_adjacent_overlap(text, green_span, &mut blues[left_idx..=right_idx]);
        }

        // Also guarantee every byte of every Pink is covered by the union of frame Blues.
        for &pid in pink_ids {
            let p_span = pinks[pid].span;
            let any_full = frame_blue_ids
                .iter()
                .any(|&bid| blues[bid].span.contains_span(&p_span));
            if !any_full {
                let covering = frame_blue_ids
                    .iter()
                    .copied()
                    .filter(|&bid| blues[bid].span.overlap(&p_span).is_some())
                    .collect::<Vec<_>>();
                if covering.is_empty() {
                    if let Some(&nearest) = frame_blue_ids
                        .iter()
                        .min_by_key(|&&bid| span_distance(blues[bid].span, p_span))
                    {
                        blues[nearest].span.start = blues[nearest].span.start.min(p_span.start);
                        blues[nearest].span.end = blues[nearest].span.end.max(p_span.end);
                    }
                } else {
                    let mut left_most = covering[0];
                    let mut right_most = covering[0];
                    for &bid in &covering {
                        if blues[bid].span.start < blues[left_most].span.start {
                            left_most = bid;
                        }
                        if blues[bid].span.end > blues[right_most].span.end {
                            right_most = bid;
                        }
                    }
                    blues[left_most].span.start = blues[left_most].span.start.min(p_span.start);
                    blues[right_most].span.end = blues[right_most].span.end.max(p_span.end);
                    // Close any interior hole inside the Pink by extending the preceding overlapping bridge.
                    for pair in covering.windows(2) {
                        let a = pair[0];
                        let b = pair[1];
                        if blues[a].span.end < blues[b].span.start {
                            blues[a].span.end =
                                ceil_char_boundary(text, blues[b].span.start.saturating_add(1))
                                    .min(green_span.end);
                        }
                    }
                }
            }
        }

        // Re-verify adjacent interlock after any gap repair and populate pink_ids.
        for offset in 0..frame_blue_ids.len().saturating_sub(1) {
            let left_idx = frame_blue_ids[offset];
            let right_idx = frame_blue_ids[offset + 1];
            enforce_adjacent_overlap(text, green_span, &mut blues[left_idx..=right_idx]);
        }

        for &bid in &frame_blue_ids {
            let b_span = blues[bid].span;
            blues[bid].pink_ids = pink_ids
                .iter()
                .copied()
                .filter(|&pid| pinks[pid].span.overlap(&b_span).is_some())
                .collect();
        }

        frame_blue_ids
    }
}

/// Pure-Rust deterministic 3-phase seam discrepancy localizer.
///
/// Implements:
/// 1. Bottom-Up Lift: byte-encoded Pink spans pooled with left/core/right role weights
///    into Blue bridges, then averaged into Green frames.
/// 2. Top-Down Green FiLM: gentle affine modulation of each Blue bridge by its Green frame.
/// 3. Horizontal Seam Negotiation: discrepancy vector `Δ_{k,k+1} = W_R b_k - W_L b_{k+1}`.
#[derive(Debug, Clone)]
pub struct SeamLocalizer {
    byte_emb: Box<[[f64; SEAM_DIM]; BYTE_ALPHABET]>,
    w_role_left: Box<[[f64; SEAM_DIM]; SEAM_DIM]>,
    w_role_core: Box<[[f64; SEAM_DIM]; SEAM_DIM]>,
    w_role_right: Box<[[f64; SEAM_DIM]; SEAM_DIM]>,
    w_film_gamma: Box<[[f64; SEAM_DIM]; SEAM_DIM]>,
    w_film_beta: Box<[[f64; SEAM_DIM]; SEAM_DIM]>,
    w_seam_right: Box<[[f64; SEAM_DIM]; SEAM_DIM]>,
    w_seam_left: Box<[[f64; SEAM_DIM]; SEAM_DIM]>,
}

impl Default for SeamLocalizer {
    fn default() -> Self {
        Self::new(LOCALIZER_SEED)
    }
}

impl SeamLocalizer {
    /// Constructs a deterministic localizer from `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut rng = DeterministicRng::new(seed);
        let scale = 1.0 / (SEAM_DIM as f64).sqrt();

        let mut byte_emb = Box::new([[0.0; SEAM_DIM]; BYTE_ALPHABET]);
        for row in byte_emb.iter_mut() {
            for val in row.iter_mut() {
                *val = rng.next_signed() * scale;
            }
        }

        let init_mat = |rng: &mut DeterministicRng| -> Box<[[f64; SEAM_DIM]; SEAM_DIM]> {
            let mut m = Box::new([[0.0; SEAM_DIM]; SEAM_DIM]);
            for row in m.iter_mut() {
                for val in row.iter_mut() {
                    *val = rng.next_signed() * scale;
                }
            }
            m
        };

        let w_role_left = init_mat(&mut rng);
        let w_role_core = init_mat(&mut rng);
        let w_role_right = init_mat(&mut rng);
        let w_film_gamma = init_mat(&mut rng);
        let w_film_beta = init_mat(&mut rng);
        let w_seam_right = init_mat(&mut rng);
        let w_seam_left = init_mat(&mut rng);

        Self {
            byte_emb,
            w_role_left,
            w_role_core,
            w_role_right,
            w_film_gamma,
            w_film_beta,
            w_seam_right,
            w_seam_left,
        }
    }

    /// Computes per-seam discrepancy vectors `Δ_{k,k+1} = W_R b_k - W_L b_{k+1}`
    /// across every adjacent Blue pair in the lattice.
    #[must_use]
    pub fn compute_seam_deltas(&self, lattice: &MasonryLattice) -> Vec<(usize, [f64; SEAM_DIM])> {
        let bytes = lattice.text.as_bytes();
        let pink_vecs: Vec<[f64; SEAM_DIM]> = lattice
            .pinks
            .iter()
            .map(|p| self.encode_bytes(&bytes[p.span.start..p.span.end]))
            .collect();

        let mut seams = Vec::new();
        for green in &lattice.greens {
            if green.blue_ids.len() < 2 {
                continue;
            }

            // Phase 1: Bottom-Up Lift (Pink -> Blue with left/core/right role weights).
            let mut blue_vecs = Vec::with_capacity(green.blue_ids.len());
            let mut green_sum = [0.0; SEAM_DIM];

            for &bid in &green.blue_ids {
                let blue = &lattice.blues[bid];
                let mut left_pool = [0.0; SEAM_DIM];
                let mut core_pool = [0.0; SEAM_DIM];
                let mut right_pool = [0.0; SEAM_DIM];
                let mut w_l_sum = 0.0;
                let mut w_c_sum = 0.0;
                let mut w_r_sum = 0.0;

                let b_len = blue.span.len().max(1) as f64;
                for &pid in &blue.pink_ids {
                    let p_span = lattice.pinks[pid].span;
                    if let Some(ovl) = blue.span.overlap(&p_span) {
                        let center = 0.5 * ((ovl.start + ovl.end) as f64) - blue.span.start as f64;
                        let t = (center / b_len).clamp(0.0, 1.0);
                        let wl = (1.0 - t).powi(2);
                        let wr = t.powi(2);
                        let wc = 1.0 - (2.0 * t - 1.0).abs();
                        let p_vec = &pink_vecs[pid];
                        for d in 0..SEAM_DIM {
                            left_pool[d] += wl * p_vec[d];
                            core_pool[d] += wc * p_vec[d];
                            right_pool[d] += wr * p_vec[d];
                        }
                        w_l_sum += wl;
                        w_c_sum += wc;
                        w_r_sum += wr;
                    }
                }

                normalize_weighted(&mut left_pool, w_l_sum);
                normalize_weighted(&mut core_pool, w_c_sum);
                normalize_weighted(&mut right_pool, w_r_sum);

                let pl = mat_vec(&self.w_role_left, &left_pool);
                let pc = mat_vec(&self.w_role_core, &core_pool);
                let pr = mat_vec(&self.w_role_right, &right_pool);
                let mut b_vec = [0.0; SEAM_DIM];
                for d in 0..SEAM_DIM {
                    b_vec[d] = (pl[d] + pc[d] + pr[d]).tanh();
                    green_sum[d] += b_vec[d];
                }
                blue_vecs.push(b_vec);
            }

            let inv_n = 1.0 / blue_vecs.len() as f64;
            let mut green_vec = [0.0; SEAM_DIM];
            for d in 0..SEAM_DIM {
                green_vec[d] = green_sum[d] * inv_n;
            }

            // Phase 2: Top-Down Green FiLM modulation.
            let gamma_raw = mat_vec(&self.w_film_gamma, &green_vec);
            let beta_raw = mat_vec(&self.w_film_beta, &green_vec);
            for b_vec in &mut blue_vecs {
                for d in 0..SEAM_DIM {
                    let gamma = 1.0 + FILM_GAIN * gamma_raw[d].tanh();
                    let beta = FILM_GAIN * beta_raw[d].tanh();
                    b_vec[d] = gamma * b_vec[d] + beta;
                }
            }

            // Phase 3: Horizontal Seam Negotiation Δ_{k,k+1} = W_R b_k - W_L b_{k+1}.
            for k in 0..blue_vecs.len() - 1 {
                let left_proj = mat_vec(&self.w_seam_right, &blue_vecs[k]);
                let right_proj = mat_vec(&self.w_seam_left, &blue_vecs[k + 1]);
                let mut delta = [0.0; SEAM_DIM];
                for d in 0..SEAM_DIM {
                    delta[d] = left_proj[d] - right_proj[d];
                }
                seams.push((green.blue_ids[k], delta));
            }
        }

        seams
    }

    /// Returns per-seam discrepancy shift `||Δ_pert - Δ_clean||_2` keyed by left Blue bridge ID.
    #[must_use]
    pub fn measure_perturbation_strain(
        &self,
        lattice_clean: &MasonryLattice,
        lattice_perturbed: &MasonryLattice,
    ) -> Vec<(usize, f64)> {
        let clean = self.compute_seam_deltas(lattice_clean);
        let pert = self.compute_seam_deltas(lattice_perturbed);

        clean
            .iter()
            .zip(pert.iter())
            .map(|((seam_id, d_clean), (_, d_pert))| {
                let sq_sum: f64 = d_clean
                    .iter()
                    .zip(d_pert.iter())
                    .map(|(a, b)| {
                        let diff = b - a;
                        diff * diff
                    })
                    .sum();
                (*seam_id, sq_sum.sqrt())
            })
            .collect()
    }

    fn encode_bytes(&self, bytes: &[u8]) -> [f64; SEAM_DIM] {
        let mut acc = [0.0; SEAM_DIM];
        if bytes.is_empty() {
            return acc;
        }
        for (pos, &b) in bytes.iter().enumerate() {
            let emb = &self.byte_emb[usize::from(b)];
            let pos_f = (pos + 1) as f64;
            for (d, out) in acc.iter_mut().enumerate() {
                let freq = 1.0 / (1.0 + 0.15 * d as f64);
                let phase = (pos_f * freq).cos();
                *out += emb[d] * (1.0 + 0.5 * phase);
            }
        }
        l2_normalize(&mut acc);
        acc
    }
}

/// Runs the built-in CLI demonstration for `--masonry` and returns the formatted report.
#[must_use]
pub fn run_masonry_demo() -> String {
    let table = PmiTable::from_corpus(DEMO_CORPUS);
    let compiler = MasonryCompiler::new(table, MasonryConfig::default());
    let localizer = SeamLocalizer::default();

    let mut out = String::new();
    let _ = writeln!(out, "=== Masonry Lattice Compiler & Seam Localizer ===");

    // 1. User sketch sentence.
    let sketch = "We are very pleased to announce that yo";
    let sketch_lattice = compiler.compile(sketch);
    sketch_lattice
        .verify_invariants()
        .expect("sketch lattice invariants must hold");
    let _ = writeln!(out, "\n--- 1. Sketch Sentence (PMI-Adaptive Bridges) ---");
    out.push_str(&sketch_lattice.render_ascii_lattice());
    let _ = writeln!(out, "Invariants: PASS");

    // 2. Multi-sentence code/prose sample.
    let sample = "We build fast systems! Does PMI split? fn compile(x: &str) -> usize { x.len() }";
    let sample_lattice = compiler.compile(sample);
    sample_lattice
        .verify_invariants()
        .expect("multi-sentence lattice invariants must hold");
    let _ = writeln!(out, "\n--- 2. Multi-Sentence Prose + Code Sample ---");
    out.push_str(&sample_lattice.render_ascii_lattice());
    let _ = writeln!(out, "Invariants: PASS");

    // 3. Test 3: Local Strain Localization ("pleased" -> "shocked").
    let perturbed_text = "We are very shocked to announce that yo";
    let perturbed_lattice = compiler.compile(perturbed_text);
    perturbed_lattice
        .verify_invariants()
        .expect("perturbed lattice invariants must hold");
    let shifts = localizer.measure_perturbation_strain(&sketch_lattice, &perturbed_lattice);

    let _ = writeln!(
        out,
        "\n--- 3. Test 3: Local Strain Localization (\"pleased\" -> \"shocked\") ---"
    );
    let _ = writeln!(
        out,
        "  {:<12} {:<16} {:>12}  Touches \"pleased\"?",
        "Seam", "Bridges", "Shift L2"
    );
    let target_span = ByteSpan::new(12, 19); // "pleased" / "shocked"
    for &(left_bid, shift) in &shifts {
        let right_bid = left_bid + 1;
        let touches = sketch_lattice.blues[left_bid]
            .span
            .overlap(&target_span)
            .is_some()
            || sketch_lattice.blues[right_bid]
                .span
                .overlap(&target_span)
                .is_some();
        let bar_len = (shift * 30.0).round().clamp(0.0, 40.0) as usize;
        let bar = "#".repeat(bar_len);
        let tag = if touches { "COVERING" } else { "distant" };
        let _ = writeln!(
            out,
            "  S{left_bid}->{right_bid:<7} B{left_bid}∩B{right_bid:<11} {:>12.5}  {tag:<9} {bar}",
            shift
        );
    }

    out
}

/// Small deterministic SplitMix64 generator used exclusively for localizer matrices.
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f64 {
        let unit = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * unit - 1.0
    }
}

fn mat_vec(mat: &[[f64; SEAM_DIM]; SEAM_DIM], vec: &[f64; SEAM_DIM]) -> [f64; SEAM_DIM] {
    let mut out = [0.0; SEAM_DIM];
    for (dst, row) in out.iter_mut().zip(mat.iter()) {
        let mut sum = 0.0;
        for (a, b) in row.iter().zip(vec.iter()) {
            sum += a * b;
        }
        *dst = sum;
    }
    out
}

fn normalize_weighted(vec: &mut [f64; SEAM_DIM], weight_sum: f64) {
    if weight_sum > 1e-12 {
        let inv = 1.0 / weight_sum;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

fn l2_normalize(vec: &mut [f64; SEAM_DIM]) {
    let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

fn normalize_token(tok: &str) -> String {
    tok.chars().flat_map(char::to_lowercase).collect()
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn tokenize_normalized_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, c) in text.char_indices() {
        if is_word_char(c) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            words.push(normalize_token(&text[s..idx]));
        }
    }
    if let Some(s) = start {
        words.push(normalize_token(&text[s..]));
    }
    words
}

fn split_green_spans(text: &str, max_green_bytes: usize) -> Vec<ByteSpan> {
    let mut raw_segments = Vec::new();
    let mut seg_start = 0usize;

    for (idx, c) in text.char_indices() {
        if matches!(c, '.' | '!' | '?' | '\n') {
            let seg_end = idx + c.len_utf8();
            if let Some(trimmed) = trim_span(text, ByteSpan::new(seg_start, seg_end)) {
                raw_segments.push(trimmed);
            }
            seg_start = seg_end;
        }
    }
    if seg_start < text.len() {
        if let Some(trimmed) = trim_span(text, ByteSpan::new(seg_start, text.len())) {
            raw_segments.push(trimmed);
        }
    }

    let mut out = Vec::new();
    for seg in raw_segments {
        split_green_cap(text, seg, max_green_bytes, &mut out);
    }
    out
}

fn split_green_cap(text: &str, span: ByteSpan, max_bytes: usize, out: &mut Vec<ByteSpan>) {
    let mut cur = span.start;
    while cur < span.end {
        while cur < span.end {
            let ch = text[cur..].chars().next().expect("cur < span.end");
            if ch.is_whitespace() {
                cur += ch.len_utf8();
            } else {
                break;
            }
        }
        if cur >= span.end {
            break;
        }
        if span.end - cur <= max_bytes {
            if let Some(trimmed) = trim_span(text, ByteSpan::new(cur, span.end)) {
                out.push(trimmed);
            }
            break;
        }

        let target = floor_char_boundary(text, cur + max_bytes).min(span.end);
        let mut last_ws = None;
        for (rel, c) in text[cur..target].char_indices() {
            if c.is_whitespace() {
                last_ws = Some(cur + rel);
            }
        }

        let cut = if let Some(ws) = last_ws {
            ws
        } else {
            // Single word exceeds max_bytes: split safely on a UTF-8 char boundary.
            let next_after_cur = cur + text[cur..].chars().next().expect("cur < end").len_utf8();
            target.max(next_after_cur).min(span.end)
        };

        if let Some(trimmed) = trim_span(text, ByteSpan::new(cur, cut)) {
            out.push(trimmed);
        }
        cur = cut;
    }
}

fn split_pink_spans(text: &str, green: ByteSpan, max_pink_bytes: usize) -> Vec<ByteSpan> {
    let mut out = Vec::new();
    let slice = &text[green.start..green.end];
    let mut iter = slice.char_indices().peekable();

    while let Some((rel_start, ch)) = iter.next() {
        if ch.is_whitespace() {
            continue;
        }
        let abs_start = green.start + rel_start;
        if is_word_char(ch) {
            let mut abs_end = abs_start + ch.len_utf8();
            while let Some(&(next_rel, next_ch)) = iter.peek() {
                if is_word_char(next_ch) {
                    abs_end = green.start + next_rel + next_ch.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }
            push_subsplit_pinks(
                text,
                ByteSpan::new(abs_start, abs_end),
                max_pink_bytes,
                &mut out,
            );
        } else {
            let abs_end = abs_start + ch.len_utf8();
            out.push(ByteSpan::new(abs_start, abs_end));
        }
    }

    out
}

fn push_subsplit_pinks(text: &str, span: ByteSpan, max_bytes: usize, out: &mut Vec<ByteSpan>) {
    let mut cur = span.start;
    while cur < span.end {
        if span.end - cur <= max_bytes {
            out.push(ByteSpan::new(cur, span.end));
            break;
        }
        let mut end = cur;
        for (rel, ch) in text[cur..span.end].char_indices() {
            let cand = cur + rel + ch.len_utf8();
            if cand - cur > max_bytes && end > cur {
                break;
            }
            end = cand;
            if end - cur >= max_bytes {
                break;
            }
        }
        out.push(ByteSpan::new(cur, end));
        cur = end;
    }
}

fn trim_span(text: &str, span: ByteSpan) -> Option<ByteSpan> {
    let mut start = span.start;
    let mut end = span.end;
    while start < end {
        let ch = text[start..end].chars().next()?;
        if ch.is_whitespace() {
            start += ch.len_utf8();
        } else {
            break;
        }
    }
    while end > start {
        let ch = text[start..end].chars().next_back()?;
        if ch.is_whitespace() {
            end -= ch.len_utf8();
        } else {
            break;
        }
    }
    if start < end {
        Some(ByteSpan::new(start, end))
    } else {
        None
    }
}

fn trailing_half_start(text: &str, span: ByteSpan) -> usize {
    let mid = span.start + span.len() / 2;
    let floored = floor_char_boundary(text, mid);
    if floored >= span.end {
        prev_char_boundary(text, span.end).max(span.start)
    } else {
        floored.max(span.start)
    }
}

fn leading_half_end(text: &str, span: ByteSpan) -> usize {
    let mid = span.start + span.len().div_ceil(2);
    let ceiled = ceil_char_boundary(text, mid).min(span.end);
    if ceiled <= span.start {
        next_char_boundary(text, span.start).min(span.end)
    } else {
        ceiled
    }
}

fn enforce_adjacent_overlap(text: &str, green_span: ByteSpan, pair: &mut [BlueBridge]) {
    if pair.len() != 2 {
        return;
    }
    if pair[1].span.start < pair[0].span.end && pair[0].span.start < pair[1].span.end {
        return;
    }
    // Advance the left bridge's end past the right bridge's start when possible.
    if pair[0].span.end <= pair[1].span.start {
        let target_end = next_char_boundary(text, pair[1].span.start).min(green_span.end);
        pair[0].span.end = pair[0].span.end.max(target_end);
    }
    // If still disjoint (e.g., right starts at the very end of a 1-char frame), pull right start back.
    if pair[1].span.start >= pair[0].span.end {
        let target_start = prev_char_boundary(text, pair[0].span.end).max(green_span.start);
        pair[1].span.start = pair[1].span.start.min(target_start);
    }
}

fn span_distance(a: ByteSpan, b: ByteSpan) -> usize {
    if a.end < b.start {
        b.start - a.end
    } else {
        a.start.saturating_sub(b.end)
    }
}

fn floor_char_boundary(text: &str, mut idx: usize) -> usize {
    idx = idx.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(text: &str, mut idx: usize) -> usize {
    idx = idx.min(text.len());
    while idx < text.len() && !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn prev_char_boundary(text: &str, idx: usize) -> usize {
    let mut p = idx.min(text.len()).saturating_sub(1);
    while p > 0 && !text.is_char_boundary(p) {
        p -= 1;
    }
    p
}

fn next_char_boundary(text: &str, idx: usize) -> usize {
    if idx >= text.len() {
        return text.len();
    }
    let mut n = idx + 1;
    while n < text.len() && !text.is_char_boundary(n) {
        n += 1;
    }
    n
}

fn render_bracket_line(width: usize, start: usize, end: usize, label: &str) -> String {
    let mut row = vec![' '; width];
    stamp_span(&mut row, start, end, '-', '[', ']', label);
    row.into_iter().collect()
}

fn stamp_span(
    row: &mut [char],
    start: usize,
    end: usize,
    fill: char,
    left: char,
    right: char,
    label: &str,
) {
    if row.is_empty() || start >= row.len() {
        return;
    }
    let end = end.min(row.len()).max(start + 1);
    for slot in &mut row[start..end] {
        *slot = fill;
    }
    row[start] = left;
    row[end - 1] = right;
    let inner = end.saturating_sub(start + 2);
    if inner > 0 && label.chars().count() <= inner {
        let lbl_len = label.chars().count();
        let offset = start + 1 + (inner - lbl_len) / 2;
        for (i, ch) in label.chars().enumerate() {
            row[offset + i] = ch;
        }
    }
}

fn stamp_pink(row: &mut [char], start: usize, end: usize, id: usize) {
    if row.is_empty() || start >= row.len() {
        return;
    }
    let end = end.min(row.len()).max(start + 1);
    if end - start == 1 {
        row[start] = '|';
        return;
    }
    for slot in &mut row[start..end] {
        *slot = '_';
    }
    row[start] = '|';
    row[end - 1] = '|';
    let inner = end - start - 2;
    let lbl = format!("{id}");
    if inner >= lbl.len() {
        let offset = start + 1 + (inner - lbl.len()) / 2;
        for (i, ch) in lbl.chars().enumerate() {
            row[offset + i] = ch;
        }
    }
}

fn escape_preview(slice: &str) -> String {
    let mut out = String::new();
    for c in slice.chars() {
        if c == '\n' {
            out.push('↵');
        } else {
            out.push(c);
        }
        if out.chars().count() >= 22 {
            out.push('…');
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_compiler() -> MasonryCompiler {
        MasonryCompiler::new(PmiTable::from_corpus(DEMO_CORPUS), MasonryConfig::default())
    }

    #[test]
    fn masonry_sketch_sentence_reproduces_tight_and_wide_interlocking_bridges() {
        let compiler = demo_compiler();
        let text = "We are very pleased to announce that yo";
        let lattice = compiler.compile(text);

        assert!(
            lattice.verify_invariants().is_ok(),
            "invariant check failed: {:?}",
            lattice.verify_invariants()
        );
        assert_eq!(lattice.greens.len(), 1, "expected single green frame");

        let tight_count = lattice
            .blues
            .iter()
            .filter(|b| b.kind == BridgeKind::TightStraddle)
            .count();
        let wide_count = lattice
            .blues
            .iter()
            .filter(|b| b.kind == BridgeKind::WideCollocation)
            .count();
        assert!(
            tight_count >= 2,
            "expected at least 2 TightStraddle bridges, got {tight_count}"
        );
        assert!(
            wide_count >= 2,
            "expected at least 2 WideCollocation bridges, got {wide_count}"
        );

        for pair in lattice.greens[0].blue_ids.windows(2) {
            let left = &lattice.blues[pair[0]];
            let right = &lattice.blues[pair[1]];
            assert!(
                right.span.start < left.span.end && left.span.overlap(&right.span).is_some(),
                "bridges {} {} and {} {} must overlap strictly",
                left.id,
                left.span,
                right.id,
                right.span
            );
        }
    }

    #[test]
    fn masonry_handles_unicode_punctuation_and_long_words_safely() {
        let compiler = MasonryCompiler::new(
            PmiTable::from_corpus(DEMO_CORPUS),
            MasonryConfig {
                pmi_tau: 1.5,
                max_pink_bytes: 12,
                max_green_bytes: 64,
            },
        );
        let text =
            "Café résumé — naïve! 超長い複合語テストが動きます。supercalifragilisticexpialidocious?\n🚀";
        let lattice = compiler.compile(text);

        assert!(
            lattice.verify_invariants().is_ok(),
            "unicode lattice failed invariants: {:?}",
            lattice.verify_invariants()
        );
        assert!(lattice.greens.len() >= 3, "expected multiple green frames");
        for pink in &lattice.pinks {
            assert!(
                pink.span.len() <= 12,
                "pink {} span {} exceeded max_pink_bytes=12",
                pink.id,
                pink.span
            );
            assert!(
                text.is_char_boundary(pink.span.start) && text.is_char_boundary(pink.span.end),
                "pink {} split mid-codepoint",
                pink.id
            );
        }
    }

    #[test]
    fn masonry_local_strain_localization_spikes_on_covering_bridges_only() {
        let compiler = demo_compiler();
        let localizer = SeamLocalizer::default();

        let clean = compiler.compile("We are very pleased to announce that yo");
        let perturbed = compiler.compile("We are very shocked to announce that yo");
        assert!(clean.verify_invariants().is_ok());
        assert!(perturbed.verify_invariants().is_ok());

        let target_word = ByteSpan::new(12, 19); // "pleased" / "shocked"
        let shifts = localizer.measure_perturbation_strain(&clean, &perturbed);
        assert!(!shifts.is_empty(), "expected at least one seam");

        let mut covering = Vec::new();
        let mut distant = Vec::new();
        for &(left_bid, shift) in &shifts {
            let right_bid = left_bid + 1;
            let touches = clean.blues[left_bid].span.overlap(&target_word).is_some()
                || clean.blues[right_bid].span.overlap(&target_word).is_some();
            if touches {
                covering.push(shift);
            } else {
                distant.push(shift);
            }
        }

        assert!(
            !covering.is_empty() && !distant.is_empty(),
            "expected both covering and distant seams"
        );
        let min_covering = covering.iter().copied().fold(f64::INFINITY, f64::min);
        let max_distant = distant.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            min_covering >= 5.0 * max_distant,
            "expected covering seam shift ({min_covering:.5}) >= 5x distant ({max_distant:.5}); shifts={shifts:?}"
        );
    }

    #[test]
    fn masonry_ascii_visualizer_renders_all_three_tiers() {
        let compiler = demo_compiler();
        let lattice = compiler.compile("We are very pleased to announce that yo");
        let rendered = lattice.render_ascii_lattice();

        assert!(rendered.contains("TEXT :"), "missing text row");
        assert!(rendered.contains("GREEN:"), "missing green tier");
        assert!(rendered.contains("BLUE0:"), "missing blue tier");
        assert!(rendered.contains("PINK0:"), "missing pink tier");
        assert!(rendered.contains("Tight"), "missing Tight bridge summary");
        assert!(rendered.contains("Wide"), "missing Wide bridge summary");
    }

    #[test]
    fn masonry_empty_and_single_word_frames_pass_invariants() {
        let compiler = demo_compiler();

        let empty = compiler.compile("   \n  ");
        assert!(empty.greens.is_empty());
        assert!(empty.verify_invariants().is_ok());

        let single = compiler.compile("Hello");
        assert_eq!(single.greens.len(), 1);
        assert_eq!(single.pinks.len(), 1);
        assert_eq!(single.blues.len(), 1);
        assert!(single.verify_invariants().is_ok());
    }
}

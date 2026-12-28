use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::bench::{audit_rig_physics, PhysicalAudit};
use crate::homeostat::Regime;
use crate::math::{closest_points_segments, Vec2, EPS};
use crate::rig::{CollisionRule, RigState, TaskSpec};
use crate::senses::{evaluate_senses, SenseSwitches, SenseWeights};
use crate::solver::{AblationVariant, BlackBoxArm, BlackBoxEpisodeOutcome, EpisodeOutcome};

/// One rendered V1-V4 variant panel inside a 4-panel comparison sheet.
#[derive(Clone, Debug)]
pub struct VariantSnapshot {
    pub variant: AblationVariant,
    pub rig: RigState,
    pub outcome: EpisodeOutcome,
    pub audit: PhysicalAudit,
}

impl VariantSnapshot {
    pub fn new(
        variant: AblationVariant,
        rig: RigState,
        task: &TaskSpec,
        outcome: EpisodeOutcome,
    ) -> Self {
        let audit = audit_rig_physics(&rig, task);
        Self {
            variant,
            rig,
            outcome,
            audit,
        }
    }
}

/// Black-box oracle and trust-region telemetry rendered on B0-B4 panels.
#[derive(Clone, Copy, Debug)]
pub struct BlackBoxPanelMeta {
    pub arm: BlackBoxArm,
    pub verifier_calls: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub transitions_logged: usize,
    pub idm_params: usize,
}

impl BlackBoxPanelMeta {
    #[inline]
    pub fn accept_rate_pct(&self) -> f64 {
        let total = self.accepted_steps + self.rejected_steps;
        if total == 0 {
            100.0
        } else {
            100.0 * (self.accepted_steps as f64) / (total as f64)
        }
    }
}

/// One rendered B0-B4 arm panel inside a 5-panel black-box comparison sheet.
#[derive(Clone, Debug)]
pub struct BlackBoxSnapshot {
    pub meta: BlackBoxPanelMeta,
    pub rig: RigState,
    pub outcome: EpisodeOutcome,
    pub audit: PhysicalAudit,
}

impl BlackBoxSnapshot {
    pub fn from_episode(
        arm: BlackBoxArm,
        rig: RigState,
        task: &TaskSpec,
        episode: &BlackBoxEpisodeOutcome,
        idm_params: usize,
    ) -> Self {
        let audit = audit_rig_physics(&rig, task);
        Self {
            meta: BlackBoxPanelMeta {
                arm,
                verifier_calls: episode.verifier_calls,
                accepted_steps: episode.accepted_steps,
                rejected_steps: episode.rejected_steps,
                transitions_logged: episode.transitions_logged,
                idm_params,
            },
            rig,
            outcome: episode.outcome.clone(),
            audit,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SvgLayoutConfig {
    pub panel_width: f64,
    pub panel_height: f64,
    pub panel_gap: f64,
    pub outer_pad: f64,
    pub header_height: f64,
    pub panel_title_height: f64,
    pub panel_footer_height: f64,
    pub world_margin: f64,
    pub strain_e0: f64,
    pub seam_warn_threshold: f64,
}

impl Default for SvgLayoutConfig {
    fn default() -> Self {
        Self {
            panel_width: 390.0,
            panel_height: 490.0,
            panel_gap: 16.0,
            outer_pad: 18.0,
            header_height: 76.0,
            panel_title_height: 36.0,
            panel_footer_height: 62.0,
            world_margin: 0.45,
            strain_e0: 0.50,
            seam_warn_threshold: 0.03,
        }
    }
}

impl SvgLayoutConfig {
    /// Tuned 5-panel B0-B4 layout (~1872px wide) with 4-line telemetry footer.
    pub fn black_box_five_panel() -> Self {
        Self {
            panel_width: 356.0,
            panel_height: 516.0,
            panel_gap: 14.0,
            outer_pad: 18.0,
            header_height: 76.0,
            panel_title_height: 36.0,
            panel_footer_height: 78.0,
            world_margin: 0.45,
            strain_e0: 0.50,
            seam_warn_threshold: 0.03,
        }
    }
}

struct PanelView<'a> {
    title: &'a str,
    rig: &'a RigState,
    outcome: &'a EpisodeOutcome,
    audit: &'a PhysicalAudit,
    bb_meta: Option<BlackBoxPanelMeta>,
}

#[derive(Clone, Copy, Debug)]
struct WorldBounds {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl WorldBounds {
    fn empty() -> Self {
        Self {
            min_x: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            min_y: f64::INFINITY,
            max_y: f64::NEG_INFINITY,
        }
    }

    fn include_point(&mut self, p: Vec2, pad: f64) {
        if !p.x.is_finite() || !p.y.is_finite() {
            return;
        }
        self.min_x = self.min_x.min(p.x - pad);
        self.max_x = self.max_x.max(p.x + pad);
        self.min_y = self.min_y.min(p.y - pad);
        self.max_y = self.max_y.max(p.y + pad);
    }

    fn finalize(&mut self, margin: f64) {
        if !self.min_x.is_finite() {
            *self = Self {
                min_x: -2.0,
                max_x: 2.0,
                min_y: -0.5,
                max_y: 3.5,
            };
            return;
        }
        self.min_x -= margin;
        self.max_x += margin;
        self.min_y -= margin;
        self.max_y += margin;
        if (self.max_x - self.min_x) < 1.0 {
            let cx = 0.5 * (self.min_x + self.max_x);
            self.min_x = cx - 0.5;
            self.max_x = cx + 0.5;
        }
        if (self.max_y - self.min_y) < 1.0 {
            let cy = 0.5 * (self.min_y + self.max_y);
            self.min_y = cy - 0.5;
            self.max_y = cy + 0.5;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PanelTransform {
    origin_x: f64,
    origin_y: f64,
    world_cx: f64,
    world_cy: f64,
    scale: f64,
}

impl PanelTransform {
    fn new(panel_x: f64, plot_y: f64, inner_w: f64, inner_h: f64, bounds: WorldBounds) -> Self {
        let w_span = (bounds.max_x - bounds.min_x).max(EPS);
        let h_span = (bounds.max_y - bounds.min_y).max(EPS);
        let scale = (inner_w / w_span).min(inner_h / h_span);
        Self {
            origin_x: panel_x + inner_w * 0.5,
            origin_y: plot_y + inner_h * 0.5,
            world_cx: 0.5 * (bounds.min_x + bounds.max_x),
            world_cy: 0.5 * (bounds.min_y + bounds.max_y),
            scale,
        }
    }

    #[inline]
    fn to_svg(self, p: Vec2) -> (f64, f64) {
        let sx = self.origin_x + (p.x - self.world_cx) * self.scale;
        let sy = self.origin_y - (p.y - self.world_cy) * self.scale;
        (sx, sy)
    }

    #[inline]
    fn len_px(&self, world_len: f64) -> f64 {
        (world_len * self.scale).max(0.5)
    }
}

#[derive(Clone, Copy, Debug)]
struct CollisionContact {
    p: Vec2,
    q: Vec2,
    penetration: f64,
    is_object_contact: bool,
}

fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// 4-stop dark-background perceptual strain colormap:
/// 0.00 = ice-blue (#38bdf8), 0.25 = emerald (#34d399),
/// 0.60 = phosphor-amber (#f59e0b), 1.00 = hot crimson (#ef4444).
pub fn strain_to_hex(strain: f64) -> String {
    let s = strain.clamp(0.0, 1.0);
    const STOPS: [(f64, [f64; 3]); 4] = [
        (0.00, [56.0, 189.0, 248.0]),
        (0.25, [52.0, 211.0, 153.0]),
        (0.60, [245.0, 158.0, 11.0]),
        (1.00, [239.0, 68.0, 68.0]),
    ];

    let mut rgb = STOPS[3].1;
    for w in STOPS.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if s <= t1 {
            let u = ((s - t0) / (t1 - t0).max(EPS)).clamp(0.0, 1.0);
            rgb = [
                c0[0] + (c1[0] - c0[0]) * u,
                c0[1] + (c1[1] - c0[1]) * u,
                c0[2] + (c1[2] - c0[2]) * u,
            ];
            break;
        }
    }

    format!(
        "#{:02x}{:02x}{:02x}",
        rgb[0].round().clamp(0.0, 255.0) as u8,
        rgb[1].round().clamp(0.0, 255.0) as u8,
        rgb[2].round().clamp(0.0, 255.0) as u8
    )
}

/// Compute unified apples-to-apples normalized per-chunk strain in [0, 1] across all panels.
fn compute_display_chunk_strains(rig: &RigState, task: &TaskSpec, e0: f64) -> Vec<f64> {
    let switches = SenseSwitches {
        kinematic: true,
        physics: true,
        visual_style: true,
        satisficing_region: false,
    };
    let report = evaluate_senses(rig, task, switches, &SenseWeights::default());
    let local_tol = task.style.eps_tol * 0.25;

    report
        .chunk_violations
        .iter()
        .enumerate()
        .map(|(i, &v_i)| {
            let e_i = (v_i - local_tol).max(0.0);
            let instant = e_i / (e_i + e0.max(EPS));
            instant.max(rig.chunks[i].local_strain).clamp(0.0, 1.0)
        })
        .collect()
}

/// Detect all active cross-finger capsule penetrations and solid-object intrusions.
fn collect_active_collisions(rig: &RigState, task: &TaskSpec) -> Vec<CollisionContact> {
    let mut contacts = Vec::new();
    let n = rig.chunks.len();

    for i in 0..n {
        for j in (i + 1)..n {
            let CollisionRule::Collide { extra_margin, .. } = rig.collision_rule(i, j) else {
                continue;
            };
            let ci = &rig.chunks[i];
            let cj = &rig.chunks[j];
            let (s, t) =
                closest_points_segments(ci.anchor_a, ci.anchor_b, cj.anchor_a, cj.anchor_b);
            let p = ci.anchor_a + ci.dir() * s;
            let q = cj.anchor_a + cj.dir() * t;
            let dist = (p - q).norm();
            let r_sum = ci.radius + cj.radius + extra_margin;
            if dist < r_sum - 1e-4 {
                contacts.push(CollisionContact {
                    p,
                    q,
                    penetration: r_sum - dist,
                    is_object_contact: false,
                });
            }
        }
    }

    if let Some(grip) = &task.intent.object_grip {
        for chunk in &rig.chunks {
            let e = chunk.dir();
            let e2 = e.norm_sq();
            let s = if e2 > EPS {
                ((grip.center - chunk.anchor_a).dot(e) / e2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = chunk.anchor_a + e * s;
            let diff = q - grip.center;
            let dist = diff.norm();
            let r_min = grip.radius + chunk.radius;
            if dist < r_min - 1e-4 {
                let surf = grip.center + diff.normalized_or_zero() * grip.radius;
                contacts.push(CollisionContact {
                    p: q,
                    q: surf,
                    penetration: r_min - dist,
                    is_object_contact: true,
                });
            }
        }
    }

    contacts
}

fn compute_shared_bounds(panels: &[PanelView<'_>], task: &TaskSpec, margin: f64) -> WorldBounds {
    let mut b = WorldBounds::empty();

    for panel in panels {
        let root = panel.rig.scaffold.root_pin;
        b.include_point(root, 0.25);
        b.include_point(Vec2::new(task.intent.support_base_x.0, root.y), 0.15);
        b.include_point(Vec2::new(task.intent.support_base_x.1, root.y), 0.15);

        for chunk in &panel.rig.chunks {
            b.include_point(chunk.anchor_a, chunk.radius);
            b.include_point(chunk.anchor_b, chunk.radius);
        }
        for &(_cid, anchor) in &panel.rig.scaffold.guide_anchors {
            b.include_point(anchor, 0.12);
        }
    }

    for pt in &task.intent.point_targets {
        b.include_point(pt.pos, pt.radius);
    }
    for pinch in &task.intent.pinch_targets {
        if let Some((pos, rad)) = pinch.anchor {
            b.include_point(pos, rad);
        }
    }
    if let Some(grip) = &task.intent.object_grip {
        let vis_r = grip.radius.min(2.8);
        b.include_point(grip.center, vis_r + grip.contact_tol);
    }

    b.finalize(margin);
    b
}

/// Render a 4-panel V1-V4 comparison SVG.
pub fn render_comparison_svg(
    title: &str,
    task: &TaskSpec,
    snapshots: &[VariantSnapshot],
    cfg: &SvgLayoutConfig,
) -> String {
    let panels: Vec<PanelView<'_>> = snapshots
        .iter()
        .map(|s| PanelView {
            title: s.variant.name(),
            rig: &s.rig,
            outcome: &s.outcome,
            audit: &s.audit,
            bb_meta: None,
        })
        .collect();
    render_panels_svg(title, task, &panels, cfg)
}

/// Render a 5-panel B0-B4 black-box comparison SVG with verifier calls and acceptance rates.
pub fn render_black_box_comparison_svg(
    title: &str,
    task: &TaskSpec,
    snapshots: &[BlackBoxSnapshot],
    cfg: &SvgLayoutConfig,
) -> String {
    let panels: Vec<PanelView<'_>> = snapshots
        .iter()
        .map(|s| PanelView {
            title: s.meta.arm.name(),
            rig: &s.rig,
            outcome: &s.outcome,
            audit: &s.audit,
            bb_meta: Some(s.meta),
        })
        .collect();
    render_panels_svg(title, task, &panels, cfg)
}

fn render_panels_svg(
    title: &str,
    task: &TaskSpec,
    panels: &[PanelView<'_>],
    cfg: &SvgLayoutConfig,
) -> String {
    let n_panels = panels.len().max(1);
    let total_w = cfg.outer_pad * 2.0
        + (n_panels as f64) * cfg.panel_width
        + ((n_panels.saturating_sub(1)) as f64) * cfg.panel_gap;
    let total_h = cfg.outer_pad * 2.0 + cfg.header_height + cfg.panel_height;

    let bounds = compute_shared_bounds(panels, task, cfg.world_margin);
    let mut svg = String::with_capacity(40 * 1024);

    let _ = writeln!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {:.1} {:.1}" width="{:.0}" height="{:.0}">"##,
        total_w, total_h, total_w, total_h
    );

    let _ = writeln!(
        svg,
        r##"  <defs>
    <linearGradient id="strainGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="25%" stop-color="#34d399"/>
      <stop offset="60%" stop-color="#f59e0b"/>
      <stop offset="100%" stop-color="#ef4444"/>
    </linearGradient>
    <marker id="fcArrow" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b"/>
    </marker>
    <style>
      .mono {{ font-family: ui-monospace, 'JetBrains Mono', 'Fira Code', Menlo, monospace; }}
      .title {{ font-size: 16px; font-weight: 700; fill: #e2e8f0; }}
      .sub {{ font-size: 11px; fill: #94a3b8; }}
      .ptitle {{ font-size: 11.5px; font-weight: 700; fill: #f1f5f9; }}
      .bbstat {{ font-size: 10.5px; font-weight: 700; fill: #38bdf8; }}
      .metric {{ font-size: 10px; fill: #cbd5e1; }}
      .dim {{ font-size: 9.5px; fill: #64748b; }}
      .badge {{ font-size: 9.5px; font-weight: 700; }}
    </style>
  </defs>"##
    );

    let _ = writeln!(
        svg,
        r##"  <rect x="0" y="0" width="{:.1}" height="{:.1}" fill="#0b0f14"/>"##,
        total_w, total_h
    );

    let hx = cfg.outer_pad;
    let hy = cfg.outer_pad + 20.0;
    let _ = writeln!(
        svg,
        r##"  <text x="{:.1}" y="{:.1}" class="mono title">{}</text>"##,
        hx,
        hy,
        xml_escape(title)
    );
    let _ = writeln!(
        svg,
        r##"  <text x="{:.1}" y="{:.1}" class="mono sub">Style S = [compact={:.2}, angular={:.2}, lean={:+.2}] | eps_tol={:.2} | SupportX=[{:.2}, {:.2}]</text>"##,
        hx,
        hy + 18.0,
        task.style.compactness,
        task.style.angularity,
        task.style.lean_bias,
        task.style.eps_tol,
        task.intent.support_base_x.0,
        task.intent.support_base_x.1
    );

    let ly = hy + 38.0;
    let _ = writeln!(
        svg,
        r##"  <g class="mono dim">
    <polygon points="{x0},{y_t} {x0r},{y_m} {x0},{y_b} {x0l},{y_m}" fill="none" stroke="#a78bfa" stroke-width="1.5"/>
    <text x="{t0}" y="{yt}">Palm Scaffold Guide</text>
    <circle cx="{x1}" cy="{y_m}" r="4" fill="none" stroke="#94a3b8" stroke-width="1.4"/>
    <text x="{t1}" y="{yt}">Overlap Seam (Locked)</text>
    <line x1="{x2}" y1="{y_m}" x2="{x2e}" y2="{y_m}" stroke="#f43f5e" stroke-width="2.6"/>
    <text x="{t2}" y="{yt}">Torn Seam</text>
    <path d="M {x3a} {y_t} L {x3b} {y_b} M {x3b} {y_t} L {x3a} {y_b}" stroke="#ff2e63" stroke-width="2.0"/>
    <text x="{t3}" y="{yt}">Active Collision</text>
    <circle cx="{x4}" cy="{y_m}" r="4" fill="none" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="2,2"/>
    <text x="{t4}" y="{yt}">CoM / Target</text>
  </g>"##,
        x0 = hx + 5.0,
        x0l = hx,
        x0r = hx + 10.0,
        y_t = ly - 7.0,
        y_m = ly - 3.0,
        y_b = ly + 1.0,
        yt = ly,
        t0 = hx + 16.0,
        x1 = hx + 152.0,
        t1 = hx + 162.0,
        x2 = hx + 305.0,
        x2e = hx + 321.0,
        t2 = hx + 327.0,
        x3a = hx + 402.0,
        x3b = hx + 410.0,
        t3 = hx + 416.0,
        x4 = hx + 528.0,
        t4 = hx + 538.0
    );

    let bar_w = 190.0;
    let bar_h = 10.0;
    let bar_x = total_w - cfg.outer_pad - bar_w;
    let bar_y = cfg.outer_pad + 18.0;
    let _ = writeln!(
        svg,
        r##"  <text x="{:.1}" y="{:.1}" class="mono sub">Per-Chunk Strain Heatmap</text>
  <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="2" fill="url(#strainGrad)" stroke="#334155" stroke-width="1"/>
  <text x="{:.1}" y="{:.1}" class="mono dim">0.00 (Locked)</text>
  <text x="{:.1}" y="{:.1}" class="mono dim" text-anchor="middle">0.50</text>
  <text x="{:.1}" y="{:.1}" class="mono dim" text-anchor="end">1.00 (Max)</text>"##,
        bar_x,
        bar_y - 5.0,
        bar_x,
        bar_y,
        bar_w,
        bar_h,
        bar_x,
        bar_y + 22.0,
        bar_x + bar_w * 0.5,
        bar_y + 22.0,
        bar_x + bar_w,
        bar_y + 22.0
    );

    let panels_top = cfg.outer_pad + cfg.header_height;
    for (idx, panel) in panels.iter().enumerate() {
        let px = cfg.outer_pad + (idx as f64) * (cfg.panel_width + cfg.panel_gap);
        render_panel(&mut svg, idx, px, panels_top, task, panel, bounds, cfg);
    }

    let _ = writeln!(svg, "</svg>");
    svg
}

#[allow(clippy::too_many_arguments)]
fn render_panel(
    svg: &mut String,
    panel_idx: usize,
    px: f64,
    py: f64,
    task: &TaskSpec,
    panel: &PanelView<'_>,
    bounds: WorldBounds,
    cfg: &SvgLayoutConfig,
) {
    let rig = panel.rig;
    let plot_x = px + 6.0;
    let plot_y = py + cfg.panel_title_height;
    let plot_w = cfg.panel_width - 12.0;
    let plot_h = cfg.panel_height - cfg.panel_title_height - cfg.panel_footer_height;
    let xf = PanelTransform::new(plot_x, plot_y, plot_w, plot_h, bounds);
    let clip_id = format!("panelClip{}", panel_idx);

    let (status_label, status_color) = if panel.outcome.deferred {
        ("DEFER", "#f59e0b")
    } else if panel.audit.hard_pass {
        ("PASS", "#34d399")
    } else {
        ("FAIL", "#ef4444")
    };

    let _ = writeln!(
        svg,
        r##"  <g id="panel-{}">
    <defs><clipPath id="{}"><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="4"/></clipPath></defs>
    <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="6" fill="#111822" stroke="#1e293b" stroke-width="1.2"/>
    <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="4" fill="#0d131c" stroke="#1e293b" stroke-width="1"/>
    <text x="{:.1}" y="{:.1}" class="mono ptitle">{}</text>
    <rect x="{:.1}" y="{:.1}" width="48" height="18" rx="3" fill="{}" fill-opacity="0.18" stroke="{}" stroke-width="1"/>
    <text x="{:.1}" y="{:.1}" class="mono badge" fill="{}" text-anchor="middle">{}</text>"##,
        panel_idx,
        clip_id,
        plot_x,
        plot_y,
        plot_w,
        plot_h,
        px,
        py,
        cfg.panel_width,
        cfg.panel_height,
        plot_x,
        plot_y,
        plot_w,
        plot_h,
        px + 10.0,
        py + 23.0,
        xml_escape(panel.title),
        px + cfg.panel_width - 58.0,
        py + 9.0,
        status_color,
        status_color,
        px + cfg.panel_width - 34.0,
        py + 21.5,
        status_color,
        status_label
    );

    // Optional EXACT vs 0-GRAD mode pill on B0-B4 panels
    if let Some(meta) = panel.bb_meta {
        let (mode_label, mode_col) = if meta.arm.uses_analytical_grads() {
            ("EXACT", "#a78bfa")
        } else {
            ("0-GRAD", "#38bdf8")
        };
        let _ = writeln!(
            svg,
            r##"    <rect x="{:.1}" y="{:.1}" width="48" height="18" rx="3" fill="{}" fill-opacity="0.14" stroke="{}" stroke-width="1"/>
    <text x="{:.1}" y="{:.1}" class="mono badge" fill="{}" text-anchor="middle">{}</text>"##,
            px + cfg.panel_width - 110.0,
            py + 9.0,
            mode_col,
            mode_col,
            px + cfg.panel_width - 86.0,
            py + 21.5,
            mode_col,
            mode_label
        );
    }

    // Clipped world-space viewport
    let _ = writeln!(svg, r##"    <g clip-path="url(#{})">"##, clip_id);

    // 1. Subtle world coordinate grid (0.5 unit spacing)
    let gx_start = (bounds.min_x * 2.0).floor() as i32;
    let gx_end = (bounds.max_x * 2.0).ceil() as i32;
    let gy_start = (bounds.min_y * 2.0).floor() as i32;
    let gy_end = (bounds.max_y * 2.0).ceil() as i32;
    let _ = writeln!(svg, r##"      <g stroke="#182230" stroke-width="0.75">"##);
    for ix in gx_start..=gx_end {
        let wx = (ix as f64) * 0.5;
        let (sx, _) = xf.to_svg(Vec2::new(wx, 0.0));
        let _ = writeln!(
            svg,
            r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}"/>"##,
            sx,
            plot_y,
            sx,
            plot_y + plot_h
        );
    }
    for iy in gy_start..=gy_end {
        let wy = (iy as f64) * 0.5;
        let (_, sy) = xf.to_svg(Vec2::new(0.0, wy));
        let _ = writeln!(
            svg,
            r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}"/>"##,
            plot_x,
            sy,
            plot_x + plot_w,
            sy
        );
    }
    let _ = writeln!(svg, "      </g>");

    // 2. Support base bracket + Center-of-Mass plumb line
    let root = rig.scaffold.root_pin;
    let (sb_x0, sb_y) = xf.to_svg(Vec2::new(task.intent.support_base_x.0, root.y));
    let (sb_x1, _) = xf.to_svg(Vec2::new(task.intent.support_base_x.1, root.y));
    let com = rig
        .chunks
        .iter()
        .fold(Vec2::zero(), |acc, c| acc + c.midpoint() * c.mass)
        / rig.total_mass;
    let tilt = task.intent.gravity_tilt.clamp(-0.65, 0.65);
    let com_proj_x = com.x + (com.y - root.y) * tilt.tan();
    let com_ok =
        com_proj_x >= task.intent.support_base_x.0 && com_proj_x <= task.intent.support_base_x.1;
    let com_col = if com_ok { "#38bdf8" } else { "#ef4444" };
    let (com_sx, com_sy) = xf.to_svg(com);
    let (com_proj_sx, _) = xf.to_svg(Vec2::new(com_proj_x, root.y));
    let _ = writeln!(
        svg,
        r##"      <g>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#475569" stroke-width="2.5"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#475569" stroke-width="2"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#475569" stroke-width="2"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="1.1" stroke-dasharray="3,3" stroke-opacity="0.75"/>
        <circle cx="{:.1}" cy="{:.1}" r="5.0" fill="none" stroke="{}" stroke-width="1.5"/>
        <circle cx="{:.1}" cy="{:.1}" r="1.8" fill="{}"/>
      </g>"##,
        sb_x0,
        sb_y,
        sb_x1,
        sb_y,
        sb_x0,
        sb_y - 5.0,
        sb_x0,
        sb_y + 5.0,
        sb_x1,
        sb_y - 5.0,
        sb_x1,
        sb_y + 5.0,
        com_sx,
        com_sy,
        com_proj_sx,
        sb_y,
        com_col,
        com_sx,
        com_sy,
        com_col,
        com_sx,
        com_sy,
        com_col
    );

    // 3. Intent overlays: ObjectGripTarget, PointTargets, and PinchTargets
    if let Some(grip) = &task.intent.object_grip {
        let (gx, gy) = xf.to_svg(grip.center);
        let gr_px = xf.len_px(grip.radius);
        let mean_tip_r = if grip.contact_chunks.is_empty() {
            0.08
        } else {
            grip.contact_chunks
                .iter()
                .map(|&(cid, _)| rig.chunks[cid].radius)
                .sum::<f64>()
                / (grip.contact_chunks.len() as f64)
        };
        let shell_px = xf.len_px(grip.radius + mean_tip_r + grip.contact_tol);

        let mut u_mean = Vec2::zero();
        if !grip.contact_chunks.is_empty() {
            for &(cid, end) in &grip.contact_chunks {
                u_mean += (rig.chunks[cid].end(end) - grip.center).normalized_or_zero();
            }
            u_mean = u_mean / (grip.contact_chunks.len() as f64);
        }
        let fc_end = grip.center + u_mean * (grip.radius * 0.85);
        let (fx, fy) = xf.to_svg(fc_end);

        let _ = writeln!(
            svg,
            r##"      <g>
        <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="#1e293b" fill-opacity="0.55" stroke="#38bdf8" stroke-width="1.6"/>
        <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="none" stroke="#38bdf8" stroke-width="1.0" stroke-dasharray="4,3" stroke-opacity="0.65"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#f59e0b" stroke-width="1.6" marker-end="url(#fcArrow)"/>
      </g>"##,
            gx, gy, gr_px, gx, gy, shell_px, gx, gy, fx, fy
        );
    }

    for pt in &task.intent.point_targets {
        let (tx, ty) = xf.to_svg(pt.pos);
        let tr = xf.len_px(pt.radius);
        let (ex, ey) = xf.to_svg(rig.chunks[pt.chunk_id].end(pt.end));
        let _ = writeln!(
            svg,
            r##"      <g>
        <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="#38bdf8" fill-opacity="0.09" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="3,2"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#38bdf8" stroke-width="0.9" stroke-opacity="0.45"/>
        <circle cx="{:.1}" cy="{:.1}" r="2.2" fill="#38bdf8"/>
      </g>"##,
            tx, ty, tr, tx, ty, ex, ey, tx, ty
        );
    }

    for pinch in &task.intent.pinch_targets {
        if let Some((anc_pos, anc_rad)) = pinch.anchor {
            let (ax, ay) = xf.to_svg(anc_pos);
            let ar = xf.len_px(anc_rad);
            let _ = writeln!(
                svg,
                r##"      <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="#38bdf8" fill-opacity="0.08" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="4,3"/>"##,
                ax, ay, ar
            );
        }
        let pa = rig.chunks[pinch.chunk_a].end(pinch.end_a);
        let pb = rig.chunks[pinch.chunk_b].end(pinch.end_b);
        let (ax, ay) = xf.to_svg(pa);
        let (bx, by) = xf.to_svg(pb);
        let _ = writeln!(
            svg,
            r##"      <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#22d3ee" stroke-width="1.4" stroke-dasharray="3,2"/>"##,
            ax, ay, bx, by
        );
    }

    // 4. Palm / Macro Scaffold Guides
    let _ = writeln!(svg, r##"      <g id="scaffold-{}">"##, panel_idx);
    for &(cid, anchor) in &rig.scaffold.guide_anchors {
        let (gx, gy) = xf.to_svg(anchor);
        let (mx, my) = xf.to_svg(rig.chunks[cid].midpoint());
        let d = 5.0;
        let _ = writeln!(
            svg,
            r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#a78bfa" stroke-width="0.9" stroke-dasharray="2,2" stroke-opacity="0.65"/>
        <polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="#a78bfa" fill-opacity="0.22" stroke="#a78bfa" stroke-width="1.2"/>"##,
            gx,
            gy,
            mx,
            my,
            gx,
            gy - d,
            gx + d,
            gy,
            gx,
            gy + d,
            gx - d,
            gy
        );
    }
    let (rx, ry) = xf.to_svg(root);
    let _ = writeln!(
        svg,
        r##"        <polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="#e2e8f0" stroke="#0b0f14" stroke-width="1"/>
      </g>"##,
        rx,
        ry,
        rx - 6.0,
        ry + 10.0,
        rx + 6.0,
        ry + 10.0
    );

    // 5. Phalanx Capsules colored by Per-Chunk Strain Heatmap
    let strains = compute_display_chunk_strains(rig, task, cfg.strain_e0);
    let _ = writeln!(svg, r##"      <g id="capsules-{}">"##, panel_idx);
    for (i, chunk) in rig.chunks.iter().enumerate() {
        let (x1, y1) = xf.to_svg(chunk.anchor_a);
        let (x2, y2) = xf.to_svg(chunk.anchor_b);
        let cap_w = xf.len_px(chunk.radius * 2.0).max(3.5);
        let col = strain_to_hex(strains[i]);

        let _ = writeln!(
            svg,
            r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="{:.1}" stroke-linecap="round" stroke-opacity="0.32"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="{:.1}" stroke-linecap="round" stroke-opacity="0.92"/>
        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#0b0f14" stroke-width="1.1" stroke-linecap="round" stroke-opacity="0.75"/>"##,
            x1,
            y1,
            x2,
            y2,
            col,
            cap_w,
            x1,
            y1,
            x2,
            y2,
            col,
            (cap_w * 0.42).max(2.2),
            x1,
            y1,
            x2,
            y2
        );
    }
    let _ = writeln!(svg, "      </g>");

    // 6. Overlap Tie-Point Seams
    let _ = writeln!(svg, r##"      <g id="seams-{}">"##, panel_idx);
    for tie in &rig.ties {
        let pa = rig.chunks[tie.chunk_a].end(tie.end_a);
        let pb = rig.chunks[tie.chunk_b].end(tie.end_b);
        let gap = (pa - pb).norm();
        let (ax, ay) = xf.to_svg(pa);
        let (bx, by) = xf.to_svg(pb);

        if gap > cfg.seam_warn_threshold {
            let _ = writeln!(
                svg,
                r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#f43f5e" stroke-width="2.4" stroke-linecap="round"/>
        <circle cx="{:.1}" cy="{:.1}" r="3.2" fill="#f43f5e" stroke="#0b0f14" stroke-width="0.9"/>
        <circle cx="{:.1}" cy="{:.1}" r="3.2" fill="#f43f5e" stroke="#0b0f14" stroke-width="0.9"/>"##,
                ax, ay, bx, by, ax, ay, bx, by
            );
        } else {
            let mx = 0.5 * (ax + bx);
            let my = 0.5 * (ay + by);
            let _ = writeln!(
                svg,
                r##"        <circle cx="{:.1}" cy="{:.1}" r="2.7" fill="#0b0f14" stroke="#cbd5e1" stroke-width="1.1"/>"##,
                mx, my
            );
        }
    }
    let _ = writeln!(svg, "      </g>");

    // 7. Active Cross-Finger & Solid-Object Collision Contacts
    let contacts = collect_active_collisions(rig, task);
    if !contacts.is_empty() {
        let _ = writeln!(svg, r##"      <g id="collisions-{}">"##, panel_idx);
        for c in &contacts {
            let (px1, py1) = xf.to_svg(c.p);
            let (qx1, qy1) = xf.to_svg(c.q);
            let mx = 0.5 * (px1 + qx1);
            let my = 0.5 * (py1 + qy1);
            let mark_col = if c.is_object_contact {
                "#fb923c"
            } else {
                "#ff2e63"
            };
            let r = (3.5 + xf.len_px(c.penetration) * 0.5).clamp(3.5, 8.0);
            let _ = writeln!(
                svg,
                r##"        <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="2.2"/>
        <circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="none" stroke="{}" stroke-width="1.3" stroke-opacity="0.85"/>
        <path d="M {:.1} {:.1} L {:.1} {:.1} M {:.1} {:.1} L {:.1} {:.1}" stroke="{}" stroke-width="1.8"/>"##,
                px1,
                py1,
                qx1,
                qy1,
                mark_col,
                mx,
                my,
                r,
                mark_col,
                mx - 3.2,
                my - 3.2,
                mx + 3.2,
                my + 3.2,
                mx + 3.2,
                my - 3.2,
                mx - 3.2,
                my + 3.2,
                mark_col
            );
        }
        let _ = writeln!(svg, "      </g>");
    }

    let _ = writeln!(svg, "    </g>");

    // 8. Diagnostic Telemetry Footer (3 lines for V1-V4, 4 lines with oracle calls + trust-region acceptance for B0-B4)
    let regime_tag = match panel.outcome.final_regime {
        Regime::Refine => "REFINE",
        Regime::Perturb => "PERTURB",
        Regime::MacroReset => "RESET",
        Regime::Consolidate => "CONSOL",
        Regime::Defer => "DEFER",
    };

    if let Some(meta) = panel.bb_meta {
        let fy = py + cfg.panel_height - cfg.panel_footer_height + 15.0;
        let total_steps = meta.accepted_steps + meta.rejected_steps;
        let bb_headline = match meta.arm {
            BlackBoxArm::B0AnalyticalOracle => format!(
                "Calls: {} | EXACT Oracle | Acc: 100.0%",
                meta.verifier_calls
            ),
            BlackBoxArm::B1BlackBoxSpsa => format!(
                "Calls: {} | StepAcc: {:.1}% ({}/{})",
                meta.verifier_calls,
                meta.accept_rate_pct(),
                meta.accepted_steps,
                total_steps
            ),
            _ => format!(
                "Calls: {} | TrustAcc: {:.1}% ({}/{}) | {}p",
                meta.verifier_calls,
                meta.accept_rate_pct(),
                meta.accepted_steps,
                total_steps,
                meta.idm_params
            ),
        };
        let _ = writeln!(
            svg,
            r##"    <text x="{:.1}" y="{:.1}" class="mono bbstat">{}</text>
    <text x="{:.1}" y="{:.1}" class="mono metric">Err: {:.2} -&gt; {:.2} | Ticks: {} | Resets: {} ({})</text>
    <text x="{:.1}" y="{:.1}" class="mono metric">Seam: {:.3} | XCol: {:.3} ({} hits) | ObjPen: {:.3}</text>
    <text x="{:.1}" y="{:.1}" class="mono dim">CoM: {:.3} | Closure: {:.3} | Reach: {:.3}</text>
  </g>"##,
            px + 10.0,
            fy,
            xml_escape(&bb_headline),
            px + 10.0,
            fy + 16.0,
            panel.outcome.initial_full_error,
            panel.outcome.final_full_error,
            panel.outcome.total_ticks,
            panel.outcome.resets_fired,
            regime_tag,
            px + 10.0,
            fy + 31.0,
            panel.audit.mean_seam_gap,
            panel.audit.max_collision_pen,
            contacts.len(),
            panel.audit.object_pen_excess,
            px + 10.0,
            fy + 46.0,
            panel.audit.com_excess,
            panel.audit.closure_excess,
            panel.audit.reach_excess
        );
    } else {
        let fy = py + cfg.panel_height - cfg.panel_footer_height + 16.0;
        let _ = writeln!(
            svg,
            r##"    <text x="{:.1}" y="{:.1}" class="mono metric">Err: {:.2} -&gt; {:.2} | Ticks: {} | Resets: {} ({})</text>
    <text x="{:.1}" y="{:.1}" class="mono metric">Seam: {:.3} | XCol: {:.3} ({} hits) | ObjPen: {:.3}</text>
    <text x="{:.1}" y="{:.1}" class="mono dim">CoM exc: {:.3} | Closure exc: {:.3} | Reach exc: {:.3}</text>
  </g>"##,
            px + 12.0,
            fy,
            panel.outcome.initial_full_error,
            panel.outcome.final_full_error,
            panel.outcome.total_ticks,
            panel.outcome.resets_fired,
            regime_tag,
            px + 12.0,
            fy + 16.0,
            panel.audit.mean_seam_gap,
            panel.audit.max_collision_pen,
            contacts.len(),
            panel.audit.object_pen_excess,
            px + 12.0,
            fy + 32.0,
            panel.audit.com_excess,
            panel.audit.closure_excess,
            panel.audit.reach_excess
        );
    }
}

/// Write a 4-panel V1-V4 comparison SVG directly to `path`.
pub fn write_comparison_svg<P: AsRef<Path>>(
    path: P,
    title: &str,
    task: &TaskSpec,
    snapshots: &[VariantSnapshot],
    cfg: &SvgLayoutConfig,
) -> io::Result<()> {
    let content = render_comparison_svg(title, task, snapshots, cfg);
    fs::write(path, content)
}

/// Write a 5-panel B0-B4 black-box comparison SVG directly to `path`.
pub fn write_black_box_comparison_svg<P: AsRef<Path>>(
    path: P,
    title: &str,
    task: &TaskSpec,
    snapshots: &[BlackBoxSnapshot],
    cfg: &SvgLayoutConfig,
) -> io::Result<()> {
    let content = render_black_box_comparison_svg(title, task, snapshots, cfg);
    fs::write(path, content)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::homeostat::HomeostatConfig;
    use crate::idm::{ChunkWorldSurrogate, DirectChunkIdm, LearnedIdm};
    use crate::math::SplitMix64;
    use crate::policy::Policy;
    use crate::rig::{FingerId, IntentInvariants, StylePrior};
    use crate::solver::{run_episode, run_episode_black_box, BlackBoxSolverConfig, VariantConfig};

    #[test]
    fn strain_heatmap_clamps_and_interpolates_smoothly() {
        assert_eq!(strain_to_hex(-1.0), "#38bdf8");
        assert_eq!(strain_to_hex(0.0), "#38bdf8");
        assert_eq!(strain_to_hex(0.25), "#34d399");
        assert_eq!(strain_to_hex(0.60), "#f59e0b");
        assert_eq!(strain_to_hex(1.0), "#ef4444");
        assert_eq!(strain_to_hex(5.0), "#ef4444");
    }

    #[test]
    fn renders_valid_four_panel_hand_comparison_svg() {
        let mut rng = SplitMix64::new(2026);
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let task = TaskSpec {
            intent: IntentInvariants::five_finger_grip(
                &base_rig,
                &hand,
                Vec2::new(-0.08, 2.35),
                0.50,
                (-0.85, 0.85),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.65,
                angularity: 0.55,
                lean_bias: -0.10,
                eps_tol: 0.50,
            },
        };

        let hcfg = HomeostatConfig::default();
        let n_chunks = base_rig.chunks.len();
        let n_guides = base_rig.scaffold.guide_anchors.len();

        let mut snapshots = Vec::with_capacity(4);
        for variant in AblationVariant::all() {
            let vcfg = VariantConfig::for_variant(variant);
            let policy = if vcfg.use_factored_chunks {
                Policy::new_factored_matched(n_chunks, n_guides, &mut rng)
            } else {
                Policy::new_monolithic_matched(n_chunks, n_guides, &mut rng)
            };
            let mut rig = base_rig.clone();
            let outcome = run_episode(&policy, &mut rig, &task, &vcfg, &hcfg, &mut rng);

            if variant == AblationVariant::V1Baseline {
                let t_tip = hand.fingertip(FingerId::Thumb);
                let i_tip = hand.fingertip(FingerId::Index);
                rig.chunks[t_tip].anchor_a += Vec2::new(0.20, 0.0);
                rig.chunks[t_tip].anchor_b = rig.chunks[i_tip].anchor_b + Vec2::new(0.02, 0.0);
            }

            snapshots.push(VariantSnapshot::new(variant, rig, &task, outcome));
        }

        let svg = render_comparison_svg(
            "20-Chunk 5-Finger Hand: 5-Finger Object Grip (V1-V4)",
            &task,
            &snapshots,
            &SvgLayoutConfig::default(),
        );

        assert!(svg.starts_with("<svg "));
        assert!(svg.trim_end().ends_with("</svg>"));
        for v in AblationVariant::all() {
            assert!(
                svg.contains(&xml_escape(v.name())),
                "missing panel title for {}",
                v.name()
            );
        }
        assert!(svg.contains("id=\"collisions-0\""));
    }

    #[test]
    fn renders_valid_five_panel_black_box_comparison_svg() {
        let mut rng = SplitMix64::new(202_699);
        let (base_rig, hand) = RigState::build_articulated_hand(1.0, Vec2::zero());
        let task = TaskSpec {
            intent: IntentInvariants::thumb_index_pinch(
                &base_rig,
                &hand,
                Some((Vec2::new(-0.82, 2.05), 0.25)),
                (-0.85, 0.85),
                9.81,
            ),
            style: StylePrior {
                compactness: 0.55,
                angularity: 0.50,
                lean_bias: -0.15,
                eps_tol: 0.45,
            },
        };

        let hcfg = HomeostatConfig::default();
        let policy = Policy::new_factored_matched(
            base_rig.chunks.len(),
            base_rig.scaffold.guide_anchors.len(),
            &mut rng,
        );
        let direct = LearnedIdm::Direct(DirectChunkIdm::with_hidden(16, 16, &mut rng));
        let surrogate = LearnedIdm::Surrogate(ChunkWorldSurrogate::with_hidden(16, 16, &mut rng));

        let mut snapshots = Vec::with_capacity(5);
        for arm in BlackBoxArm::all() {
            let mut bcfg = BlackBoxSolverConfig::for_arm(arm);
            bcfg.max_fast_steps = 12;
            bcfg.online_idm_updates = false;
            let idm_ref = match arm {
                BlackBoxArm::B2FrozenBabblingIdm | BlackBoxArm::B3AdaptiveDirectIdm => {
                    Some(&direct)
                }
                BlackBoxArm::B4AdaptiveSurrogate => Some(&surrogate),
                _ => None,
            };
            let mut rig = base_rig.clone();
            let ep = run_episode_black_box(
                &policy, &mut rig, &task, &bcfg, &hcfg, idm_ref, None, true, &mut rng,
            );
            snapshots.push(BlackBoxSnapshot::from_episode(
                arm,
                rig,
                &task,
                &ep,
                idm_ref.map_or(0, |m| m.param_count()),
            ));
        }

        let svg = render_black_box_comparison_svg(
            "Wall #1 Black-Box 20-Chunk Hand: Thumb-Index Pinch (B0-B4)",
            &task,
            &snapshots,
            &SvgLayoutConfig::black_box_five_panel(),
        );

        assert!(svg.starts_with("<svg "));
        assert!(svg.trim_end().ends_with("</svg>"));
        for arm in BlackBoxArm::all() {
            assert!(svg.contains(arm.name()), "missing arm panel {}", arm.name());
        }
        assert!(svg.contains("EXACT"));
        assert!(svg.contains("0-GRAD"));
        assert!(svg.contains("StepAcc:"));
        assert!(svg.contains("TrustAcc:"));
        assert!(svg.contains("id=\"panel-4\""));
    }
}

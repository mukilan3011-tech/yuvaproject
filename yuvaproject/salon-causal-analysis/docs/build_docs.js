// Builds the Word report and the one-page decision memo from docs/results.json and figures/*.png
const fs = require("fs");
const path = require("path");
const D = require("docx");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType, ImageRun,
  AlignmentType, LevelFormat, PageBreak, Footer, PageNumber, BorderStyle } = D;

const ROOT = path.resolve(__dirname, "..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "docs", "results.json"), "utf8"));
const OUT = process.argv[2] || path.join(ROOT, "docs");

const NAVY = "1F2A44", ORANGE = "E8590C", GREY = "5B6475", LIGHT = "F4F6FA", PALE = "FFF4E6";
const A = R.ab, DID = R.did, NV = R.naive, CU = R.cuped, TA = R.trend_adj;
const sg = (x, d = 1) => (x >= 0 ? "+" : "\u2212") + Math.abs(x).toFixed(d);
const f = (x, d = 1) => Number(x).toFixed(d);
const pc = (x, d = 1) => (x * 100).toFixed(d) + "%";
const rs = (x) => "\u20B9" + Math.round(x).toLocaleString("en-US");
const rsg = (x) => (x >= 0 ? "+" : "\u2212") + "\u20B9" + Math.abs(Math.round(x)).toLocaleString("en-US");
const ci = (lo, hi, d = 1) => `[${sg(lo, d)}, ${sg(hi, d)}]`;

// ------------------------------------------------------------------ helpers
function runs(text, base = {}) {
  const parts = String(text).replace(/`/g, "").split("**");
  return parts.map((t, i) => new TextRun({ text: t, bold: i % 2 === 1 || base.bold, ...base, ...(i % 2 === 1 ? { bold: true } : {}) })).filter(r => true);
}
const p = (text, o = {}) => new Paragraph({ children: runs(text, o.run || {}), spacing: { after: o.after ?? 110, line: o.line ?? 276 }, alignment: o.align, keepNext: o.keepNext });
const bullet = (text, o = {}) => new Paragraph({ children: runs(text, o.run || {}), numbering: { reference: "bul", level: 0 }, spacing: { after: o.after ?? 60, line: o.line ?? 270 } });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const callout = (text, fill = PALE, bar = ORANGE) => new Paragraph({
  children: runs(text), spacing: { before: 80, after: 160, line: 276 },
  shading: { type: ShadingType.CLEAR, fill, color: "auto" }, indent: { left: 140, right: 140 },
  border: { left: { style: BorderStyle.SINGLE, size: 24, color: bar, space: 8 } },
});
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

function pngSize(file) { const b = fs.readFileSync(file); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
function fig(name, caption, width = 600) {
  const file = path.join(ROOT, "figures", name + ".png"); const s = pngSize(file);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 100, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width, height: Math.round(width * s.h / s.w) },
        altText: { title: name, description: caption, name } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [new TextRun({ text: caption, italics: true, size: 18, color: GREY })] }),
  ];
}

const thin = { style: BorderStyle.SINGLE, size: 4, color: "D5DAE3" };
const borders = { top: thin, bottom: thin, left: thin, right: thin };
function table(headers, rows, widths, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0); const sz = o.size || 18;
  const cell = (t, w, i, hdr, zebra) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: hdr ? { type: ShadingType.CLEAR, fill: NAVY, color: "auto" } : zebra ? { type: ShadingType.CLEAR, fill: LIGHT, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 90, right: 90 },
    children: String(t).split("\n").map(line => new Paragraph({ spacing: { after: 0, line: 250 }, alignment: (o.alignRight && i > 0 && !hdr) ? AlignmentType.RIGHT : undefined,
      children: runs(line, hdr ? { color: "FFFFFF", bold: true, size: sz } : { size: sz }) })),
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], i, true, false)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], i, false, ri % 2 === 1)) }))],
  });
}
const gap = (n = 120) => new Paragraph({ spacing: { after: n }, children: [] });

const styles = {
  default: { document: { run: { font: "Arial", size: 21, color: "222222" } } },
  paragraphStyles: [
    { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: "Arial", size: 32, bold: true, color: NAVY }, paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, outlineLevel: 0,
        border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: ORANGE, space: 3 } } } },
    { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: "Arial", size: 25, bold: true, color: NAVY }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
  ],
};
const numbering = { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
  style: { paragraph: { indent: { left: 460, hanging: 260 } } } }] }] };
const footer = (label) => new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
  new TextRun({ text: label + "  \u00B7  page ", size: 16, color: GREY }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: GREY })] })] });
const PAGE = { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 } };

// ================================================================== REPORT
const C = R.cleaning, DS = R.design, B = R.balance;
const body = [];

body.push(new Paragraph({ spacing: { before: 1200, after: 80 }, children: [new TextRun({ text: "YuvaIntern Data Science Internship", size: 24, color: ORANGE, bold: true })] }));
body.push(new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: "Salon Experiment & Causal Analysis", size: 56, bold: true, color: NAVY })] }));
body.push(new Paragraph({ spacing: { after: 360 }, children: [new TextRun({ text: "Designing an A/B test and measuring the true impact of a business change", size: 26, color: GREY })] }));
body.push(table(["Item", "Detail"], [
  ["Prepared by", "Mukilan"],
  ["Date", "21 November 2026"],
  ["Business", "Fictional Coimbatore salon & spa chain, 22 outlets"],
  ["Deliverables", "This report (experiment design + analysis) \u00B7 Python notebook \u00B7 one-page decision memo \u00B7 GitHub repository"],
], [2200, 7438]));
body.push(gap(200));
body.push(callout("**Data note (please read).** The project brief did not supply a dataset. I therefore built a simulated one (`src/generate_data.py`) that contains every data problem the brief lists: 22 outlets, about 300,000 rows, no-shows recorded as cancellations, service names that differ by outlet, and walk-ins without client IDs. The simulation also has a known ground truth, so the methods can be checked against the right answer (Appendix A). All numbers in this report describe the simulated chain. The code reads files from `data/raw/`, so real files with the same columns can be dropped in and everything re-runs unchanged."));

body.push(h1("1. Executive summary"));
body.push(p("The chain launched WhatsApp appointment reminders and a loyalty-points scheme in its West & Central region on 6 July 2026 and says results improved. It also wants to test a new \u201Crebook within 21 days\u201D nudge. Two decisions follow from the analysis."));
body.push(table(["Question", "Decision", "Evidence"], [
  ["Was last quarter\u2019s change real, or just seasonal?", "**KEEP.** Real, but revenue gains were overstated by naive comparisons.",
    `No-show rate **${sg(DID.noshow_rate.b * 100)}pp** (95% CI ${ci(DID.noshow_rate.lo * 100, DID.noshow_rate.hi * 100)}); ${sg(TA.noshow_rate.b * 100)}pp after adjusting for a mild pre-launch drift. Revenue per visit **${rsg(DID.rev_per_visit.b)}** (CI ${ci(DID.rev_per_visit.lo, DID.rev_per_visit.hi, 0)}). A naive Q3-vs-Q2 comparison shows ${rsg(NV.rev_per_visit.naive_prev_quarter)}, about twice the true effect, because Q3 prices and mix are seasonally higher everywhere.`],
  ["Should the new rebooking nudge be rolled out?", "**EXTEND.** Promising, not yet conclusive.",
    `Retention ${pc(A.ret_ctrl)} \u2192 ${pc(A.ret_trt)}, lift **${sg(A.ret_diff * 100, 2)}pp** (CI ${ci(A.ret_lo * 100, A.ret_hi * 100, 2)}), so the interval still includes zero. Revenue per client ${rsg(A.rev_diff)} (CI ${ci(A.rev_lo, A.rev_hi, 0)}). Discount guardrail OK; complaint guardrail inconclusive. The gain is concentrated in **new clients** (${sg(R.seg.new.lift_pp)}pp).`],
  ["Could the experiment have been faster?", "**Yes, by about one week.**",
    `CUPED (using pre-experiment spend, \u03C1 = ${f(CU.rho, 2)}) removes ${pc(CU.var_reduction, 0)} of the variance, so the same precision needs about ${f(CU.weeks_needed, 1)} instead of ${CU.enrol_weeks_actual} enrolment weeks.`],
], [2400, 2200, 5038], { size: 17 }));
body.push(gap(100));
body.push(p("Every estimate in this report carries a confidence interval, every assumption is tested or explicitly flagged as untestable, and the go / no-go / extend call comes from a rule written down before the results were examined."));

// ---------------------------------------------------------------- 2 data
body.push(h1("2. Data audit and cleaning"));
body.push(p(`The raw file holds **${C.raw_rows.toLocaleString("en-US")} appointment rows** from 22 outlets between 7 April 2025 and 30 September 2026, plus an outlet list and a rollout log (which outlets changed, and when). Each problem below was found, fixed, and checked with an assertion or a before/after count in the notebook.`));
body.push(table(["Problem found", "Why it matters", "Treatment"], [
  [`No-shows recorded as \u201CCancelled\u201D (${pc(C.noshow_share_of_cancel_labels, 0)} of cancel-labelled rows)`, "The metric the change targets would be invisible, and no-shows would be confused with client decisions",
    "Split using cancellation lead time: cancelled before the appointment = genuine cancellation; no lead time, or closed after the appointment time = no-show"],
  [`${C.raw_service_names} service-name spellings across outlets`, "Revenue and segment results cannot be compared across outlets", "Rule-based text normalisation to 9 canonical services (asserted: zero unmapped), grouped into Hair / Skin & Waxing / Spa & Nails / Bridal"],
  [`Walk-ins without client ID (${pc(C.walkin_share)} of rows)`, "Cannot be followed over time, so retention and no-show cannot be measured for them", "Kept for revenue and volume; excluded from retention and no-show denominators"],
  [`${C.duplicates.toLocaleString("en-US")} exact duplicate rows`, "Double-counts visits and revenue", "Dropped; appointment IDs then asserted unique"],
  ["Three outlets export dates as DD/MM/YYYY", "Silent day/month swaps would corrupt weekly series", "Format detected per outlet; date range asserted"],
  ["Six status spellings (Completed, COMPLETED, Done, Cancelled, CANCELLED, Canceled)", "Filters on one spelling would drop outlets", "Mapped to completed / cancel-label; assertion that every row is exactly one"],
], [3000, 3200, 3438], { size: 17 }));
body.push(gap(80));
body.push(p(`After cleaning there are **${C.clean_rows.toLocaleString("en-US")} rows**. Among booked (identified) appointments the no-show rate is **${pc(C.noshow_rate_booked)}** and genuine cancellations are **${pc(C.client_cancel_rate_booked)}**.`));

// ---------------------------------------------------------------- 3 design
body.push(h1("3. Designing the A/B test"));
body.push(h2("3.1 Initiative, hypothesis and unit"));
body.push(p("**Initiative:** a post-visit \u201Crebook within 21 days\u201D nudge (WhatsApp message plus a complimentary add-on, such as a head massage, on the next visit)."));
body.push(bullet("**H0:** the nudge does not change the 60-day retention rate."));
body.push(bullet("**H1:** the nudge raises 60-day retention (tested two-sided, so harm would also be detected)."));
body.push(bullet("**Unit:** the client, enrolled at an eligible completed visit. Randomisation is 50/50, blocked by outlet \u00D7 new/returning client so each block is balanced by construction. Outlet-level randomisation was rejected: with 22 outlets it has too little power."));
body.push(h2("3.2 Metrics and guardrails"));
body.push(table(["Role", "Metric", "Definition / threshold"], [
  ["**Primary**", "60-day client retention", "Share of enrolled clients with at least one completed visit in the 60 days after the index visit"],
  ["Secondary", "Revenue per client (60 days)", "Amount paid per randomised client, zeros included (avoids survivor bias that revenue per visit would carry)"],
  ["Secondary", "No-show rate", "No-shows \u00F7 booked appointments, after the cancel/no-show split"],
  ["Guardrail", "Average discount %", "Must not rise by more than +1.5pp"],
  ["Guardrail", "Complaint rate", "Must not rise by more than +0.5pp"],
  ["Guardrail", "Stylist capacity", "Monitor completed visits per stylist-week; pause if utilisation exceeds 95%"],
], [1500, 2700, 5438], { size: 17 }));
body.push(h2("3.3 Sample size and duration (power analysis)"));
body.push(p(`Planning inputs come from the cleaned **pre-launch** history: 60-day retention after a completed visit was **${pc(DS.p0_hist)}**, the no-show rate **${pc(DS.ns_base)}**, and about **${Math.round(DS.weekly_eligible).toLocaleString("en-US")}** identified clients complete a visit each week chain-wide. For a two-sided test at \u03B1 = 5% and 80% power, with a minimum detectable effect (MDE) of +3pp, I sized for the worst-case variance (baseline 50%) rather than the optimistic historical baseline.`));
body.push(table(["Metric", "MDE", "Clients needed per arm"], [
  ["Retention (primary)", "+3pp (worst-case baseline 50%)", "4,356"],
  ["Retention (historical baseline 65%)", "+3pp", "3,865"],
  ["Revenue per visit", "+\u20B940 (SD \u20B91,167)", DS.n_rev_per_arm.toLocaleString("en-US")],
  ["No-show rate", "\u22122pp (from 14.2%)", DS.n_ns_per_arm.toLocaleString("en-US")],
], [3600, 3200, 2838], { size: 17 }));
body.push(gap(60));
body.push(p(`**Design:** ${DS.n_per_arm.toLocaleString("en-US")} clients per arm (${DS.n_total.toLocaleString("en-US")} total, sized on the primary metric plus a 5% buffer). Enrolling about 90% of the weekly eligible flow takes **${DS.enrol_weeks} weeks** (never fewer than three full weekly cycles, to avoid day-of-week bias), then a **60-day follow-up** (9 weeks), so the test runs about **${DS.total_weeks} weeks** end to end. Revenue per visit would need ${DS.n_rev_per_arm.toLocaleString("en-US")} per arm for a \u20B940 effect, so it is treated as secondary evidence, not a stopping criterion.`));
body.push(...fig("fig01_power_curve", "Figure 1. Power versus sample size for three minimum detectable effects (baseline 50%).", 440));
body.push(h2("3.4 Decision rule (fixed before analysis)"));
body.push(bullet("**GO:** the primary-metric 95% CI lower bound is above 0 and no guardrail is breached."));
body.push(bullet("**NO-GO:** the primary CI upper bound is below +1pp (too small to matter), or a guardrail is breached."));
body.push(bullet("**EXTEND:** anything else (positive but not yet conclusive)."));
body.push(bullet("A guardrail is **breached** if the whole CI of the increase is above its margin, **OK** if wholly below, **inconclusive** if it straddles the margin."));

// ---------------------------------------------------------------- 4 analysis
body.push(h1("4. Analysing the experiment dataset"));
body.push(h2("4.1 Is the experiment trustworthy?"));
body.push(p(`The export has **${(B.n_treat + B.n_control).toLocaleString("en-US")} clients** (${B.n_treat.toLocaleString("en-US")} treatment, ${B.n_control.toLocaleString("en-US")} control). The **sample-ratio-mismatch** test (\u03C7\u00B2 against 50/50) gives p = ${f(B.srm_p, 2)}, so there is no sign of a broken randomiser or lost data. No arm-versus-covariate imbalance test (outlet, enrolment week, client type, service group) falls below p = ${f(B.min_balance_p, 2)}, and the largest standardised mean difference on any pre-experiment covariate is ${f(B.max_abs_smd, 3)}, well inside the usual 0.1 bar.`));
body.push(...fig("fig02_balance", "Figure 2. Covariate balance: all standardised differences sit inside the grey +/-0.1 band.", 420));
body.push(h2("4.2 Effect estimates with confidence intervals"));
body.push(table(["Metric", "Control", "Treatment", "Difference", "95% CI", "p"], [
  ["**Retention 60d (primary)**", pc(A.ret_ctrl), pc(A.ret_trt), sg(A.ret_diff * 100, 2) + "pp", ci(A.ret_lo * 100, A.ret_hi * 100, 2), f(A.ret_p, 3)],
  ["Revenue per client 60d", rs(A.rev_ctrl), rs(A.rev_trt), rsg(A.rev_diff), ci(A.rev_lo, A.rev_hi, 0), f(A.rev_p_holm, 3) + " (Holm)"],
  ["Visits per client 60d", "0.788", "0.824", "+0.036", "[\u22120.001, +0.072]", "0.055 (Holm)"],
  ["No-show rate (booked appts)*", pc(A.ns_ctrl), pc(A.ns_trt), sg(A.ns_diff * 100, 2) + "pp", ci(A.ns_lo * 100, A.ns_hi * 100, 2), "<0.001 (Holm)"],
  ["Guardrail: avg discount", "3.07%", "4.18%", sg(A.disc_diff, 2) + "pp", ci(A.disc_lo, A.disc_hi, 2), "margin +1.5pp: OK"],
  ["Guardrail: complaint rate", "1.11%", "1.61%", sg(A.cmp_diff * 100, 2) + "pp", ci(A.cmp_lo * 100, A.cmp_hi * 100, 2), "margin +0.5pp: inconclusive"],
], [2500, 1100, 1200, 1250, 1788, 1800], { size: 16, alignRight: false }));
body.push(gap(60));
body.push(p(`Intervals for the primary metric are Newcombe (Wilson-type) intervals for a difference in proportions; the **bootstrap** (2,000 resamples) agrees closely: retention ${ci(A.ret_boot_lo * 100, A.ret_boot_hi * 100, 2)}pp, revenue per client ${ci(A.rev_boot_lo, A.rev_boot_hi, 0)}. Revenue and visits use Welch t-tests. *The no-show rate conditions on who books, which the treatment itself affects, so read it as supporting evidence rather than a clean causal estimate.`, { run: { size: 19 } }));
body.push(...fig("fig03_effects_forest", "Figure 3. Effects relative to control with 95% confidence intervals.", 470));
body.push(callout(`**Reading the result.** The primary metric moved in the right direction (${sg(A.ret_diff * 100, 2)}pp) but its interval ${ci(A.ret_lo * 100, A.ret_hi * 100, 2)} includes zero. With ${A.n_per_arm.toLocaleString("en-US")} clients per arm this test could only reliably detect effects of about **${f(A.achieved_mde * 100, 1)}pp or more**, so it was built to see a bigger effect than the one that exists. Confirming the observed lift at 80% power would take about ${R.n_needed_to_confirm_observed_effect.toLocaleString("en-US")} clients per arm. By the pre-set rule the decision is **EXTEND**.`));

// ---------------------------------------------------------------- 5 DiD
body.push(h1("5. Was last quarter\u2019s change real? Difference-in-differences"));
body.push(p("No experiment was run, so the comparison is between the **12 treated outlets** (West & Central) and the **10 control outlets** (South & East), before and after the 6 July 2026 launch. Seasonality (the Aadi month lull, festive and wedding peaks) affects both regions and is subtracted out. The model is a two-way fixed-effects regression: outlet effects absorb permanent differences, week effects absorb common seasonality, and the coefficient on \u201Ctreated \u00D7 post\u201D is the effect. Standard errors are clustered by outlet."));
body.push(h2("5.1 Naive comparisons versus the causal estimate"));
body.push(...fig("fig04_naive_vs_did", "Figure 4. Naive comparisons versus difference-in-differences.", 560));
body.push(p(`The control region\u2019s own change is the seasonal baseline. For **revenue per visit** it was ${rsg(NV.rev_per_visit.control_region_same_change)}, so the treated region\u2019s naive Q3-vs-Q2 gain of ${rsg(NV.rev_per_visit.naive_prev_quarter)} is mostly season; the true effect is **${rsg(DID.rev_per_visit.b)}** (CI ${ci(DID.rev_per_visit.lo, DID.rev_per_visit.hi, 0)}), so the naive figure is about ${f(NV.rev_per_visit.naive_prev_quarter / DID.rev_per_visit.b, 1)} times the true effect. For **no-shows**, season moved the control region by ${sg(NV.noshow_rate.control_region_same_change * 100)}pp, and the DiD estimate is **${sg(DID.noshow_rate.b * 100)}pp** (CI ${ci(DID.noshow_rate.lo * 100, DID.noshow_rate.hi * 100)}). Weekly revenue per outlet rose about **${f((Math.exp(DID.log_rev.b) - 1) * 100, 1)}%** (CI ${ci((Math.exp(DID.log_rev.lo) - 1) * 100, (Math.exp(DID.log_rev.hi) - 1) * 100)}%), combining more visits and a higher ticket.`));
body.push(h2("5.2 Checking the parallel-trends assumption"));
body.push(...fig("fig05_parallel_trends", "Figure 5. Weekly no-show rate and revenue per visit by region; dashed line = launch.", 600));
body.push(...fig("fig06_event_study", "Figure 6. Event study: treated-minus-control gap by 4-week bin relative to launch (reference = weeks \u22124 to \u22121).", 600));
body.push(bullet(`**Revenue per visit:** pre-launch coefficients scatter around zero; the placebo launch (fake date, week 40) gives ${rsg(R.placebo.rev_per_visit.b)} (p = ${f(R.placebo.rev_per_visit.p, 2)}) and the differential pre-trend is flat (p = ${f(R.pretrend_slope.rev_per_visit.p, 2)}).`));
body.push(bullet(`**No-show rate:** the picture is less clean. The placebo gives ${sg(R.placebo.noshow_rate.b * 100, 2)}pp (p = ${f(R.placebo.noshow_rate.p, 3)}) and the differential pre-trend is ${sg(R.pretrend_slope.noshow_rate.b * 100, 3)}pp per week (p = ${f(R.pretrend_slope.noshow_rate.p, 2)}), i.e. the treated region\u2019s no-show rate was already drifting down a little relative to control. I therefore also report a trend-adjusted DiD: **${sg(TA.noshow_rate.b * 100)}pp** (CI ${ci(TA.noshow_rate.lo * 100, TA.noshow_rate.hi * 100)}), smaller but clearly negative. The joint F-test of all pre-launch coefficients is not relied on, because 15 restrictions with only 22 clusters makes it over-reject.`));
body.push(h2("5.3 Robustness"));
body.push(table(["Check", "No-show rate (pp)", "Revenue per visit (\u20B9)"], [
  ["Main DiD (weighted, clustered by outlet)", `${sg(DID.noshow_rate.b * 100, 2)}  ${ci(DID.noshow_rate.lo * 100, DID.noshow_rate.hi * 100, 2)}`, `${sg(DID.rev_per_visit.b)}  ${ci(DID.rev_per_visit.lo, DID.rev_per_visit.hi)}`],
  ["Adding a treated-specific linear trend", `${sg(TA.noshow_rate.b * 100, 2)}  ${ci(TA.noshow_rate.lo * 100, TA.noshow_rate.hi * 100, 2)}`, `${sg(TA.rev_per_visit.b)}  ${ci(TA.rev_per_visit.lo, TA.rev_per_visit.hi)}`],
  ["Placebo launch (week 40, pre-period only)", `${sg(R.placebo.noshow_rate.b * 100, 2)} (p = ${f(R.placebo.noshow_rate.p, 3)})`, `${sg(R.placebo.rev_per_visit.b)} (p = ${f(R.placebo.rev_per_visit.p, 2)})`],
  ["Randomisation inference (5,000 permutations of which outlets are \u201Ctreated\u201D)", `p < 0.001`, `p = ${f(R.ri.rev_per_visit.p, 3)}`],
  ["Leave-one-outlet-out range", `${sg(R.loo.noshow_rate[0], 2)} to ${sg(R.loo.noshow_rate[1], 2)}`, `${sg(R.loo.rev_per_visit[0])} to ${sg(R.loo.rev_per_visit[1])}`],
  ["Booked clients only (walk-ins excluded)", "not applicable", `${sg(R.booked_only_rev.b)}  ${ci(R.booked_only_rev.lo, R.booked_only_rev.hi)}`],
], [4400, 2640, 2598], { size: 16 }));
body.push(gap(60));
body.push(p("The no-show result is robust in sign and size across every check. The revenue-per-visit result is positive in all specifications that use all visits, but when walk-ins are dropped the interval widens to include zero, so the revenue gain is **less certain** than the no-show gain."));

// ---------------------------------------------------------------- 6 seg
body.push(h1("6. Who gained and who lost?"));
body.push(p("With 27 subgroup cuts (2 client types, 3 service groups, 22 outlets) some will look significant by luck. I therefore test heterogeneity formally (likelihood-ratio tests on treatment \u00D7 group interactions) and control the false-discovery rate with Benjamini\u2013Hochberg (BH)."));
body.push(table(["Segment", "Retention lift", "95% CI", "p (BH-adjusted)", "Revenue/client lift"], [
  ["**New clients** (35% of sample)", sg(R.seg.new.lift_pp) + "pp", ci(R.seg.new.lo_pp, R.seg.new.hi_pp), "0.002 (0.033)", rsg(R.seg.new.rev_lift_Rs)],
  ["Returning clients", sg(R.seg.returning.lift_pp) + "pp", ci(R.seg.returning.lo_pp, R.seg.returning.hi_pp), "0.674 (0.944)", rsg(R.seg.returning.rev_lift_Rs)],
  ["Hair", sg(R.svc.Hair.lift_pp) + "pp", ci(R.svc.Hair.lo, R.svc.Hair.hi), f(R.svc.Hair.p, 3), "+\u20B950"],
  ["Skin & Waxing", sg(R.svc["Skin & Waxing"].lift_pp) + "pp", ci(R.svc["Skin & Waxing"].lo, R.svc["Skin & Waxing"].hi), f(R.svc["Skin & Waxing"].p, 3), "+\u20B9150"],
  ["Spa & Nails", sg(R.svc["Spa & Nails"].lift_pp) + "pp", ci(R.svc["Spa & Nails"].lo, R.svc["Spa & Nails"].hi), f(R.svc["Spa & Nails"].p, 3), "+\u20B9151"],
], [2700, 1500, 1800, 1738, 1900], { size: 16 }));
body.push(gap(60));
body.push(bullet(`**Client type is the one robust difference.** New clients gain ${sg(R.seg.new.lift_pp)}pp, returning clients about ${sg(R.seg.returning.lift_pp)}pp; the interaction test gives p = ${f(R.het.segment.p, 3)} and the new-client estimate survives the BH correction. Returning clients already rebook (about 65%), so there is little room to improve.`));
body.push(bullet(`**Service group:** no evidence of differences (heterogeneity p = ${f(R.het.service_group.p, 2)}).`));
body.push(bullet(`**Outlets:** the omnibus test is not significant (p = ${f(R.het.outlet_id.p, 2)}). One outlet (O16) stands out at about +14.8pp (BH-adjusted q \u2248 0.015), but with roughly 265 clients per arm per outlet this is probably a winner\u2019s-curse result; treat it as a hypothesis, not a finding. The outlet that looks worst (O11, \u22129.8pp) is not significant after adjustment.`));
body.push(...fig("fig07_outlet_heterogeneity", "Figure 7. Retention lift by outlet. Every interval is wide, so most outlet differences are noise.", 430));
body.push(h2("Segmenting last quarter\u2019s rollout"));
body.push(p("Repeating the difference-in-differences within each service group shows the benefit is broad-based for no-shows (\u22122.6 to \u22123.9pp in every group) and largest for revenue in Spa & Nails (about +\u20B9105 per visit); Skin & Waxing revenue per visit is positive but its interval just includes zero."));
body.push(...fig("fig08_did_by_service", "Figure 8. DiD estimates by service group with 95% confidence intervals.", 560));

// ---------------------------------------------------------------- 7 CUPED
body.push(h1("7. Stretch goal: CUPED and regression adjustment"));
body.push(p(`CUPED subtracts the part of 60-day revenue that is predictable from spend **before** randomisation (index-visit amount plus 90-day prior revenue), using \u03B8 = ${f(CU.theta, 3)}. Because it uses only pre-treatment data it cannot bias the effect, but it removes noise. The correlation between outcome and covariate is \u03C1 = ${f(CU.rho, 2)}, so variance falls by about ${pc(CU.var_reduction, 0)}.`));
body.push(table(["Estimator", "Revenue per client effect", "95% CI", "CI width"], [
  ["Raw difference", rsg(A.rev_diff), ci(A.rev_lo, A.rev_hi, 0), rs(CU.raw_ci_width)],
  ["CUPED", rsg(CU.cuped_diff), ci(CU.cuped_lo, CU.cuped_hi, 0), rs(CU.cuped_ci_width)],
  ["Full regression adjustment (ANCOVA)", rsg(CU.ancova_rev_diff), "p = " + f(CU.ancova_rev_p, 3), "\u2248 " + rs(128)],
], [3400, 2400, 2000, 1838], { size: 17 }));
body.push(gap(60));
body.push(bullet(`**The adjusted estimates are smaller (${rsg(CU.cuped_diff)} vs ${rsg(A.rev_diff)})** because the treatment arm happened to have slightly higher pre-experiment spend. Adjustment corrects that chance imbalance, so the adjusted number is the better estimate of the true effect.`));
body.push(bullet(`**For the primary metric** the covariate-adjusted lift is ${sg(CU.ancova_ret_diff * 100, 2)}pp (CI ${ci(CU.ancova_ret_lo * 100, CU.ancova_ret_hi * 100, 2)}, p = ${f(CU.ancova_ret_p, 3)}). That excludes zero, but the primary analysis was fixed as the unadjusted comparison, so I report this as supportive evidence and do not let it overturn the pre-set rule.`));
body.push(bullet(`**How much shorter?** Precision scales with 1/variance, so the same precision needs about ${f(CU.weeks_needed, 1)} of ${CU.enrol_weeks_actual} enrolment weeks, roughly ${f(CU.weeks_saved, 1)} week (${pc(CU.var_reduction, 0)}) less. The 60-day follow-up cannot be shortened, so end-to-end the saving is about one week out of ${CU.enrol_weeks_actual + 10}.`));
body.push(...fig("fig09_cuped_precision", "Figure 9. Confidence-interval half-width by enrolment week, raw versus CUPED.", 430));

// ---------------------------------------------------------------- 8 threats
body.push(h1("8. What could make the causal estimate wrong?"));
body.push(table(["Threat", "Why it could bias the result", "What I did / what remains"], [
  ["Seasonality", "Aadi month, festivals and weddings shift demand, no-shows and ticket size", "DiD subtracts the common seasonal pattern; naive vs DiD comparison shown (Figure 4). Residual: region-specific seasonality (e.g. a local festival) would not be removed."],
  ["Parallel trends fails", "Treated outlets may have been drifting anyway", "Event study, placebo, differential-slope test and trend-adjusted DiD. Mild pre-drift in no-shows lowers the estimate from about \u22123.2 to \u22122.4pp. Parallel trends can never be proved, only probed."],
  ["Region not randomised", "West & Central may differ in ways that change over time", "Pre-launch levels differ slightly (no-show 13.7% vs 14.9%) and DiD allows that; unobserved shocks specific to one region remain possible."],
  ["Coincident events", "A competitor opening, price change or local event in one region at the same time", "Cannot be tested with this data; management should confirm nothing else changed after 6 July."],
  ["Spillovers", "Clients near the boundary visit both regions; control clients hear of the loyalty scheme", "Would bias estimates toward zero. Client IDs are outlet-specific, so cross-outlet movement is not observable."],
  ["Few clusters", "22 outlets make cluster-robust standard errors unreliable", "Added randomisation inference and leave-one-outlet-out checks; conclusions hold."],
  ["Metric definition", "Leaving no-shows as cancellations hides the targeted outcome", "Split in cleaning; about 70% of \u201Ccancellations\u201D are no-shows."],
  ["Walk-ins without IDs", "Retention and no-show cannot be measured for about 23% of visits", "Revenue DiD repeated on booked clients only: positive but interval includes zero."],
  ["Conditioning on outcomes", "Revenue per visit and no-show rate depend on who books", "A/B test uses revenue per randomised client; no-show rate flagged as supportive only."],
  ["Multiple comparisons", "27 subgroup tests create false positives", "Holm for secondary metrics, BH for subgroups, omnibus heterogeneity tests; outlet findings labelled exploratory."],
  ["Novelty effect", "Early uplift may fade", "Not testable in a 5-week enrolment; recommend a permanent hold-out at rollout."],
  ["Simulated data", "Results describe the simulation, not a real chain", "Methods transfer unchanged; Appendix A validates them against the known truth."],
], [1800, 3000, 4838], { size: 16 }));

// ---------------------------------------------------------------- 9 reco
body.push(h1("9. Recommendation and next steps"));
body.push(callout(`**1. KEEP last quarter\u2019s change** (WhatsApp reminders + loyalty points) and extend it to the South & East outlets as a **staggered rollout** (e.g. 5 outlets every 4 weeks). Staggering turns the next phase into a cleaner natural experiment and gives a second look at the effect. Expect no-shows to fall by roughly 2.5 to 3pp and revenue per visit to rise by about \u20B935, not the \u20B974 a naive before/after comparison suggests.`));
const CN = R.confirm_new_clients;
body.push(callout(`**2. EXTEND the rebooking-nudge test; do not roll it out chain-wide yet.** The primary interval still includes zero and the complaint guardrail is inconclusive. Run a **confirmation test on new clients only**, the segment where the effect is concentrated (${sg(R.seg.new.lift_pp)}pp). Plan on a conservative +3pp (the observed subgroup effect is probably inflated), which needs about **${CN.shrunk.toLocaleString("en-US")} new clients per arm**, or roughly ${CN.weeks_enrol_shrunk} weeks of enrolment at about ${Math.round(CN.weekly_new_clients)} new clients per week. If the effect really is +4.8pp, about ${CN.observed.toLocaleString("en-US")} per arm (${CN.weeks_enrol_observed} weeks) would suffice. Apply CUPED to shorten enrolment by about 19%, and monitor complaints weekly.`, "EAF3FF", NAVY));
body.push(bullet("**Before the next test:** record cancellation time and reason at source so no-shows stop being labelled as cancellations; use one service catalogue across outlets; and capture phone numbers for walk-ins so they can be followed."));
body.push(bullet("**What would change my mind:** a competitor or pricing event in West & Central after 6 July (weakens the DiD finding), or the new-client confirmation test showing a lift below 1pp (would trigger NO-GO)."));

// ---------------------------------------------------------------- appendix
body.push(h1("Appendix A. Validation against the simulation\u2019s known truth"));
body.push(p("Because the data are simulated, the true effects are known. If the methods work, the confidence intervals should cover them."));
body.push(table(["Quantity", "Planted truth", "Estimate (95% CI)", "Covered?"], [
  ["Rollout: no-show rate", "\u22122.5pp", `${sg(DID.noshow_rate.b * 100)}pp ${ci(DID.noshow_rate.lo * 100, DID.noshow_rate.hi * 100)}; trend-adjusted ${sg(TA.noshow_rate.b * 100)}pp ${ci(TA.noshow_rate.lo * 100, TA.noshow_rate.hi * 100)}`, "Edge of main CI; yes after trend adjustment"],
  ["Rollout: revenue per visit", "about +\u20B930 (product attach +8pp, discounts +4pp)", `${rsg(DID.rev_per_visit.b)} ${ci(DID.rev_per_visit.lo, DID.rev_per_visit.hi, 0)}`, "Yes"],
  ["Rollout: seasonal distortion of naive revenue comparison", "Q3 prices +3% everywhere (about +\u20B940)", `Control region moved ${rsg(NV.rev_per_visit.control_region_same_change)}`, "Yes"],
  ["Experiment: new vs returning clients", "Larger effect for new clients (log-odds 0.30 vs 0.10)", `${sg(R.seg.new.lift_pp)}pp vs ${sg(R.seg.returning.lift_pp)}pp`, "Direction recovered"],
  ["Experiment: discount guardrail", "+1.1pp", `${sg(A.disc_diff, 2)}pp ${ci(A.disc_lo, A.disc_hi, 2)}`, "Yes"],
  ["Experiment: no-show rate", "15.0% \u2192 12.5%", `${pc(A.ns_ctrl)} \u2192 ${pc(A.ns_trt)}`, "Yes"],
], [2700, 2300, 3200, 1438], { size: 16 }));
body.push(gap(60));
body.push(p("Planted outlet effects (no effect in four outlets) are not recovered individually, which is the correct behaviour: each outlet has too few clients for reliable outlet-level estimates, and the report treats outlet differences as exploratory."));

body.push(h1("Appendix B. Reproducibility"));
body.push(p("Repository layout: `src/generate_data.py` (simulated data with documented ground truth), `notebooks/salon_causal_analysis.ipynb` (cleaning, design, A/B analysis, DiD, segmentation, CUPED, threats, decision), `data/raw/` (inputs), `figures/` (all charts), `docs/` (this report, the decision memo, `results.json`). Run `python src/generate_data.py` and then execute the notebook top to bottom (about two minutes). All random seeds are fixed."));

const report = new Document({
  creator: "Mukilan", title: "Salon Experiment & Causal Analysis", styles, numbering,
  sections: [{ properties: { page: PAGE }, footers: { default: footer("Salon Experiment & Causal Analysis") }, children: body }],
});

// ================================================================== MEMO (one page)
const m = [];
const MPAGE = { size: { width: 11906, height: 16838 }, margin: { top: 850, bottom: 700, left: 1000, right: 1000 } };
const mp = (t, o = {}) => p(t, { after: 50, line: 244, run: { size: 19 }, ...o });
const mb = (t) => bullet(t, { after: 30, line: 240, run: { size: 19 } });
m.push(new Paragraph({ spacing: { after: 20 }, children: [new TextRun({ text: "DECISION MEMO", size: 18, bold: true, color: ORANGE })] }));
m.push(new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: "Salon Experiment & Causal Analysis: what to do next", size: 32, bold: true, color: NAVY })] }));
m.push(new Paragraph({ spacing: { after: 100 }, border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: ORANGE, space: 4 } },
  children: [new TextRun({ text: "To: Managing Director, Operations Head   |   From: Mukilan, Data Analytics intern   |   Date: 21 November 2026", size: 17, color: GREY })] }));
m.push(callout(`**Recommendation.** (1) **KEEP** last quarter\u2019s WhatsApp-reminder + loyalty change and extend it to the South & East outlets in a staggered rollout. (2) **EXTEND, do not yet roll out,** the new \u201Crebook within 21 days\u201D nudge: run a confirmation test on new clients.`));
m.push(new Paragraph({ spacing: { before: 40, after: 40 }, children: [new TextRun({ text: "Why", bold: true, size: 21, color: NAVY })] }));
m.push(mb(`**The change worked, and it was not just seasonal.** Against 10 comparable control outlets, no-shows fell **${f(Math.abs(DID.noshow_rate.b) * 100, 1)}pp** (CI ${f(Math.abs(DID.noshow_rate.hi) * 100, 1)} to ${f(Math.abs(DID.noshow_rate.lo) * 100, 1)}pp; ${f(Math.abs(TA.noshow_rate.b) * 100, 1)}pp after a conservative trend adjustment) and revenue per visit rose **${rs(DID.rev_per_visit.b)}** (CI ${rs(DID.rev_per_visit.lo)} to ${rs(DID.rev_per_visit.hi)}).`));
m.push(mb(`**Season inflated the revenue story.** Comparing Q3 with Q2 suggests +\u20B9${Math.round(NV.rev_per_visit.naive_prev_quarter)} per visit, but prices and mix rose about \u20B9${Math.round(NV.rev_per_visit.control_region_same_change)} in the control region too. Plan on about \u20B935.`));
m.push(mb(`**The rebooking nudge is promising but unproven.** Retention rose ${pc(A.ret_ctrl)} \u2192 ${pc(A.ret_trt)} (${sg(A.ret_diff * 100, 1)}pp, CI ${ci(A.ret_lo * 100, A.ret_hi * 100, 1)}), which still includes zero. Revenue per client is up ${rs(A.rev_diff)} (CI ${rs(A.rev_lo)} to ${rs(A.rev_hi)}). The gain sits in **new clients** (${sg(R.seg.new.lift_pp, 1)}pp); returning clients barely move (${sg(R.seg.returning.lift_pp, 1)}pp).`));
m.push(mb(`**Guardrails:** average discount rose 1.1pp (within the 1.5pp limit); complaints rose ${f(A.cmp_diff * 100, 1)}pp but the interval (${ci(A.cmp_lo * 100, A.cmp_hi * 100, 1)}) straddles the 0.5pp limit, so it must be watched.`));
m.push(new Paragraph({ spacing: { before: 60, after: 40 }, children: [new TextRun({ text: "Key numbers (95% confidence intervals)", bold: true, size: 21, color: NAVY })] }));
m.push(table(["Measure", "Result", "95% CI", "Verdict"], [
  ["No-show rate, rollout (DiD)", `${sg(DID.noshow_rate.b * 100, 1)}pp`, ci(DID.noshow_rate.lo * 100, DID.noshow_rate.hi * 100, 1), "Real"],
  ["Revenue per visit, rollout (DiD)", rsg(DID.rev_per_visit.b), ci(DID.rev_per_visit.lo, DID.rev_per_visit.hi, 0), "Real, smaller than naive"],
  ["60-day retention, new nudge", `${sg(A.ret_diff * 100, 1)}pp`, ci(A.ret_lo * 100, A.ret_hi * 100, 1), "Inconclusive"],
  ["Revenue per client, new nudge", rsg(A.rev_diff), ci(A.rev_lo, A.rev_hi, 0), "Positive"],
  ["Retention, new clients only (exploratory)", `${sg(R.seg.new.lift_pp, 1)}pp`, ci(R.seg.new.lo_pp, R.seg.new.hi_pp, 1), "Confirm"],
], [3500, 1500, 2300, 2606], { size: 16 }));
m.push(new Paragraph({ spacing: { before: 60, after: 40 }, children: [new TextRun({ text: "What could make this wrong", bold: true, size: 21, color: NAVY })] }));
m.push(mb("The two regions were not randomised: a competitor move, price change or local event in West & Central after 6 July would bias the rollout estimate. Please confirm nothing else changed."));
m.push(mb("The no-show gap was already drifting slightly before launch, so I report a trend-adjusted figure; the true effect is likely between 2.4 and 3.2pp."));
m.push(mb("The new-client result is one of 27 subgroup cuts and is probably inflated; treat it as a hypothesis to confirm, not a finding."));
m.push(new Paragraph({ spacing: { before: 60, after: 40 }, children: [new TextRun({ text: "Next steps", bold: true, size: 21, color: NAVY })] }));
m.push(mb(`**Weeks 1\u201312:** roll the reminder + loyalty scheme to South & East in waves of about 5 outlets every 4 weeks; keep a permanent hold-out to catch novelty fade.`));
m.push(mb(`**Confirmation test:** new clients only, ${R.confirm_new_clients.shrunk.toLocaleString("en-US")} per arm (about ${R.confirm_new_clients.weeks_enrol_shrunk} weeks of enrolment plus 60-day follow-up); CUPED trims about 19% off enrolment. Stop for harm if complaints exceed +0.5pp.`));
m.push(mb("**Data fixes:** record cancellation time at source, unify service names, and capture phone numbers for walk-ins."));
m.push(new Paragraph({ spacing: { before: 60 }, children: [new TextRun({ text: "Note: figures come from a simulated dataset built to match the brief (none was supplied); see the full report, Appendix A.", italics: true, size: 15, color: GREY })] }));

const memo = new Document({ creator: "Mukilan", title: "Decision memo: Salon Experiment & Causal Analysis", styles, numbering,
  sections: [{ properties: { page: MPAGE }, children: m }] });

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  fs.writeFileSync(path.join(OUT, "Salon_Causal_Analysis_Report.docx"), await Packer.toBuffer(report));
  fs.writeFileSync(path.join(OUT, "Decision_Memo.docx"), await Packer.toBuffer(memo));
  console.log("written to", OUT);
})();

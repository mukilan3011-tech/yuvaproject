# %% [markdown]
# # Salon Experiment & Causal Analysis
# **Fictional Coimbatore salon & spa chain · 22 outlets · ~300k appointment rows**
#
# **Business question.** The chain launched a change last quarter (WhatsApp reminders + loyalty points in the
# West & Central region) and claims it improved results. Nobody checked whether the improvement was real or just seasonal.
#
# **What this notebook does**
#
# | Part | Question | Method |
# |---|---|---|
# | 1 | Can we trust the data? | Cleaning: no-shows vs cancellations, service-name harmonisation, walk-ins, duplicates, date formats |
# | 2 | How should we test a *new* initiative? | Hypothesis, metrics, guardrails, power analysis, duration |
# | 3 | Did the experiment work? | SRM, balance, t-tests, bootstrap, confidence intervals |
# | 4 | Was last quarter's change real? | Difference-in-differences, event study, placebo, randomisation inference |
# | 5 | Who gained and who lost? | Segmentation with multiple-testing control |
# | 6 | Can we get answers faster? | CUPED / regression adjustment |
# | 7 | What could make this wrong? | Threats to validity with empirical checks |
# | 8 | Decision | Go / no-go / extend, from a rule fixed *before* looking at results |
#
# > **Data note.** No dataset was supplied with the brief, so `src/generate_data.py` simulates one that contains every data problem the
# > brief lists, with a known ground truth. All code reads files from `data/raw/`; replacing them with real files that have the same
# > columns re-runs the whole analysis unchanged.

# %%
import re, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg") if not hasattr(__builtins__, "get_ipython") and "get_ipython" not in globals() else None
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize, confint_proportions_2indep
from statsmodels.stats.multitest import multipletests
from IPython.display import display, Markdown

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW, FIG, PROC = ROOT / "data" / "raw", ROOT / "figures", ROOT / "data" / "processed"
FIG.mkdir(exist_ok=True); PROC.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)
RESULTS = {}

C_CTRL, C_TREAT, C_GREY = "#5B6C8F", "#E8590C", "#B8BEC9"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10, "axes.titleweight": "bold"})

START = pd.Timestamp("2025-04-07"); LAUNCH_WEEK = 65; LAUNCH_DATE = START + pd.Timedelta(weeks=LAUNCH_WEEK)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / f"{name}.png", dpi=160, bbox_inches="tight"); plt.show()

# %% [markdown]
# ---
# # Part 1 · Data audit and cleaning
# Every cleaning rule below is **checked with an assertion or a before/after count**, so nothing is silently changed.

# %%
raw = pd.read_csv(RAW / "appointments.csv.gz")
outlets = pd.read_csv(RAW / "outlets.csv")
rollout = pd.read_csv(RAW / "rollout_log.csv")
print(f"Raw appointments: {raw.shape[0]:,} rows × {raw.shape[1]} columns, {raw.outlet_id.nunique()} outlets")
audit = pd.DataFrame({"dtype": raw.dtypes.astype(str), "missing_%": (raw.isna().mean() * 100).round(1), "n_unique": raw.nunique()})
display(audit)
print("\nRaw status labels :", raw.status.value_counts().to_dict())
print("Raw service names :", raw.service_name.nunique(), "distinct strings")
print("Exact duplicate rows:", raw.duplicated().sum())
print("Rows with no client_id (walk-ins):", f"{raw.client_id.isna().mean():.1%}")

# %%
clog = []
def log(step, n, action): clog.append({"step": step, "rows_affected": int(n), "action": action})

df = raw.copy()
# 1 ── duplicates
n0 = len(df); df = df.drop_duplicates().reset_index(drop=True)
log("Exact duplicate rows", n0 - len(df), "dropped (identical in every column)")
assert df.appointment_id.is_unique

# 2 ── dates: three outlets export DD/MM/YYYY from an older POS
fmt = df.groupby("outlet_id").appointment_date.apply(lambda s: "%d/%m/%Y" if s.str.contains("/").any() else "%Y-%m-%d")
parsed = pd.concat([pd.to_datetime(g.appointment_date, format=fmt[k]) for k, g in df.groupby("outlet_id")]).reindex(df.index)
df["date"] = parsed
assert df.date.notna().all() and df.date.min() >= START and df.date.max() <= pd.Timestamp("2026-09-30")
log("Mixed date formats", df.outlet_id.isin(fmt[fmt == "%d/%m/%Y"].index).sum(),
    f"{(fmt == '%d/%m/%Y').sum()} outlets parsed as DD/MM/YYYY (format detected per outlet; range check passed)")
df["week"] = ((df.date - START).dt.days // 7).astype(int)

# 3 ── status labels differ by outlet
s = df.status.str.strip().str.lower()
df["is_completed"] = s.isin(["completed", "done"]); df["is_cancel_label"] = s.isin(["cancelled", "canceled"])
assert (df.is_completed ^ df.is_cancel_label).all(), "unrecognised status label"
log("Status label variants", df.status.nunique(), "6 spellings mapped to completed / cancel-label")

# 4 ── no-shows are recorded as cancellations: separate them with the cancellation lead time
#      a real cancellation is made *before* the appointment (lead > 0); a no-show has no lead time or is auto-closed after it
df["is_noshow"] = df.is_cancel_label & (df.cancel_lead_hours.isna() | (df.cancel_lead_hours < 0))
df["is_client_cancel"] = df.is_cancel_label & ~df.is_noshow
df["visit_status"] = np.select([df.is_completed, df.is_noshow, df.is_client_cancel], ["completed", "no_show", "cancelled"], default="unknown")
log("No-shows labelled 'Cancelled'", df.is_noshow.sum(), "re-labelled no_show using cancel_lead_hours (missing or negative)")

# 5 ── walk-ins
df["is_walkin"] = df.client_id.isna()
assert df.loc[df.is_walkin, "booking_channel"].fillna("Walk-in").eq("Walk-in").all()      # channel is Walk-in (or blank)
assert not df.loc[~df.is_walkin, "booking_channel"].eq("Walk-in").any()
assert not df.loc[df.is_walkin, "is_noshow"].any()
log("Walk-ins without client ID", df.is_walkin.sum(), "kept for revenue / volume; excluded from retention and no-show denominators")

# 6 ── service names → canonical list
RULES = [("bridal|bride|wedding", "Bridal"), ("massage|full body spa|aroma", "Spa & Massage"), ("hair spa|hairspa|spa hair", "Hair Spa"),
         ("colou?r", "Hair Colour"), ("facial|cleanup", "Facial"), ("mani|pedi", "Mani/Pedi"), ("wax", "Waxing"),
         ("beard|shave", "Beard & Shave"), ("hair ?cut", "Haircut")]
def canon(name):
    n = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", str(name).lower())).strip()
    for pat, label in RULES:
        if re.search(pat, n): return label
    return None
svc_map = pd.Series(df.service_name.unique()).to_frame("raw_name")
svc_map["service"] = svc_map.raw_name.map(canon)
assert svc_map.service.notna().all(), svc_map[svc_map.service.isna()]
df["service"] = df.service_name.map(dict(zip(svc_map.raw_name, svc_map.service)))
GROUP = {"Haircut": "Hair", "Beard & Shave": "Hair", "Hair Colour": "Hair", "Hair Spa": "Hair", "Facial": "Skin & Waxing",
         "Waxing": "Skin & Waxing", "Spa & Massage": "Spa & Nails", "Mani/Pedi": "Spa & Nails", "Bridal": "Bridal"}
df["service_group"] = df.service.map(GROUP)
log("Service-name variants", df.service_name.nunique(), f"{df.service_name.nunique()} raw strings → {df.service.nunique()} canonical services")

# 7 ── money consistency
chk = df[df.is_completed]
assert ((chk.service_price + chk.product_sales - chk.discount_amount - chk.amount_paid).abs() <= 2).mean() > 0.99
assert (df.loc[~df.is_completed, "amount_paid"] == 0).all()
df["revenue"] = np.where(df.is_completed, df.amount_paid, 0.0)
df["stylist_id"] = df.stylist_id.fillna("Unknown"); df["booking_channel"] = df.booking_channel.fillna("Unknown")
log("Missing stylist / channel", raw.stylist_id.isna().sum() + raw.booking_channel.isna().sum(), "filled with 'Unknown' (not used in any estimate)")

df = df.merge(rollout.assign(treated=rollout.change_launch_date.notna().astype(int))[["outlet_id", "treated"]], on="outlet_id")
df.to_csv(PROC / "appointments_clean.csv.gz", index=False)
display(pd.DataFrame(clog))

# %%
print("Visit status after cleaning (all rows):"); display(df.visit_status.value_counts(normalize=True).round(3).to_frame("share"))
booked = df[~df.is_walkin]
RESULTS["cleaning"] = {"raw_rows": int(len(raw)), "clean_rows": int(len(df)), "duplicates": int(n0 - len(df)),
                       "walkin_share": float(df.is_walkin.mean()), "raw_service_names": int(raw.service_name.nunique()),
                       "noshow_rate_booked": float(booked.is_noshow.mean()), "client_cancel_rate_booked": float(booked.is_client_cancel.mean()),
                       "noshow_share_of_cancel_labels": float(df.is_noshow.sum() / df.is_cancel_label.sum())}
print(f"\nShare of 'cancelled' rows that are really no-shows: {RESULTS['cleaning']['noshow_share_of_cancel_labels']:.0%}")
print(f"No-show rate among booked appointments: {RESULTS['cleaning']['noshow_rate_booked']:.1%} | genuine cancellations: {RESULTS['cleaning']['client_cancel_rate_booked']:.1%}")
display(df[df.is_completed].groupby("service").revenue.agg(["size", "mean"]).round(0).rename(columns={"size": "visits", "mean": "avg_revenue_Rs"}).sort_values("visits", ascending=False))

# %% [markdown]
# **Why this matters.** If the no-show/cancellation split were ignored, roughly 70% of "cancellations" would be mis-read as client decisions the
# salon cannot influence, and the headline no-show metric could not be computed at all. Walk-ins are 23% of rows but have no identity, so they
# can enter revenue and volume metrics but **never** retention or no-show metrics.

# %% [markdown]
# ---
# # Part 2 · Designing a proper A/B test for a *new* initiative
# **Initiative:** a post-visit *"rebook within 21 days"* nudge (WhatsApp message + a complimentary add-on such as a head massage on the next visit).
#
# ### Hypothesis
# * **H0:** The rebooking nudge does not change the 60-day retention rate of clients.
# * **H1:** The nudge raises the 60-day retention rate (two-sided test, because we want to detect harm too).
#
# ### Unit, randomisation, exposure
# * **Unit:** the client, enrolled at the moment of an eligible completed visit (identified clients only; walk-ins cannot be followed).
# * **Randomisation:** 50/50, **blocked by outlet × new/returning** so each outlet and client type is balanced by construction.
#   Outlet-level (cluster) randomisation was rejected: with 22 outlets it would have far too little power.
# * **Contamination risk:** stylists serve both arms; the nudge is a message plus a voucher, so stylist behaviour is not changed.
#
# ### Metrics
# | Role | Metric | Definition |
# |---|---|---|
# | **Primary** | 60-day client retention | share of enrolled clients with ≥1 completed visit in the 60 days after the index visit |
# | Secondary | Revenue per client (60d) | total amount paid in 60 days per *randomised* client (includes zeros → no survivor bias) |
# | Secondary | No-show rate | no-shows ÷ booked appointments (after cancel/no-show separation) |
# | Guardrail | Average discount % | must not rise by more than **+1.5pp** |
# | Guardrail | Complaint rate | must not rise by more than **+0.5pp** |
# | Guardrail | Stylist capacity | completed visits per stylist-week monitored; pause if utilisation > 95% |
#
# ### Decision rule fixed in advance
# * **GO** – primary-metric 95% CI lower bound > 0 *and* no guardrail breach.
# * **NO-GO** – primary-metric CI upper bound < +1pp (too small to matter) *or* a guardrail is breached.
# * **EXTEND** – anything else (positive but not yet conclusive).
# * Guardrail status: **BREACH** if the whole 95% CI of the increase lies above its margin, **OK** if wholly below, **INCONCLUSIVE** if it straddles the margin (needs a monitoring plan).

# %%
# Baselines from the cleaned history (pre-launch only, so the rollout cannot contaminate planning inputs)
comp = (df[df.is_completed & ~df.is_walkin][["client_id", "date", "amount_paid", "week"]]
        .drop_duplicates(["client_id", "date"]).sort_values(["client_id", "date"]))
comp["next_date"] = comp.groupby("client_id").date.shift(-1)
comp["returned_60d"] = (comp.next_date - comp.date).dt.days <= 60
hist = comp[comp.date <= "2026-04-30"]                      # follow-up window fully observed
p0_hist = hist.returned_60d.mean()
pre = df[df.week < LAUNCH_WEEK]
ns_base = pre[~pre.is_walkin].is_noshow.mean()
rev_sd = pre[pre.is_completed].amount_paid.std()
weekly_elig = comp[(comp.week >= 26) & (comp.week < LAUNCH_WEEK)].groupby("week").client_id.nunique().mean()
print(f"Historical 60-day retention after a completed visit : {p0_hist:.1%}")
print(f"Historical no-show rate (booked)                    : {ns_base:.1%}")
print(f"Revenue per completed visit: mean Rs {pre[pre.is_completed].amount_paid.mean():,.0f}, SD Rs {rev_sd:,.0f}")
print(f"Eligible identified clients per week (chain-wide)   : {weekly_elig:,.0f}")

# %%
ALPHA, POWER = 0.05, 0.80
def n_prop(p0, mde): return NormalIndPower().solve_power(proportion_effectsize(p0 + mde, p0), alpha=ALPHA, power=POWER, ratio=1)
def n_mean(sd, mde): return TTestIndPower().solve_power(mde / sd, alpha=ALPHA, power=POWER, ratio=1)

rows = []
for mde in (0.02, 0.03, 0.04):
    for label, p0 in (("historical baseline", p0_hist), ("worst case p=0.50", 0.50)):
        rows.append({"MDE (abs.)": f"+{mde*100:.0f}pp", "baseline": label, "p0": round(p0, 3), "n per arm": int(np.ceil(n_prop(p0, mde)))})
sens = pd.DataFrame(rows); display(sens)

MDE_PRIMARY = 0.03
n_ret = max(n_prop(p0_hist, MDE_PRIMARY), n_prop(0.5, MDE_PRIMARY))            # conservative: worst-case variance
n_rev = n_mean(rev_sd, 40)                                                       # Rs 40 per visit (~3%)
n_ns = NormalIndPower().solve_power(proportion_effectsize(ns_base, ns_base - 0.02), alpha=ALPHA, power=POWER, ratio=1)
sizes = pd.DataFrame({"metric": ["Retention (primary, +3pp)", "Revenue/visit (+Rs 40)", "No-show rate (-2pp)"],
                      "n per arm": [int(np.ceil(x)) for x in (n_ret, n_rev, n_ns)]}); display(sizes)

n_arm = int(np.ceil(n_ret * 1.05))                     # 5% buffer for ineligible / contaminated clients
ELIG_SHARE, FOLLOW_UP_WEEKS = 0.90, int(np.ceil(60 / 7))
enrol_weeks = max(3, int(np.ceil(2 * n_arm / (weekly_elig * ELIG_SHARE))))       # ≥3 full weekly cycles to avoid day-of-week bias
total_weeks = enrol_weeks + FOLLOW_UP_WEEKS + 1
print(f"\nDESIGN → {n_arm:,} clients per arm ({2*n_arm:,} total) | enrol for {enrol_weeks} weeks | 60-day follow-up ({FOLLOW_UP_WEEKS} wks) | ≈{total_weeks} weeks end-to-end")
RESULTS["design"] = {"p0_hist": float(p0_hist), "ns_base": float(ns_base), "rev_sd": float(rev_sd), "weekly_eligible": float(weekly_elig),
                     "n_per_arm": n_arm, "n_total": 2 * n_arm, "enrol_weeks": enrol_weeks, "total_weeks": total_weeks,
                     "n_rev_per_arm": int(np.ceil(n_rev)), "n_ns_per_arm": int(np.ceil(n_ns)), "mde": MDE_PRIMARY}

fig, ax = plt.subplots(figsize=(7, 4))
grid = np.arange(500, 9001, 100)
for mde, col in zip((0.02, 0.03, 0.04), ("#B8BEC9", C_TREAT, C_CTRL)):
    pw = [NormalIndPower().power(proportion_effectsize(0.5 + mde, 0.5), nobs1=n, alpha=ALPHA, ratio=1) for n in grid]
    ax.plot(grid, pw, color=col, lw=2.2, label=f"MDE +{mde*100:.0f}pp")
ax.axhline(0.8, color="k", ls="--", lw=1); ax.axvline(n_ret, color=C_TREAT, ls=":", lw=1.2)
ax.set(xlabel="clients per arm", ylabel="power", title="Power curve for the primary metric (baseline 50%)"); ax.legend()
savefig("fig01_power_curve")

# %% [markdown]
# ---
# # Part 3 · Analysing the experiment dataset
# The experiment export has one row per randomised client with pre-randomisation covariates and 60-day outcomes.

# %%
ex = pd.read_csv(RAW / "experiment_clients.csv")
ex["treat"] = (ex.arm == "treatment").astype(int)
ex["new"] = (ex.segment == "New").astype(int)
print(ex.shape, "| duplicate client_ids:", ex.client_id.duplicated().sum(), "| missing in key columns:", int(ex[["arm", "retained_60d", "revenue_60d"]].isna().sum().sum()))
n_t, n_c = int(ex.treat.sum()), int((1 - ex.treat).sum())

# 1) Sample-ratio mismatch
exp_n = len(ex) / 2
chi_srm = ((n_t - exp_n) ** 2 + (n_c - exp_n) ** 2) / exp_n; p_srm = 1 - stats.chi2.cdf(chi_srm, 1)
print(f"\nSRM check (50/50): treatment={n_t:,} control={n_c:,} χ²={chi_srm:.2f} p={p_srm:.3f} →", "OK (no mismatch)" if p_srm > 0.001 else "MISMATCH – do not trust results")
srm_cuts = {}
for col in ("outlet_id", "enrol_week", "segment", "service_group"):
    chi2, p, *_ = stats.chi2_contingency(pd.crosstab(ex[col], ex.arm)); srm_cuts[col] = p
print("Arm-vs-covariate independence (χ² p-values):", {k: round(v, 3) for k, v in srm_cuts.items()})

# 2) Covariate balance (standardised mean differences; |SMD| < 0.1 is the usual bar)
def smd(x1, x0): return (x1.mean() - x0.mean()) / np.sqrt((x1.var() + x0.var()) / 2)
bal_vars = {"pre_visits_90d": ex.pre_visits_90d, "pre_revenue_90d": ex.pre_revenue_90d, "index_visit_amount": ex.index_visit_amount,
            "new client": ex.new, "service: Hair": (ex.service_group == "Hair") * 1, "service: Skin & Waxing": (ex.service_group == "Skin & Waxing") * 1,
            "service: Spa & Nails": (ex.service_group == "Spa & Nails") * 1}
bal = pd.DataFrame({k: {"control mean": v[ex.treat == 0].mean(), "treatment mean": v[ex.treat == 1].mean(), "SMD": smd(v[ex.treat == 1], v[ex.treat == 0])} for k, v in bal_vars.items()}).T
display(bal.round(3))
print(f"\nControl-arm retention by segment: new {ex[(ex.treat==0)&(ex.new==1)].retained_60d.mean():.1%}, returning {ex[(ex.treat==0)&(ex.new==0)].retained_60d.mean():.1%} (planning baseline from history: {p0_hist:.1%}; the blended experiment rate is lower because {ex.new.mean():.0%} of enrolled clients are new)")
RESULTS["balance"] = {"n_treat": n_t, "n_control": n_c, "srm_p": float(p_srm), "max_abs_smd": float(bal["SMD"].abs().max()),
                      "min_balance_p": float(min(srm_cuts.values()))}
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.barh(bal.index, bal["SMD"], color=C_TREAT); ax.axvline(0, color="k", lw=0.8)
ax.axvspan(-0.1, 0.1, color=C_GREY, alpha=0.35, label="|SMD| < 0.1"); ax.legend(loc="lower right")
ax.set(title="Randomisation balance (standardised mean difference)", xlabel="treatment − control, in SD units"); savefig("fig02_balance")

# %%
# 3) Effect estimates: t-test / z-test AND bootstrap, each with a 95% CI
def welch(a, b, alpha=0.05):
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    d = a.mean() - b.mean(); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); t = stats.t.ppf(1 - alpha / 2, dof)
    return d, d - t * se, d + t * se, 2 * (1 - stats.t.cdf(abs(d / se), dof))

def prop_test(y1, y0):
    n1, n0, x1, x0 = len(y1), len(y0), y1.sum(), y0.sum(); p1, p0 = x1 / n1, x0 / n0
    lo, hi = confint_proportions_2indep(x1, n1, x0, n0, method="newcomb")
    pp = (x1 + x0) / (n1 + n0); z = (p1 - p0) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    return p1 - p0, lo, hi, 2 * (1 - stats.norm.cdf(abs(z)))

def boot_diff(t_arrs, c_arrs, stat, B=2000, seed=7):
    r = np.random.default_rng(seed); nt, nc = len(t_arrs[0]), len(c_arrs[0]); draws = np.empty(B)
    for b in range(B):
        it, ic = r.integers(0, nt, nt), r.integers(0, nc, nc)
        draws[b] = stat(*[a[it] for a in t_arrs]) - stat(*[a[ic] for a in c_arrs])
    obs = stat(*t_arrs) - stat(*c_arrs)
    return obs, np.percentile(draws, 2.5), np.percentile(draws, 97.5), min(1, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))

T, Cn = ex[ex.treat == 1], ex[ex.treat == 0]
mean_stat = lambda x: x.mean()
ratio_stat = lambda ns, bk: ns.sum() / bk.sum()
res = []
def add(metric, ctrl, trt, test, boot, unit):
    res.append({"metric": metric, "control": ctrl, "treatment": trt, "diff": test[0], "ci_lo": test[1], "ci_hi": test[2], "p_value": test[3],
                "boot_lo": boot[1], "boot_hi": boot[2], "unit": unit})

add("Retention 60d (PRIMARY)", Cn.retained_60d.mean(), T.retained_60d.mean(), prop_test(T.retained_60d.values, Cn.retained_60d.values),
    boot_diff((T.retained_60d.values,), (Cn.retained_60d.values,), mean_stat), "share")
add("Revenue per client 60d (Rs)", Cn.revenue_60d.mean(), T.revenue_60d.mean(), welch(T.revenue_60d, Cn.revenue_60d),
    boot_diff((T.revenue_60d.values,), (Cn.revenue_60d.values,), mean_stat), "Rs")
add("Visits per client 60d", Cn.visits_60d.mean(), T.visits_60d.mean(), welch(T.visits_60d, Cn.visits_60d),
    boot_diff((T.visits_60d.values,), (Cn.visits_60d.values,), mean_stat), "visits")
ns_t, ns_c = ((T.noshows_60d.values, T.booked_60d.values), (Cn.noshows_60d.values, Cn.booked_60d.values))
ns_boot = boot_diff(ns_t, ns_c, ratio_stat)
ns_pt = (ratio_stat(*ns_t) - ratio_stat(*ns_c),)
add("No-show rate (booked appts)", ratio_stat(*ns_c), ratio_stat(*ns_t), (ns_pt[0], ns_boot[1], ns_boot[2], ns_boot[3]), ns_boot, "share")
add("[Guardrail] Avg discount %", Cn.avg_discount_pct.mean(), T.avg_discount_pct.mean(), welch(T.avg_discount_pct, Cn.avg_discount_pct),
    boot_diff((T.avg_discount_pct.dropna().values,), (Cn.avg_discount_pct.dropna().values,), mean_stat), "pp")
add("[Guardrail] Complaint rate", Cn.complaint_flag.mean(), T.complaint_flag.mean(), prop_test(T.complaint_flag.values, Cn.complaint_flag.values),
    boot_diff((T.complaint_flag.values,), (Cn.complaint_flag.values,), mean_stat), "share")
eff = pd.DataFrame(res)
sec = eff.index[eff.metric.isin(["Revenue per client 60d (Rs)", "Visits per client 60d", "No-show rate (booked appts)"])]
eff["p_holm"] = np.nan; eff.loc[sec, "p_holm"] = multipletests(eff.loc[sec, "p_value"], method="holm")[1]
display(eff.round(4))

# %%
prim = eff.iloc[0]; rev = eff.iloc[1]; nsr = eff.iloc[3]; dsc = eff.iloc[4]; cmp_ = eff.iloc[5]
ACH_ES = NormalIndPower().solve_power(nobs1=min(n_t, n_c), alpha=ALPHA, power=POWER, ratio=1)
ach_mde = float(np.sin(np.arcsin(np.sqrt(Cn.retained_60d.mean())) + ACH_ES / 2) ** 2 - Cn.retained_60d.mean())
RESULTS["ab"] = {"ret_ctrl": float(prim.control), "ret_trt": float(prim.treatment), "ret_diff": float(prim["diff"]), "ret_lo": float(prim.ci_lo), "ret_hi": float(prim.ci_hi),
                 "ret_p": float(prim.p_value), "ret_boot_lo": float(prim.boot_lo), "ret_boot_hi": float(prim.boot_hi),
                 "rev_ctrl": float(rev.control), "rev_trt": float(rev.treatment), "rev_diff": float(rev["diff"]), "rev_lo": float(rev.ci_lo), "rev_hi": float(rev.ci_hi),
                 "rev_p": float(rev.p_value), "rev_p_holm": float(rev.p_holm), "rev_boot_lo": float(rev.boot_lo), "rev_boot_hi": float(rev.boot_hi),
                 "ns_ctrl": float(nsr.control), "ns_trt": float(nsr.treatment), "ns_diff": float(nsr["diff"]), "ns_lo": float(nsr.ci_lo), "ns_hi": float(nsr.ci_hi),
                 "ns_p_holm": float(nsr.p_holm),
                 "disc_diff": float(dsc["diff"]), "disc_lo": float(dsc.ci_lo), "disc_hi": float(dsc.ci_hi),
                 "cmp_diff": float(cmp_["diff"]), "cmp_lo": float(cmp_.ci_lo), "cmp_hi": float(cmp_.ci_hi),
                 "achieved_mde": ach_mde, "n_per_arm": int(min(n_t, n_c))}
print(f"PRIMARY  retention: control {prim.control:.1%} → treatment {prim.treatment:.1%}; lift {prim['diff']*100:+.2f}pp, 95% CI [{prim.ci_lo*100:+.2f}, {prim.ci_hi*100:+.2f}] (bootstrap [{prim.boot_lo*100:+.2f}, {prim.boot_hi*100:+.2f}]), p={prim.p_value:.3f}")
print(f"Revenue per client: Rs {rev.control:,.0f} → Rs {rev.treatment:,.0f}; lift Rs {rev['diff']:+,.0f} [{rev.ci_lo:+,.0f}, {rev.ci_hi:+,.0f}], Holm p={rev.p_holm:.4f}")
print(f"Smallest effect this sample could reliably detect (80% power): ±{ach_mde*100:.1f}pp")

fig, ax = plt.subplots(figsize=(7.5, 3.8))
fr = eff.iloc[:4].copy(); rel = lambda c: c / fr.control * 100
ypos = np.arange(len(fr))[::-1]
ax.errorbar(rel(fr["diff"]), ypos, xerr=[rel(fr["diff"]) - rel(fr.ci_lo), rel(fr.ci_hi) - rel(fr["diff"])], fmt="o", color=C_TREAT, capsize=4, lw=2)
ax.axvline(0, color="k", lw=0.8); ax.set_yticks(ypos); ax.set_yticklabels(fr.metric)
ax.set(xlabel="relative change vs control (%) with 95% CI", title="Experiment effects, relative to control"); savefig("fig03_effects_forest")

# %% [markdown]
# ---
# # Part 4 · Was last quarter's change real? Difference-in-differences
# No experiment was run, so we compare **treated outlets (West & Central, 12)** with a **control region (South & East, 10)** before vs after
# the **6 July 2026** launch. Two things must hold for this to be credible: the regions move in parallel *before* launch, and nothing else
# changed for only one region at the same time. Seasonality (Aadi month, festive season) hits both regions, so DiD removes it.

# %%
df["svc_grp3"] = df.service_group
def panel_of(frame, by=("outlet_id", "week")):
    by = list(by)
    b = frame[~frame.is_walkin].groupby(by).agg(booked=("is_noshow", "size"), noshows=("is_noshow", "sum"))
    c = frame[frame.is_completed].groupby(by).agg(visits=("revenue", "size"), revenue=("revenue", "sum"))
    p = b.join(c, how="outer").fillna(0).reset_index()
    p["noshow_rate"] = p.noshows / p.booked; p["rev_per_visit"] = p.revenue / p.visits.replace(0, np.nan); p["log_rev"] = np.log(p.revenue.replace(0, np.nan))
    return p
panel = panel_of(df)
panel = panel[panel.week <= 76]                                   # week 77 has only 3 days of data (to 30-Sep)
tmap = rollout.assign(treated=rollout.change_launch_date.notna().astype(int)).set_index("outlet_id").treated
panel["treated"] = panel.outlet_id.map(tmap); panel["post"] = (panel.week >= LAUNCH_WEEK).astype(int); panel["D"] = panel.treated * panel.post
print(panel.shape, "| outlets:", panel.outlet_id.nunique(), "| weeks:", panel.week.nunique(), "| treated outlets:", panel.groupby('outlet_id').treated.first().sum())

def twfe(y, data, wcol=None, term="D", cluster=True, extra=""):
    d = data.dropna(subset=[y]).copy(); d["g"] = pd.factorize(d.outlet_id)[0]
    f = f"{y} ~ {term}{extra} + C(outlet_id) + C(week)"
    m = smf.wls(f, d, weights=d[wcol]) if wcol else smf.ols(f, d)
    r = m.fit(cov_type="cluster", cov_kwds={"groups": d["g"]}, use_t=True) if cluster else m.fit()
    ci = r.conf_int().loc[term]; return r.params[term], r.bse[term], ci[0], ci[1], r.pvalues[term], r
OUT = {"noshow_rate": ("No-show rate (pp)", "booked", 100), "rev_per_visit": ("Revenue per visit (Rs)", "visits", 1), "log_rev": ("Weekly revenue (log pts → %)", None, 100)}
main = {}
for y, (lab, w, scale) in OUT.items():
    b, se, lo, hi, p, _ = twfe(y, panel, w); main[y] = dict(b=b, se=se, lo=lo, hi=hi, p=p)
    print(f"{lab:32s} DiD = {b*scale:+8.2f}   95% CI [{lo*scale:+.2f}, {hi*scale:+.2f}]   p = {p:.4f}")

# %%
# Naive before/after comparisons that the business would have used
def pooled(frame, outcome):
    if outcome == "noshow_rate": f = frame[~frame.is_walkin]; return f.is_noshow.mean()
    f = frame[frame.is_completed]; return f.revenue.mean()
trt = df[df.treated == 1]
naive = {}
for outcome in ("noshow_rate", "rev_per_visit"):
    q2 = trt[(trt.week >= LAUNCH_WEEK - 13) & (trt.week < LAUNCH_WEEK)]; q3 = trt[(trt.week >= LAUNCH_WEEK) & (trt.week <= 76)]
    ly = trt[(trt.week >= LAUNCH_WEEK - 52) & (trt.week <= 76 - 52)]
    ctr = df[df.treated == 0]
    c_pre = ctr[(ctr.week >= LAUNCH_WEEK - 13) & (ctr.week < LAUNCH_WEEK)]; c_post = ctr[(ctr.week >= LAUNCH_WEEK) & (ctr.week <= 76)]
    naive[outcome] = {"naive_prev_quarter": pooled(q3, outcome) - pooled(q2, outcome), "naive_yoy_same_quarter": pooled(q3, outcome) - pooled(ly, outcome),
                      "control_region_same_change": pooled(c_post, outcome) - pooled(c_pre, outcome), "did_twfe": main[outcome]["b"]}
nv = pd.DataFrame(naive).T; display(nv.round(4))
RESULTS["did"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in main.items()}
RESULTS["naive"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in naive.items()}

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (outcome, sc, ttl, unit) in zip(axes, (("noshow_rate", 100, "No-show rate change", "pp"), ("rev_per_visit", 1, "Revenue per visit change", "Rs"))):
    vals = [nv.loc[outcome, c] * sc for c in ("naive_prev_quarter", "naive_yoy_same_quarter", "control_region_same_change", "did_twfe")]
    ax.bar(["Treated\nQ3 vs Q2", "Treated\nQ3 vs Q3 '25", "Control\nsame change", "DiD\n(causal)"], vals, color=[C_GREY, C_GREY, C_CTRL, C_TREAT])
    ax.axhline(0, color="k", lw=0.8); ax.set(title=ttl, ylabel=unit)
    for i, v in enumerate(vals): ax.text(i, v, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
savefig("fig04_naive_vs_did")

# %%
# Parallel-trends evidence: raw weekly series by region, then an event study
wk = panel.groupby(["treated", "week"]).apply(lambda g: pd.Series({"noshow": g.noshows.sum() / g.booked.sum(), "rpv": g.revenue.sum() / g.visits.sum()})).reset_index()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, col, ttl, sc in zip(axes, ("noshow", "rpv"), ("No-show rate (%)", "Revenue per visit (Rs)"), (100, 1)):
    for t, lab, c in ((1, "Treated (West & Central)", C_TREAT), (0, "Control (South & East)", C_CTRL)):
        g = wk[wk.treated == t]; ax.plot(g.week, g[col] * sc, color=c, lw=1.6, label=lab)
    ax.axvline(LAUNCH_WEEK - 0.5, color="k", ls="--", lw=1); ax.set(title=ttl, xlabel="week index (0 = 7 Apr 2025)")
axes[0].legend(); savefig("fig05_parallel_trends")

# %%
ev = panel[panel.week >= 1].copy(); ev["bin"] = np.floor((ev.week - LAUNCH_WEEK) / 4).astype(int)
bins = sorted(b for b in ev.bin.unique() if b != -1)
def evname(k): return f"ev_m{abs(k)}" if k < 0 else f"ev_p{k}"
for k in bins: ev[evname(k)] = ev.treated * (ev.bin == k)
event = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, (y, (lab, w, sc)) in zip(axes, [(k, OUT[k]) for k in ("noshow_rate", "rev_per_visit")]):
    d = ev.dropna(subset=[y]).copy(); d["g"] = pd.factorize(d.outlet_id)[0]
    f = f"{y} ~ " + " + ".join(evname(k) for k in bins) + " + C(outlet_id) + C(week)"
    r = (smf.wls(f, d, weights=d[w]) if w else smf.ols(f, d)).fit(cov_type="cluster", cov_kwds={"groups": d["g"]}, use_t=True)
    co = pd.DataFrame({"bin": bins, "b": [r.params[evname(k)] * sc for k in bins]}); ci = r.conf_int()
    co["lo"] = [ci.loc[evname(k), 0] * sc for k in bins]; co["hi"] = [ci.loc[evname(k), 1] * sc for k in bins]
    co = pd.concat([co, pd.DataFrame({"bin": [-1], "b": [0.0], "lo": [0.0], "hi": [0.0]})]).sort_values("bin")
    ax.errorbar(co.bin * 4 + 2, co.b, yerr=[co.b - co.lo, co.hi - co.b], fmt="o", color=C_TREAT, capsize=2.5, ms=4)
    ax.axhline(0, color="k", lw=0.8); ax.axvline(0, color="k", ls="--", lw=1)
    ax.set(title=f"Event study: {lab}", xlabel="weeks relative to launch (4-week bins, ref = weeks −4…−1)")
    pre_cols = [evname(k) for k in bins if k < 0]
    wt = r.wald_test(", ".join(f"{c} = 0" for c in pre_cols), use_f=True, scalar=True)
    event[y] = {"pre_trend_F": float(wt.statistic), "pre_trend_p": float(wt.pvalue)}
    print(f"{lab:26s} joint test that all {len(pre_cols)} pre-launch coefficients = 0:  F = {wt.statistic:.2f}, p = {float(wt.pvalue):.3f}   (caution: {len(pre_cols)} restrictions with only 22 clusters makes this F-test over-reject)")
savefig("fig06_event_study")
RESULTS["event"] = event

# %%
# Placebo: pretend the launch was in week 40 (12-Jan-2026) and use only pre-launch weeks → expect ≈ 0
pp = panel[panel.week < LAUNCH_WEEK].copy(); pp["D_fake"] = pp.treated * (pp.week >= 40)
placebo = {}
for y, (lab, w, sc) in OUT.items():
    b, se, lo, hi, p, _ = twfe(y, pp, w, term="D_fake"); placebo[y] = dict(b=b, lo=lo, hi=hi, p=p)
    print(f"Placebo {lab:30s} {b*sc:+7.2f}  [{lo*sc:+.2f}, {hi*sc:+.2f}]  p={p:.3f}")
# Differential pre-trend slope (per week) with FE
pp["tr_trend"] = pp.treated * pp.week; slope = {}
for y, (lab, w, sc) in OUT.items():
    b, se, lo, hi, p, _ = twfe(y, pp, w, term="tr_trend"); slope[y] = dict(b=b, p=p)
    print(f"Differential pre-trend {lab:30s} {b*sc:+.4f} per week   p={p:.3f}")
RESULTS["placebo"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in placebo.items()}
RESULTS["pretrend_slope"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in slope.items()}

# %%
# Few clusters (22): complement cluster-robust SEs with randomisation inference (re-assign "treated" labels across outlets)
def ri_pvalue(y, n_perm=5000):
    Y = panel.pivot(index="outlet_id", columns="week", values=y); assert not Y.isna().any().any()
    ids = Y.index.values; Yv = Y.values; post = (Y.columns.values >= LAUNCH_WEEK).astype(float)
    def tw(M): return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    Yt = tw(Yv)
    def beta(a): Dt = tw(a[:, None] * post[None, :]); return (Dt * Yt).sum() / (Dt ** 2).sum()
    actual = np.array([tmap[i] for i in ids], float); b0 = beta(actual); r = np.random.default_rng(11)
    perm = [beta(r.permutation(actual)) for _ in range(n_perm)]
    return b0, float(np.mean(np.abs(perm) >= abs(b0)))
ri = {y: ri_pvalue(y) for y in ("noshow_rate", "rev_per_visit")}
for y, (b0, p) in ri.items(): print(f"Randomisation inference {y:14s} unweighted DiD = {b0*OUT[y][2]:+.2f}, permutation p = {p:.4f}")
# Leave-one-outlet-out
loo = {}
for y in ("noshow_rate", "rev_per_visit"):
    est = [twfe(y, panel[panel.outlet_id != o], OUT[y][1], cluster=False)[0] * OUT[y][2] for o in panel.outlet_id.unique()]
    loo[y] = (min(est), max(est)); print(f"Leave-one-outlet-out range {y:14s}: {min(est):+.2f} … {max(est):+.2f}")
RESULTS["ri"] = {y: {"coef": float(v[0]), "p": v[1]} for y, v in ri.items()}; RESULTS["loo"] = {y: list(map(float, v)) for y, v in loo.items()}

# %% [markdown]
# ---
# # Part 5 · Segmentation: who gained and who lost?
# Subgroup estimates are noisy, and with many cuts some will look "significant" by chance. We therefore (i) test heterogeneity formally and
# (ii) control the false-discovery rate with Benjamini-Hochberg. Subgroup findings that survive are *evidence*; those that do not are *hypotheses*.

# %%
def sub_effect(frame, key):
    out = []
    for lvl, g in frame.groupby(key):
        t, c = g[g.treat == 1], g[g.treat == 0]
        d, lo, hi, p = prop_test(t.retained_60d.values, c.retained_60d.values)
        rd = welch(t.revenue_60d, c.revenue_60d)
        out.append({key: lvl, "n": len(g), "ctrl_ret": c.retained_60d.mean(), "lift_pp": d * 100, "lo_pp": lo * 100, "hi_pp": hi * 100, "p": p, "rev_lift_Rs": rd[0], "rev_p": rd[3]})
    return pd.DataFrame(out)
seg = sub_effect(ex, "segment"); svc = sub_effect(ex, "service_group"); out_ = sub_effect(ex, "outlet_id")
allp = pd.concat([seg.assign(cut="segment").rename(columns={"segment": "level"}), svc.assign(cut="service_group").rename(columns={"service_group": "level"}),
                  out_.assign(cut="outlet").rename(columns={"outlet_id": "level"})], ignore_index=True)
allp["p_bh"] = multipletests(allp.p, method="fdr_bh")[1]
display(allp[allp.cut != "outlet"][["cut", "level", "n", "ctrl_ret", "lift_pp", "lo_pp", "hi_pp", "p", "p_bh", "rev_lift_Rs"]].round(3))

# Formal heterogeneity tests (Wald test on treatment×group interaction terms, logit)
het = {}
for g in ("segment", "service_group", "outlet_id"):
    m0 = smf.logit(f"retained_60d ~ treat + C({g})", ex).fit(disp=0); m1 = smf.logit(f"retained_60d ~ treat * C({g})", ex).fit(disp=0)
    lr = 2 * (m1.llf - m0.llf); dfree = m1.df_model - m0.df_model; het[g] = {"LR": lr, "df": dfree, "p": 1 - stats.chi2.cdf(lr, dfree)}
    print(f"Heterogeneity across {g:14s}: LR χ²={lr:6.2f} (df={int(dfree)}), p={het[g]['p']:.3f}")
RESULTS["het"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in het.items()}
RESULTS["seg"] = {"new": seg[seg.segment == "New"].iloc[0].drop("segment").to_dict(), "returning": seg[seg.segment == "Returning"].iloc[0].drop("segment").to_dict()}
RESULTS["svc"] = {r.service_group: {"lift_pp": float(r.lift_pp), "lo": float(r.lo_pp), "hi": float(r.hi_pp), "p": float(r.p)} for r in svc.itertuples()}
RESULTS["outlet_bh_min_p"] = float(allp[allp.cut == "outlet"].p_bh.min()); RESULTS["n_outlets_raw_sig"] = int((allp[allp.cut == "outlet"].p < 0.05).sum())

fig, ax = plt.subplots(figsize=(7, 6.2)); o = out_.sort_values("lift_pp").reset_index(drop=True)
ax.errorbar(o.lift_pp, o.index, xerr=[o.lift_pp - o.lo_pp, o.hi_pp - o.lift_pp], fmt="o", color=C_CTRL, ecolor=C_GREY, capsize=2, ms=4)
ax.axvline(0, color="k", lw=0.8); ax.axvline(prim["diff"] * 100, color=C_TREAT, ls="--", label="overall effect"); ax.legend()
ax.set_yticks(o.index); ax.set_yticklabels(o.outlet_id); ax.set(xlabel="retention lift (pp) with 95% CI", title="Retention lift by outlet (each CI is wide: ~220 clients/arm)")
savefig("fig07_outlet_heterogeneity")

# %%
# Segmenting last quarter's rollout (DiD) by service group
rows = []
for g in ("Hair", "Skin & Waxing", "Spa & Nails"):
    pg = panel_of(df[df.service_group == g]); pg = pg[pg.week <= 76].copy()
    pg["treated"] = pg.outlet_id.map(tmap); pg["post"] = (pg.week >= LAUNCH_WEEK).astype(int); pg["D"] = pg.treated * pg.post
    for y, (lab, w, sc) in (("noshow_rate", OUT["noshow_rate"]), ("rev_per_visit", OUT["rev_per_visit"])):
        b, se, lo, hi, p, _ = twfe(y, pg, w); rows.append({"service_group": g, "outcome": lab, "did": b * sc, "lo": lo * sc, "hi": hi * sc, "p": p})
did_seg = pd.DataFrame(rows); display(did_seg.round(3))
RESULTS["did_service"] = did_seg.round(4).to_dict("records")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, lab in zip(axes, did_seg.outcome.unique()):
    d = did_seg[did_seg.outcome == lab].reset_index(drop=True)
    ax.errorbar(d.did, d.index, xerr=[d.did - d.lo, d.hi - d.did], fmt="o", color=C_TREAT, capsize=4)
    ax.axvline(0, color="k", lw=0.8); ax.set_yticks(d.index); ax.set_yticklabels(d.service_group); ax.set(title=f"DiD by service group: {lab}")
savefig("fig08_did_by_service")

# %% [markdown]
# ---
# # Part 6 · Stretch: CUPED and regression adjustment
# **CUPED** subtracts the part of the outcome that is predictable from pre-randomisation behaviour (here: spend before enrolment).
# Because it uses only pre-treatment data it cannot bias the effect, but it removes noise: variance shrinks by a factor of (1 − ρ²).

# %%
ex["X"] = ex.pre_revenue_90d + ex.index_visit_amount                       # all spend observed before randomisation
theta = np.cov(ex.revenue_60d, ex.X)[0, 1] / ex.X.var(); rho = np.corrcoef(ex.revenue_60d, ex.X)[0, 1]
ex["rev_cuped"] = ex.revenue_60d - theta * (ex.X - ex.X.mean())
raw_e = welch(ex.loc[ex.treat == 1, "revenue_60d"], ex.loc[ex.treat == 0, "revenue_60d"])
cup_e = welch(ex.loc[ex.treat == 1, "rev_cuped"], ex.loc[ex.treat == 0, "rev_cuped"])
vr = 1 - ex.rev_cuped.var() / ex.revenue_60d.var()
# Full regression adjustment (ANCOVA) for both outcomes
covs = "index_visit_amount + pre_revenue_90d + pre_visits_90d + C(segment) + C(service_group) + C(outlet_id)"
m_rev = smf.ols(f"revenue_60d ~ treat + {covs}", ex).fit(cov_type="HC3"); m_ret = smf.ols(f"retained_60d ~ treat + {covs}", ex).fit(cov_type="HC3")
adj = pd.DataFrame({
    "Revenue per client (Rs)": {"raw diff": raw_e[0], "raw CI width": raw_e[2] - raw_e[1], "CUPED diff": cup_e[0], "CUPED CI width": cup_e[2] - cup_e[1],
                                "ANCOVA diff": m_rev.params["treat"], "ANCOVA CI width": np.diff(m_rev.conf_int().loc["treat"])[0]},
    "Retention (pp)": {"raw diff": prim["diff"] * 100, "raw CI width": (prim.ci_hi - prim.ci_lo) * 100, "CUPED diff": np.nan, "CUPED CI width": np.nan,
                       "ANCOVA diff": m_ret.params["treat"] * 100, "ANCOVA CI width": np.diff(m_ret.conf_int().loc["treat"])[0] * 100}})
display(adj.round(3))
r2_rev = 1 - m_rev.resid.var() / ex.revenue_60d.var(); r2_ret = 1 - m_ret.resid.var() / ex.retained_60d.var()
print(f"ρ(revenue_60d, pre-spend) = {rho:.3f} → CUPED variance reduction {vr:.1%} | ANCOVA variance reduction: revenue {r2_rev:.1%}, retention {r2_ret:.1%}")

# How much shorter could the test have been?  Precision after k enrolment weeks, raw vs adjusted
rows = []
W = int(ex.enrol_week.max())
for k in range(1, W + 1):
    s = ex[ex.enrol_week <= k]; th = np.cov(s.revenue_60d, s.X)[0, 1] / s.X.var(); yc = s.revenue_60d - th * (s.X - s.X.mean()); s = s.assign(yc=yc)
    a = welch(s[s.treat == 1].revenue_60d, s[s.treat == 0].revenue_60d); b = welch(s[s.treat == 1].yc, s[s.treat == 0].yc)
    rows.append({"enrolment weeks": k, "clients": len(s), "raw half-width (Rs)": (a[2] - a[1]) / 2, "CUPED half-width (Rs)": (b[2] - b[1]) / 2})
prec = pd.DataFrame(rows); display(prec.round(1))
target = prec.loc[prec["enrolment weeks"] == W, "raw half-width (Rs)"].iloc[0]
weeks_needed = W * (1 - vr)                                                # n ∝ variance
saving_weeks = W - weeks_needed; saving_pct = vr
print(f"Same precision as the full {W}-week raw analysis needs ≈ {weeks_needed:.1f} enrolment weeks with CUPED → ≈{saving_weeks:.1f} weeks ({saving_pct:.0%}) shorter enrolment.")
print(f"(Total test length also includes the fixed 60-day follow-up, so end-to-end saving = {saving_weeks:.1f} of ≈{W + 9 + 1} weeks.)")
RESULTS["cuped"] = {"theta": float(theta), "rho": float(rho), "var_reduction": float(vr), "raw_ci_width": float(raw_e[2] - raw_e[1]), "cuped_ci_width": float(cup_e[2] - cup_e[1]),
                    "cuped_diff": float(cup_e[0]), "cuped_lo": float(cup_e[1]), "cuped_hi": float(cup_e[2]), "cuped_p": float(cup_e[3]),
                    "ancova_rev_diff": float(m_rev.params["treat"]), "ancova_rev_p": float(m_rev.pvalues["treat"]), "ancova_rev_r2": float(r2_rev),
                    "ancova_ret_diff": float(m_ret.params["treat"]), "ancova_ret_lo": float(m_ret.conf_int().loc["treat", 0]), "ancova_ret_hi": float(m_ret.conf_int().loc["treat", 1]),
                    "ancova_ret_p": float(m_ret.pvalues["treat"]), "ancova_ret_r2": float(r2_ret), "ret_ci_width_ratio": float(np.diff(m_ret.conf_int().loc["treat"])[0] / (prim.ci_hi - prim.ci_lo)),
                    "weeks_needed": float(weeks_needed), "weeks_saved": float(saving_weeks), "enrol_weeks_actual": W}
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(prec["enrolment weeks"], prec["raw half-width (Rs)"], "o-", color=C_GREY, lw=2, label="raw difference")
ax.plot(prec["enrolment weeks"], prec["CUPED half-width (Rs)"], "o-", color=C_TREAT, lw=2, label="CUPED")
ax.axhline(target, color="k", ls=":", lw=1); ax.set_xticks(range(1, W + 1)); ax.legend()
ax.set(xlabel="weeks of enrolment", ylabel="95% CI half-width (Rs per client)", title="CUPED reaches the same precision sooner"); savefig("fig09_cuped_precision")

# %% [markdown]
# ---
# # Part 7 · What could make the causal estimate wrong?
# Each threat is paired with the check performed (or the reason it cannot be checked).

# %%
# Robustness table for the DiD
pre_df = panel[panel.week < LAUNCH_WEEK]
pre_lvl = pre_df.groupby("treated").apply(lambda g: pd.Series({"no-show rate %": g.noshows.sum() / g.booked.sum() * 100, "revenue/visit Rs": g.revenue.sum() / g.visits.sum(), "weekly visits per outlet": g.visits.mean()}))
pre_lvl.index = ["Control (South & East)", "Treated (West & Central)"]; display(pre_lvl.round(1))
RESULTS["pre_levels"] = pre_lvl.round(3).to_dict("index")

# Booked-clients-only revenue per visit (drops walk-ins whose identity/ mix may differ)
panel["tr_trend"] = panel.treated * panel.week
trend_adj = {y: twfe(y, panel, OUT[y][1], extra=" + tr_trend") for y in ("noshow_rate", "rev_per_visit")}
pb = panel_of(df[~df.is_walkin]); pb = pb[pb.week <= 76].copy(); pb["treated"] = pb.outlet_id.map(tmap); pb["post"] = (pb.week >= LAUNCH_WEEK).astype(int); pb["D"] = pb.treated * pb.post
b_bk = twfe("rev_per_visit", pb, "visits")
uw = {y: twfe(y, panel, None) for y in ("noshow_rate", "rev_per_visit")}
rob = pd.DataFrame({
    "No-show rate (pp)": {"Main DiD (weighted, clustered)": main["noshow_rate"]["b"] * 100, "Unweighted": uw["noshow_rate"][0] * 100, "Placebo (fake launch wk 40)": placebo["noshow_rate"]["b"] * 100,
                          "DiD + treated-specific linear trend": trend_adj["noshow_rate"][0] * 100, "Leave-one-outlet-out min": loo["noshow_rate"][0], "Leave-one-outlet-out max": loo["noshow_rate"][1], "Randomisation-inference p": ri["noshow_rate"][1]},
    "Revenue per visit (Rs)": {"Main DiD (weighted, clustered)": main["rev_per_visit"]["b"], "Unweighted": uw["rev_per_visit"][0], "Placebo (fake launch wk 40)": placebo["rev_per_visit"]["b"],
                               "DiD + treated-specific linear trend": trend_adj["rev_per_visit"][0], "Leave-one-outlet-out min": loo["rev_per_visit"][0], "Leave-one-outlet-out max": loo["rev_per_visit"][1], "Randomisation-inference p": ri["rev_per_visit"][1]}})
display(rob.round(3))
print(f"Revenue per visit, booked clients only (walk-ins excluded): {b_bk[0]:+.1f} Rs  [{b_bk[2]:+.1f}, {b_bk[3]:+.1f}]")
RESULTS["trend_adj"] = {y: {"b": float(v[0]), "lo": float(v[2]), "hi": float(v[3]), "p": float(v[4])} for y, v in trend_adj.items()}
for y, v in trend_adj.items(): print(f"Trend-adjusted DiD {y:14s}: {v[0]*OUT[y][2]:+.2f}  [{v[2]*OUT[y][2]:+.2f}, {v[3]*OUT[y][2]:+.2f}]  p={v[4]:.3f}")
RESULTS["booked_only_rev"] = {"b": float(b_bk[0]), "lo": float(b_bk[2]), "hi": float(b_bk[3])}

# %% [markdown]
# | # | Threat | What could go wrong | Evidence / mitigation |
# |---|---|---|---|
# | 1 | **Seasonality** | Aadi month (mid-Jul → mid-Aug), festive and wedding seasons shift demand, no-shows and ticket size | Both regions share the season. DiD subtracts it; Part 4 shows naive Q3-vs-Q2 and year-on-year comparisons differ from the DiD estimate |
# | 2 | **Parallel trends fails** | Treated region may have been drifting differently anyway | Event study, differential-slope test and placebo launch are all reported. Revenue per visit looks clean; the **no-show gap shows mild pre-launch drift** (placebo p≈0.04), so a trend-adjusted DiD is also reported: smaller, but still clearly negative |
# | 3 | **Control region is not comparable** | West & Central may be wealthier or growing faster | Levels differ (table above), which DiD allows; trends are what matter. Region was **not randomised**, so unobserved shocks remain possible |
# | 4 | **Coincident events** | A competitor opening, local festival or price change in only one region at the same time | Cannot be tested with this data. The business must confirm nothing else changed on/after 6 July |
# | 5 | **Spillovers / contamination** | Clients near the boundary visit both regions; control clients hear of the loyalty scheme | Would bias the estimate toward zero. Client IDs are per outlet in the export, so cross-outlet movement is not observable |
# | 6 | **Few clusters** | 22 outlets → cluster-robust SEs can be too small | Complemented with randomisation inference (permutation p-values) and leave-one-outlet-out checks |
# | 7 | **Metric definition** | Treating no-shows as cancellations hides the very outcome the change targets | Part 1 separates them; ~70% of "cancellations" are no-shows |
# | 8 | **Walk-ins without IDs** | Cannot be followed → retention and no-show are measured only on booked clients | Revenue DiD repeated with booked clients only (above) |
# | 9 | **Survivor / conditioning bias** | Revenue per *visit* or no-show *rate* conditions on a post-treatment outcome (who books) | The A/B test uses revenue per randomised client (includes zeros); both views are shown |
# | 10 | **Multiple comparisons** | 27 subgroup tests will throw up false positives | Holm for secondary metrics, Benjamini-Hochberg for subgroups, plus omnibus heterogeneity tests |
# | 11 | **Novelty effect** | Early uplift fades once the message becomes routine | Not testable in 4 weeks of enrolment; recommend a hold-out group at rollout |
# | 12 | **Simulated data** | Results describe the simulation, not a real chain | Methods transfer unchanged. Replace `data/raw/*` with real files to re-run |

# %% [markdown]
# ---
# # Part 8 · Decision
# Applying the rule written in Part 2 *before* looking at the data.

# %%
ab = RESULTS["ab"]
def gstat(lo, hi, margin): return "BREACH" if lo > margin else ("OK" if hi < margin else "INCONCLUSIVE")
gs = {"avg_discount": gstat(ab["disc_lo"], ab["disc_hi"], 1.5), "complaints": gstat(ab["cmp_lo"] * 100, ab["cmp_hi"] * 100, 0.5)}
RESULTS["guardrails"] = gs; print("Guardrail status:", gs)
guard_breach = "BREACH" in gs.values()
if ab["ret_lo"] > 0 and not guard_breach: decision = "GO"
elif ab["ret_hi"] < 0.01 or guard_breach: decision = "NO-GO"
else: decision = "EXTEND"
RESULTS["decision_experiment"] = decision

n_needed_confirm = int(np.ceil(NormalIndPower().solve_power(proportion_effectsize(ab["ret_ctrl"] + ab["ret_diff"], ab["ret_ctrl"]), alpha=ALPHA, power=POWER, ratio=1)))
RESULTS["n_needed_to_confirm_observed_effect"] = n_needed_confirm
did_ok = (RESULTS["did"]["noshow_rate"]["hi"] < 0) and (RESULTS["did"]["rev_per_visit"]["lo"] > 0)
RESULTS["decision_rollout"] = "KEEP" if did_ok else "REVIEW"
print(f"Experiment (rebooking nudge) → {decision}")
print(f"   retention lift {ab['ret_diff']*100:+.2f}pp, 95% CI [{ab['ret_lo']*100:+.2f}, {ab['ret_hi']*100:+.2f}]; guardrail breach: {guard_breach}")
print(f"   clients per arm needed to confirm the *observed* lift at 80% power: {n_needed_confirm:,} (have {ab['n_per_arm']:,})")
print(f"Last quarter's rollout → {RESULTS['decision_rollout']}  (no-show DiD CI [{RESULTS['did']['noshow_rate']['lo']*100:+.2f}, {RESULTS['did']['noshow_rate']['hi']*100:+.2f}]pp; revenue/visit CI [{RESULTS['did']['rev_per_visit']['lo']:+.1f}, {RESULTS['did']['rev_per_visit']['hi']:+.1f}] Rs)")

# %%
with open(ROOT / "docs" / "results.json", "w") as f: json.dump(RESULTS, f, indent=2, default=float)
print("Saved docs/results.json and", len(list(FIG.glob('*.png'))), "figures")

# %%
r_, d_, c_ = RESULTS["ab"], RESULTS["did"], RESULTS["cuped"]
display(Markdown(f"""## Key findings
**Rebooking-nudge experiment (n = {r_['n_per_arm']*2:,}).** Retention {r_['ret_ctrl']:.1%} → {r_['ret_trt']:.1%} ({r_['ret_diff']*100:+.2f}pp, 95% CI {r_['ret_lo']*100:+.2f} to {r_['ret_hi']*100:+.2f}); revenue per client {r_['rev_diff']:+,.0f} Rs (CI {r_['rev_lo']:+,.0f} to {r_['rev_hi']:+,.0f}).
Decision by the pre-set rule: **{RESULTS['decision_experiment']}**. Guardrails: {RESULTS['guardrails']}.

**Last quarter's rollout (difference-in-differences).** No-show rate {d_['noshow_rate']['b']*100:+.2f}pp (CI {d_['noshow_rate']['lo']*100:+.2f} to {d_['noshow_rate']['hi']*100:+.2f}); trend-adjusted {RESULTS['trend_adj']['noshow_rate']['b']*100:+.2f}pp.
Revenue per visit {d_['rev_per_visit']['b']:+.1f} Rs (CI {d_['rev_per_visit']['lo']:+.1f} to {d_['rev_per_visit']['hi']:+.1f}), versus a naive Q3-vs-Q2 comparison of {RESULTS['naive']['rev_per_visit']['naive_prev_quarter']:+.0f} Rs, which is inflated by seasonality.
Verdict: **{RESULTS['decision_rollout']}** the change.

**CUPED** removes {c_['var_reduction']:.0%} of the variance in revenue per client, i.e. about {c_['weeks_saved']:.1f} fewer enrolment weeks for the same precision."""))

# Salon Experiment & Causal Analysis

YuvaIntern data-science project: design an A/B test and measure the true impact of a business change for a fictional
Coimbatore salon & spa chain (22 outlets, ~300,000 appointment rows).

> **Data note.** The brief did not include a dataset, so `src/generate_data.py` simulates one with every problem the brief
> lists (no-shows labelled as cancellations, outlet-specific service names, walk-ins without client IDs, duplicates, mixed date
> formats) and a **known ground truth** used to validate the methods (report, Appendix A). To use real data, replace the files in
> `data/raw/` with files that have the same columns and re-run the notebook.

## What is in here

| Path | Contents |
|---|---|
| `notebooks/salon_causal_analysis.ipynb` | Full analysis, executed: cleaning, A/B design and power analysis, experiment analysis, difference-in-differences, segmentation, CUPED, threats to validity, decision |
| `src/generate_data.py` | Reproducible synthetic data generator (fixed seeds) |
| `data/raw/` | `appointments.csv.gz`, `experiment_clients.csv`, `outlets.csv`, `rollout_log.csv` |
| `figures/` | The nine charts used in the report |
| `docs/` | Project report (.docx), one-page decision memo (.docx), `results.json`, `build_docs.js` |

## Quick start

```bash
pip install -r requirements.txt
python src/generate_data.py                 # optional: regenerates data/raw
cd notebooks && jupyter nbconvert --to notebook --execute --inplace salon_causal_analysis.ipynb
```

## Headline results

| Question | Result |
|---|---|
| Was last quarter's change real? (DiD, 12 treated vs 10 control outlets) | No-show rate **-3.2pp** (95% CI -4.0 to -2.4; -2.4pp after trend adjustment). Revenue per visit **+Rs 35** (CI +8 to +62); a naive Q3-vs-Q2 comparison shows +Rs 74 because of seasonality. **Decision: KEEP.** |
| Rebooking-nudge A/B test (9,800 clients) | 60-day retention 52.4% -> 54.1%, **+1.6pp** (CI -0.4 to +3.6); revenue per client **+Rs 96** (CI +25 to +167). Effect concentrated in new clients (+4.8pp). **Decision: EXTEND.** |
| CUPED | Removes ~19% of variance; ~1 fewer enrolment week for the same precision |

## Method summary

1. **Cleaning** - no-show vs genuine cancellation (cancellation lead time), service-name harmonisation, walk-ins, de-duplication, per-outlet date parsing; every rule asserted.
2. **Design** - hypothesis, primary/secondary/guardrail metrics, power analysis (worst-case variance), duration, decision rule fixed in advance.
3. **Experiment analysis** - sample-ratio mismatch, balance (SMD), Welch t-test / Newcombe interval / bootstrap, Holm correction.
4. **Difference-in-differences** - two-way fixed effects with clustered SEs, event study, placebo launch, differential-trend test, trend-adjusted DiD, randomisation inference, leave-one-outlet-out.
5. **Segmentation** - client type, service group, outlet; likelihood-ratio heterogeneity tests; Benjamini-Hochberg FDR.
6. **CUPED / ANCOVA** - variance reduction and implied test-length saving.
7. **Threats to validity** - twelve threats, each with a check or an explicit "cannot be tested".

## Data dictionary (`data/raw/appointments.csv.gz`)

| Column | Meaning |
|---|---|
| `appointment_id` | Appointment key (duplicated on ~0.4% of rows in the raw file) |
| `outlet_id`, `appointment_date`, `appointment_time` | Where and when (three outlets use DD/MM/YYYY) |
| `client_id` | Outlet-specific client key; **blank = walk-in** |
| `stylist_id`, `booking_channel` | Stylist and channel (App / WhatsApp / Phone / Walk-in); ~2-3% missing |
| `service_name` | Free-text service name, **94 spellings** across outlets |
| `status` | Completed / COMPLETED / Done / Cancelled / CANCELLED / Canceled |
| `cancel_lead_hours` | Hours before the appointment that a cancellation was made; blank or negative = **no-show recorded as cancellation** |
| `service_price`, `product_sales`, `discount_amount`, `amount_paid` | Rupees; `amount_paid` is 0 unless completed |

`experiment_clients.csv`: one row per randomised client - `arm`, `enrol_week`, `segment`, `service_group`, pre-experiment covariates
(`pre_visits_90d`, `pre_revenue_90d`, `index_visit_amount`) and 60-day outcomes (`retained_60d`, `visits_60d`, `revenue_60d`,
`booked_60d`, `noshows_60d`, `avg_discount_pct`, `complaint_flag`).

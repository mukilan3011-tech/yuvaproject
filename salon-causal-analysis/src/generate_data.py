"""
Synthetic data generator for the "Salon Experiment & Causal Analysis" project.

The YuvaIntern brief did not ship a dataset, so this script builds one that has every
problem the brief lists (22 outlets, ~300k rows, no-shows labelled as cancellations,
outlet-specific service names, walk-ins without client IDs) plus a known ground truth:

  * Last-quarter rollout (WhatsApp reminders + loyalty points), treated region only,
    launched 2026-07-06.  TRUE effects: no-show rate -2.5pp, ~+Rs 32 revenue/visit.
    A seasonal (Aadi-month / festive) pattern makes a naive pre/post comparison look better
    than the true effect.
  * A separate client-level A/B test of a "rebook within 21 days" offer, with pre-period
    covariates (for CUPED) and heterogeneous effects.

Swap in the real files with the same column names and nothing else needs to change.
Usage:  python src/generate_data.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

START = pd.Timestamp("2025-04-07")      # Monday, week 0
END = pd.Timestamp("2026-09-30")
N_WEEKS = 78
LAUNCH_DATE = pd.Timestamp("2026-07-06")  # rollout in treated region
LAUNCH_WEEK = (LAUNCH_DATE - START).days // 7   # 65

TRUE_NOSHOW_EFFECT = -0.025
TRUE_PRODUCT_ATTACH_LIFT = 0.08
TRUE_VISIT_RATE_LIFT = 0.06

# ---------------------------------------------------------------- outlets
TREATED = ["RS Puram", "Gandhipuram", "Saibaba Colony", "Race Course", "Town Hall", "Vadavalli",
           "Ganapathy", "Thudiyalur", "Saravanampatti", "Kalapatti", "Peelamedu", "Avinashi Road"]
CONTROL = ["Singanallur", "Ukkadam", "Kuniyamuthur", "Podanur", "Sulur", "Vilankurichi",
           "Irugur", "Ramanathapuram", "Pollachi Road", "Kovaipudur"]

MONTH_DEMAND = {1: 1.10, 2: 1.00, 3: 0.98, 4: 1.12, 5: 1.18, 6: 1.10,
                7: 0.88, 8: 0.85, 9: 0.95, 10: 1.15, 11: 1.25, 12: 1.08}
Q3_MONTHS = (7, 8, 9)

SERVICES = {  # canonical: (share, base price Rs, raw name variants)
    "haircut": (0.30, 400, ["Haircut", "Hair Cut", "Mens Haircut", "Hair cut - Men", "HAIRCUT", "Women Haircut", "Haircut & Styling"]),
    "beard": (0.10, 200, ["Beard Trim", "Beard Styling", "Shave & Beard", "Beard Trimming", "Shave"]),
    "colour": (0.12, 2200, ["Hair Colour", "Hair Color", "Global Colour", "Colouring", "Hair Colouring", "Colour - Global"]),
    "facial": (0.14, 1400, ["Facial", "Face Facial", "Gold Facial", "Fruit Facial", "Facial - Basic", "Cleanup & Facial"]),
    "manipedi": (0.10, 1100, ["Manicure & Pedicure", "Mani-Pedi", "Manicure", "Pedicure", "Mani Pedi Combo"]),
    "waxing": (0.08, 800, ["Waxing", "Full Arms Wax", "Wax - Full Body", "Waxing (Arms/Legs)"]),
    "hairspa": (0.08, 1600, ["Hair Spa", "Hairspa", "Hair Spa Treatment", "Spa - Hair"]),
    "massage": (0.07, 2500, ["Body Massage", "Spa Massage", "Aroma Massage", "Full Body Spa", "Relaxing Massage", "Massage Therapy"]),
    "bridal": (0.01, 9000, ["Bridal Package", "Bridal Makeup", "Bride Package", "Wedding Package"]),
}
SVC_KEYS = list(SERVICES)
SVC_P = np.array([SERVICES[k][0] for k in SVC_KEYS]); SVC_P = SVC_P / SVC_P.sum()
SVC_PRICE = np.array([SERVICES[k][1] for k in SVC_KEYS], dtype=float)

WEEKDAY_P = np.array([0.10, 0.10, 0.11, 0.12, 0.15, 0.22, 0.20])
HOUR_P = np.array([0.06, 0.09, 0.10, 0.09, 0.08, 0.09, 0.11, 0.13, 0.13, 0.08, 0.04]); HOUR_P /= HOUR_P.sum()  # 10..20


def build_outlets(rng):
    rows = []
    names = [(n, "West & Central", 1) for n in TREATED] + [(n, "South & East", 0) for n in CONTROL]
    for i, (n, region, tr) in enumerate(names, start=1):
        rows.append(dict(outlet_id=f"O{i:02d}", outlet_name=n, region=region, treated=tr,
                         size=float(np.exp(rng.normal(0, 0.22))), price_mult=float(rng.uniform(0.92, 1.18)),
                         noshow_fe=float(rng.normal(0, 0.014)), n_stylists=int(rng.integers(6, 13)),
                         date_fmt="%Y-%m-%d"))
    out = pd.DataFrame(rows)
    # three outlets export DD/MM/YYYY from an older POS
    out.loc[out.sample(3, random_state=7).index, "date_fmt"] = "%d/%m/%Y"
    return out


def season_weeks():
    return np.array([MONTH_DEMAND[(START + pd.Timedelta(weeks=w, days=3)).month] for w in range(N_WEEKS)])


def simulate_outlet(o, rng, season, svc_style, status_style):
    n_cl = int(2300 * o.size)
    initial = rng.random(n_cl) < 0.55
    start_w = np.where(initial, 0, rng.integers(0, N_WEEKS, n_cl))
    end_w = start_w + rng.exponential(45, n_cl)
    lam = rng.gamma(2.0, 0.07, n_cl)
    weeks = np.arange(N_WEEKS)
    active = (weeks[None, :] >= start_w[:, None]) & (weeks[None, :] < end_w[:, None])
    post = (weeks >= LAUNCH_WEEK) & bool(o.treated)
    mu = lam[:, None] * season[None, :] * active * (1 + TRUE_VISIT_RATE_LIFT * post[None, :])
    counts = rng.poisson(mu)
    ci, wi = np.nonzero(counts)
    reps = counts[ci, wi]
    cl_idx = np.repeat(ci, reps); wk = np.repeat(wi, reps)
    booked = pd.DataFrame({"client_num": cl_idx, "week": wk, "walkin": False})
    # walk-ins (no client ID): ~30% on top of booked volume
    wk_counts = np.bincount(wk, minlength=N_WEEKS)
    w_n = rng.poisson(0.30 * wk_counts)
    walk = pd.DataFrame({"client_num": -1, "week": np.repeat(weeks, w_n), "walkin": True})
    df = pd.concat([booked, walk], ignore_index=True)
    n = len(df)
    day = rng.choice(7, n, p=WEEKDAY_P)
    df["date"] = START + pd.to_timedelta(df["week"].values * 7 + day, unit="D")
    df = df[df["date"] <= END].reset_index(drop=True); n = len(df)
    hour = rng.choice(np.arange(10, 21), n, p=HOUR_P); minute = rng.choice([0, 15, 30, 45], n)
    df["time"] = [f"{h:02d}:{m:02d}" for h, m in zip(hour, minute)]
    month = df["date"].dt.month.values
    q3 = np.isin(month, Q3_MONTHS)
    treated_post = bool(o.treated) & (df["date"].values >= np.datetime64(LAUNCH_DATE))
    # service
    s_idx = rng.choice(len(SVC_KEYS), n, p=SVC_P)
    df["svc_idx"] = s_idx
    df["service_name"] = [svc_style[SVC_KEYS[i]][rng.integers(len(svc_style[SVC_KEYS[i]]))] for i in s_idx]
    typo = rng.random(n) < 0.02
    df.loc[typo, "service_name"] = df.loc[typo, "service_name"].map(lambda s: s + " ")
    # status
    p_ns = np.clip(0.14 + o.noshow_fe - 0.015 * q3 + TRUE_NOSHOW_EFFECT * treated_post, 0.02, 0.4)
    u = rng.random(n)
    is_ns = (~df["walkin"].values) & (u < p_ns)
    is_cx = (~df["walkin"].values) & (~is_ns) & (rng.random(n) < 0.07)
    done_lbl, cx_lbl = status_style
    df["status"] = np.where(is_ns | is_cx, cx_lbl, done_lbl)
    lead = np.full(n, np.nan)
    lead[is_cx] = rng.uniform(2, 48, is_cx.sum())
    ns_neg = is_ns & (rng.random(n) < 0.5)
    lead[ns_neg] = -rng.uniform(0.1, 6, ns_neg.sum())     # auto-closed after appointment time
    df["cancel_lead_hours"] = lead                        # NaN or negative on no-shows
    # money
    price = SVC_PRICE[s_idx] * o.price_mult * np.where(q3, 1.03, 1.0) * np.exp(rng.normal(0, 0.08, n))
    attach = 0.28 + TRUE_PRODUCT_ATTACH_LIFT * treated_post
    prod = np.where(rng.random(n) < attach, np.exp(rng.normal(np.log(450), 0.5, n)), 0.0)
    disc_p = 0.20 + 0.04 * treated_post
    disc = np.where(rng.random(n) < disc_p, price * rng.uniform(0.10, 0.20, n), 0.0)
    done = ~(is_ns | is_cx)
    df["service_price"] = price.round(0)
    df["product_sales"] = prod.round(0)
    df["discount_amount"] = disc.round(0)
    df["amount_paid"] = np.where(done, (price + prod - disc).round(0), 0.0)
    df["booking_channel"] = np.where(df["walkin"], "Walk-in", rng.choice(["App", "WhatsApp", "Phone"], n, p=[0.35, 0.30, 0.35]))
    df["client_id"] = np.where(df["walkin"], None, [f"CL{o.outlet_id}{c:05d}" for c in df["client_num"]])
    df["stylist_id"] = [f"{o.outlet_id}-S{rng.integers(1, o.n_stylists + 1):02d}" for _ in range(n)]
    df["outlet_id"] = o.outlet_id
    df["appointment_date"] = df["date"].dt.strftime(o.date_fmt)
    return df


def make_appointments(outlets, rng):
    season = season_weeks()
    parts = []
    for o in outlets.itertuples():
        svc_style = {k: list(rng.choice(SERVICES[k][2], size=min(len(SERVICES[k][2]), int(rng.integers(2, 4))), replace=False))
                     for k in SVC_KEYS}
        status_style = [("Completed", "Cancelled"), ("COMPLETED", "CANCELLED"), ("Done", "Canceled")][int(rng.integers(0, 3))]
        parts.append(simulate_outlet(o, rng, season, svc_style, status_style))
    df = pd.concat(parts, ignore_index=True)
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values(["_d", "time"]).reset_index(drop=True)
    df["appointment_id"] = [f"A{i:07d}" for i in range(1, len(df) + 1)]
    # messiness
    df.loc[rng.random(len(df)) < 0.015, "stylist_id"] = None
    df.loc[rng.random(len(df)) < 0.03, "booking_channel"] = None
    cols = ["appointment_id", "outlet_id", "appointment_date", "appointment_time", "client_id", "stylist_id",
            "service_name", "booking_channel", "status", "cancel_lead_hours", "service_price",
            "product_sales", "discount_amount", "amount_paid"]
    df = df.rename(columns={"time": "appointment_time"})[cols]
    dup = df.sample(frac=0.004, random_state=3)
    df = pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=11).reset_index(drop=True)
    return df


def make_experiment(outlets, n=9800):
    r = np.random.default_rng(SEED + 1)
    w = outlets["size"].values / outlets["size"].sum()
    oid = r.choice(outlets["outlet_id"].values, n, p=w)
    _ = r.integers(1, 5, n)                                # (keeps the main random stream unchanged)
    enrol_week = np.random.default_rng(SEED + 2).integers(1, 6, n)   # 5 enrolment weeks
    seg_new = r.random(n) < 0.35
    sg = r.choice(["Hair", "Skin & Waxing", "Spa & Nails"], n, p=[0.50, 0.27, 0.23])
    pre_visits = np.where(seg_new, 0, 1 + r.poisson(1.4, n))
    mult = pd.Series(sg).map({"Hair": 0.85, "Skin & Waxing": 1.0, "Spa & Nails": 1.35}).values
    m_i = np.exp(r.normal(np.log(1250), 0.45, n)) * mult
    pre_rev = pre_visits * m_i * np.exp(r.normal(0, 0.25, n))
    index_amt = m_i * np.exp(r.normal(0, 0.25, n))
    treat = (r.random(n) < 0.5).astype(int)
    null_outlets = set(outlets["outlet_id"].iloc[[4, 10, 13, 18]])
    out_eff = pd.Series(r.normal(0, 0.2, len(outlets)), index=outlets["outlet_id"])
    base = np.where(seg_new, -0.75, 0.25) + 0.18 * np.minimum(pre_visits, 6) + out_eff[oid].values \
        + pd.Series(sg).map({"Hair": 0.0, "Skin & Waxing": 0.05, "Spa & Nails": -0.05}).values
    tau = np.where(seg_new, 0.30, 0.10) * np.where(sg == "Skin & Waxing", 1.25, 1.0) * np.where(np.isin(oid, list(null_outlets)), 0.0, 1.0)
    p = 1 / (1 + np.exp(-(base + tau * treat)))
    retained = (r.random(n) < p).astype(int)
    visits = retained * (1 + r.poisson(0.35 + 0.08 * np.minimum(pre_visits, 6), n))
    ticket = m_i * np.exp(r.normal(0, 0.30, n)) * np.where(treat == 1, 1.02, 1.0)
    revenue = visits * ticket
    p_ns = np.where(treat == 1, 0.125, 0.15)
    noshows = r.binomial(visits, p_ns / (1 - p_ns))
    booked = visits + noshows
    ns_rate = np.where(booked > 0, noshows / np.where(booked == 0, 1, booked), np.nan)
    disc = np.where(visits > 0, np.clip(r.normal(3.0 + 1.1 * treat, 2.5, n), 0, None), np.nan)
    complaint = (r.random(n) < np.where(treat == 1, 0.017, 0.014)).astype(int)
    return pd.DataFrame(dict(client_id=[f"EX{i:05d}" for i in range(1, n + 1)], outlet_id=oid, enrol_week=enrol_week,
                             segment=np.where(seg_new, "New", "Returning"), service_group=sg,
                             pre_visits_90d=pre_visits, pre_revenue_90d=pre_rev.round(0), index_visit_amount=index_amt.round(0),
                             arm=np.where(treat == 1, "treatment", "control"),
                             retained_60d=retained, visits_60d=visits, revenue_60d=revenue.round(0),
                             booked_60d=booked, noshows_60d=noshows, noshow_rate_60d=ns_rate.round(4),
                             avg_discount_pct=disc.round(2), complaint_flag=complaint))


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    outlets = build_outlets(rng)
    appts = make_appointments(outlets, rng)
    appts.to_csv(RAW / "appointments.csv.gz", index=False)
    outlets[["outlet_id", "outlet_name", "region"]].to_csv(RAW / "outlets.csv", index=False)
    roll = outlets.assign(change_launch_date=np.where(outlets.treated == 1, LAUNCH_DATE.strftime("%Y-%m-%d"), ""))
    roll[["outlet_id", "change_launch_date"]].to_csv(RAW / "rollout_log.csv", index=False)
    exp = make_experiment(outlets)
    exp.to_csv(RAW / "experiment_clients.csv", index=False)
    print("appointments:", appts.shape, "| experiment:", exp.shape)

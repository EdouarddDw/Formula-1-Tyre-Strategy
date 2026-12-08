"""Shared feature engineering: build_features(laps) adds causal features to a laps table.

Apply build_features BEFORE cutting / taking the last visible lap (evaluate.py and
predict.py do this): history and field features need each race's earlier laps.
Every feature uses only information known when a row's lap finishes, plus the allowed
*_Lplus14 oracle columns, so a cut race produces identical values to the full race.

Each feature group is an independent function: laps DataFrame -> DataFrame of new columns
(same index). Register new functions in FEATURES.
Self-check (strict zero-leakage test across all races): `uv run python -m src.features`
"""

import numpy as np
import pandas as pd

DRY = ["SOFT", "MEDIUM", "HARD"]
WET = ["INTERMEDIATE", "WET"]

# Pirelli compound hardness harmonised onto the 2019+ C1 (hardest) to C6 (softest) scale.
# 2018 names align 1-to-1 with 2019+ allocations (e.g. Catalunya 2018 M/S/SS = C1/C2/C3;
# Montreal 2018 SS/US/HS = C3/C4/C5).
HARDNESS_MAP = {
    "C1": 1.0,
    "C2": 2.0,
    "C3": 3.0,
    "C4": 4.0,
    "C5": 5.0,
    "C6": 6.0,
    "HARD": 1.0,
    "MEDIUM": 1.0,
    "SOFT": 2.0,
    "SUPERSOFT": 3.0,
    "ULTRASOFT": 4.0,
    "HYPERSOFT": 5.0,
}

# Prior post-pit compound mix used only for Laplace smoothing when few cars have pitted yet.
_POST_PIT_PRIOR = {"SOFT": 0.20, "MEDIUM": 0.30, "HARD": 0.46, "WET": 0.04}
_POST_PIT_SMOOTH = 2.0


def _causal_car_sort(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["race_id", "driver_code", "lap_number"], kind="stable")


def _field_matrix(cars: np.ndarray, values: np.ndarray, stale_limit: int) -> pd.DataFrame:
    """Latest known per-car value ordered by race_time_s, dropping retired cars after stale_limit."""
    return (
        pd.DataFrame({"car": cars, "v": values})
        .pivot(columns="car", values="v")
        .ffill(limit=stale_limit)
    )


def race_progress(df: pd.DataFrame) -> pd.DataFrame:
    """Lap number as a share of the scheduled race distance."""
    return pd.DataFrame(
        {"race_progress": (df["lap_number"] / df["scheduled_laps"]).astype(float)},
        index=df.index,
    )


def pit_and_stint_state(df: pd.DataFrame) -> pd.DataFrame:
    """Pit-stop status and effective stint/tyre age accounting for stops on the current lap.

    Per src/target.py, an official stop on lap L itself is already visible and does not count
    as the target stop. On lap L the table still reports the outgoing stint and old tyre age,
    so we expose pitted_this_lap and effective post-stop stint/tyre-life variables.
    """
    d = _causal_car_sort(df)
    car = [d["race_id"], d["driver_code"]]
    pitted = d["official_stop"].fillna(False).astype(bool)
    pitted_f = pitted.astype(float)
    sched = d["scheduled_laps"].astype(float)
    tyre_life = d["tyre_life_laps"].astype(float)
    eff_tyre_life = np.where(pitted, 0.0, tyre_life)
    eff_stint = d["stint"].astype(float) + pitted_f
    stops_so_far = pitted.astype(int).groupby(car).cumsum().astype(float)

    out = pd.DataFrame(
        {
            "pitted_this_lap": pitted_f,
            "stops_so_far": stops_so_far,
            "eff_stint": eff_stint,
            "eff_tyre_life": eff_tyre_life,
            "eff_tyre_life_frac": eff_tyre_life / sched,
            "eff_stint_to_flag_frac": (eff_tyre_life + d["laps_remaining"].astype(float)) / sched,
        },
        index=d.index,
    )
    return out.reindex(df.index)


def two_compound_rule(df: pd.DataFrame) -> pd.DataFrame:
    """Dry compounds used so far and whether the car still owes a second dry compound.

    A dry F1 race requires two distinct dry compounds; running a wet/inter tyre lifts the rule.
    If the car pitted on lap L (official_stop=True), its outgoing lap still shows the old tyre,
    so owes_second_dry is cleared to reflect the stop just completed.
    """
    d = _causal_car_sort(df)
    car = [d["race_id"], d["driver_code"]]
    pitted = d["official_stop"].fillna(False).astype(bool)

    used = {
        f"used_{c.lower()}": d["compound"].eq(c).groupby(car).cummax().astype(float)
        for c in DRY
    }
    used_wet = d["compound"].isin(WET).groupby(car).cummax()
    out = pd.DataFrame(used, index=d.index)
    out["used_wet"] = used_wet.astype(float)
    out["n_dry_used"] = out["used_soft"] + out["used_medium"] + out["used_hard"]
    owes_raw = (out["n_dry_used"] < 2) & ~used_wet
    out["owes_second_dry"] = (owes_raw & ~pitted).astype(float)
    return out.reindex(df.index)


def tyre_allocation_hardness(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonised C1-C6 tyre hardness and causal race dry-compound allocation.

    SOFT/MEDIUM/HARD are relative per race (e.g. C3 is SOFT at Bahrain and HARD at Monaco).
    Knowing each race's absolute Pirelli C-allocation strongly predicts whether teams use SOFT
    or run a one-stop on HARD.
    """
    c_num = df["compound_hardness"].map(HARDNESS_MAP).astype(float)
    comp_offset = df["compound"].map({"HARD": 1.0, "MEDIUM": 0.0, "SOFT": -1.0})
    mid_c_lap = c_num + comp_offset

    race_frames = []
    for _, race in df.dropna(subset=["race_time_s"]).groupby("race_id", sort=False):
        r = race.sort_values(["race_time_s", "lap_number", "driver_code"], kind="stable")
        idx = r.index
        r_mid = pd.Series(mid_c_lap.loc[idx].to_numpy()).expanding().median().to_numpy()
        r_c = c_num.loc[idx].to_numpy()
        r_comp = r["compound"].to_numpy()

        obs_h = pd.Series(np.where(r_comp == "HARD", r_c, np.nan)).ffill().to_numpy()
        obs_m = pd.Series(np.where(r_comp == "MEDIUM", r_c, np.nan)).ffill().to_numpy()
        obs_s = pd.Series(np.where(r_comp == "SOFT", r_c, np.nan)).ffill().to_numpy()

        race_frames.append(
            pd.DataFrame(
                {
                    "race_mid_c": r_mid,
                    "race_hard_c": np.where(np.isnan(obs_h), r_mid - 1.0, obs_h),
                    "race_med_c": np.where(np.isnan(obs_m), r_mid, obs_m),
                    "race_soft_c": np.where(np.isnan(obs_s), r_mid + 1.0, obs_s),
                },
                index=idx,
            )
        )

    out = pd.concat(race_frames).reindex(df.index)
    out.insert(0, "c_hardness", c_num)
    return out


def field_strategy_context(df: pd.DataFrame) -> pd.DataFrame:
    """Causal race-wide rival, post-pit, same-start-compound, and teammate strategy signals.

    Ordered strictly by race_time_s (not lap_number) so cut races match full races identically.
    Separates cars that started on a compound from cars that pitted onto it, compares each car's
    stops and tyre age against the active field, and tracks the teammate's pit choice.
    """
    d = _causal_car_sort(df)
    car = [d["race_id"], d["driver_code"]]
    pitted = d["official_stop"].fillna(False).astype(bool)
    stops_so_far = pitted.astype(int).groupby(car).cumsum().astype(float)
    eff_tyre_life = pd.Series(
        np.where(pitted, 0.0, d["tyre_life_laps"].astype(float)), index=d.index
    )
    start_comp = d["compound"].groupby(car).transform("first")

    race_frames = []
    for _, race in d.dropna(subset=["race_time_s"]).groupby("race_id", sort=False):
        r = race.sort_values(["race_time_s", "lap_number", "driver_code"], kind="stable")
        idx = r.index
        cars = r["driver_code"].to_numpy()
        teams = r["team"].to_numpy()
        stale = 3 * r["driver_code"].nunique()

        r_comp = r["compound"].to_numpy()
        stopped = ((r["stint"] > 1) | r["official_stop"].fillna(False)).to_numpy(float)
        st2_plus = (r["stint"] >= 2).to_numpy(float)
        r_stops = stops_so_far.loc[idx].to_numpy()
        r_etl = eff_tyre_life.loc[idx].to_numpy()

        on_s = (r_comp == "SOFT").astype(float)
        on_m = (r_comp == "MEDIUM").astype(float)
        on_h = (r_comp == "HARD").astype(float)
        on_w = np.isin(r_comp, WET).astype(float)

        m_stopped = _field_matrix(cars, stopped, stale)
        m_st2 = _field_matrix(cars, st2_plus, stale)
        m_stops = _field_matrix(cars, r_stops, stale)
        m_etl = _field_matrix(cars, r_etl, stale)
        m_s = _field_matrix(cars, on_s, stale)
        m_m = _field_matrix(cars, on_m, stale)
        m_h = _field_matrix(cars, on_h, stale)
        m_w = _field_matrix(cars, on_w, stale)
        m_ps = _field_matrix(cars, st2_plus * on_s, stale)
        m_pm = _field_matrix(cars, st2_plus * on_m, stale)
        m_ph = _field_matrix(cars, st2_plus * on_h, stale)
        m_pw = _field_matrix(cars, st2_plus * on_w, stale)

        # Post-pit compound distribution across cars already on stint >= 2 (Laplace-smoothed)
        n_st2 = m_st2.sum(axis=1).to_numpy()
        denom = n_st2 + _POST_PIT_SMOOTH
        fp_s = (m_ps.sum(axis=1).to_numpy() + _POST_PIT_SMOOTH * _POST_PIT_PRIOR["SOFT"]) / denom
        fp_m = (m_pm.sum(axis=1).to_numpy() + _POST_PIT_SMOOTH * _POST_PIT_PRIOR["MEDIUM"]) / denom
        fp_h = (m_ph.sum(axis=1).to_numpy() + _POST_PIT_SMOOTH * _POST_PIT_PRIOR["HARD"]) / denom
        fp_w = (m_pw.sum(axis=1).to_numpy() + _POST_PIT_SMOOTH * _POST_PIT_PRIOR["WET"]) / denom

        # Same-start-compound rivals who have already pitted: what did they switch onto?
        sc_arr = start_comp.loc[idx].to_numpy()
        car_sc = {}
        for cc, scv in zip(cars, sc_arr):
            if cc not in car_sc:
                car_sc[cc] = scv
        col_sc = np.array([car_sc.get(c, "UNK") for c in m_st2.columns])
        sp_s, sp_m, sp_h = fp_s.copy(), fp_m.copy(), fp_h.copy()
        for sc_type in DRY:
            cm = col_sc == sc_type
            rm = sc_arr == sc_type
            if cm.any() and rm.any():
                sn = np.nansum(m_st2.iloc[:, cm].to_numpy(), axis=1)
                sd = sn + _POST_PIT_SMOOTH
                sp_s[rm] = (
                    (np.nansum(m_ps.iloc[:, cm].to_numpy(), axis=1) + _POST_PIT_SMOOTH * _POST_PIT_PRIOR["SOFT"])
                    / sd
                )[rm]
                sp_m[rm] = (
                    (np.nansum(m_pm.iloc[:, cm].to_numpy(), axis=1) + _POST_PIT_SMOOTH * _POST_PIT_PRIOR["MEDIUM"])
                    / sd
                )[rm]
                sp_h[rm] = (
                    (np.nansum(m_ph.iloc[:, cm].to_numpy(), axis=1) + _POST_PIT_SMOOTH * _POST_PIT_PRIOR["HARD"])
                    / sd
                )[rm]

        # Teammate strategy state (other car(s) on the same constructor)
        car_team = {}
        for cc, tv in zip(cars, teams):
            if cc not in car_team:
                car_team[cc] = tv
        col_names = list(m_stopped.columns)
        col_idx = {c: j for j, c in enumerate(col_names)}
        tms_map = {
            c: [col_idx[o] for o in col_names if o != c and car_team.get(o) == car_team.get(c)]
            for c in col_names
        }
        arr_st = np.nan_to_num(m_stopped.to_numpy(), nan=0.0)
        arr_ps = np.nan_to_num(m_ps.to_numpy(), nan=0.0)
        arr_pm = np.nan_to_num(m_pm.to_numpy(), nan=0.0)
        arr_ph = np.nan_to_num(m_ph.to_numpy(), nan=0.0)
        tm_st = np.zeros(len(idx))
        tm_s = np.zeros(len(idx))
        tm_m = np.zeros(len(idx))
        tm_h = np.zeros(len(idx))
        for i_r, cc in enumerate(cars):
            tms = tms_map.get(cc, [])
            if tms:
                tm_st[i_r] = arr_st[i_r, tms].mean()
                tm_s[i_r] = arr_ps[i_r, tms].mean()
                tm_m[i_r] = arr_pm[i_r, tms].mean()
                tm_h[i_r] = arr_ph[i_r, tms].mean()

        field_mean_stops = m_stops.mean(axis=1).to_numpy()
        field_mean_etl = m_etl.mean(axis=1).to_numpy()

        race_frames.append(
            pd.DataFrame(
                {
                    "field_stopped_share": m_stopped.mean(axis=1).to_numpy(),
                    "field_mean_stops": field_mean_stops,
                    "stops_vs_field": r_stops - field_mean_stops,
                    "tyre_life_vs_field": r_etl - field_mean_etl,
                    "field_soft_share": m_s.mean(axis=1).to_numpy(),
                    "field_medium_share": m_m.mean(axis=1).to_numpy(),
                    "field_hard_share": m_h.mean(axis=1).to_numpy(),
                    "field_wet_share": m_w.mean(axis=1).to_numpy(),
                    "field_post_soft": fp_s,
                    "field_post_medium": fp_m,
                    "field_post_hard": fp_h,
                    "field_post_wet": fp_w,
                    "same_post_soft": sp_s,
                    "same_post_medium": sp_m,
                    "same_post_hard": sp_h,
                    "tm_stopped": tm_st,
                    "tm_post_soft": tm_s,
                    "tm_post_medium": tm_m,
                    "tm_post_hard": tm_h,
                },
                index=idx,
            )
        )

    return pd.concat(race_frames).reindex(df.index)


def pace_and_degradation(df: pd.DataFrame) -> pd.DataFrame:
    """Relative pace against the race's running fastest lap and stint tyre degradation.

    Comparing fastest_lap_Lplus14_s to the race's running fastest clean lap distinguishes real
    rain or safety-car slowdowns (+5-25% slower) from harmless light drizzle on dry tyres.
    """
    d = _causal_car_sort(df)
    pitted = d["official_stop"].fillna(False).astype(bool)
    clean_mask = d["green"].fillna(False) & ~pitted & (d["lap_number"] > 1)
    clean_lt = d["lap_time_s"].astype(float).where(clean_mask)

    stint_grp = [d["race_id"], d["driver_code"], d["stint"]]
    stint_best = clean_lt.groupby(stint_grp).cummin()
    roll3 = clean_lt.groupby(stint_grp).transform(lambda s: s.rolling(3, min_periods=1).mean())
    tyre_deg_s = (roll3 - stint_best).clip(-2.0, 8.0)

    race_frames = []
    for _, race in d.dropna(subset=["race_time_s"]).groupby("race_id", sort=False):
        r = race.sort_values(["race_time_s", "lap_number", "driver_code"], kind="stable")
        idx = r.index
        run_fast = pd.Series(clean_lt.loc[idx].to_numpy()).cummin().ffill().to_numpy()
        l14_ratio = np.clip(r["fastest_lap_Lplus14_s"].to_numpy(dtype=float) / run_fast, 0.85, 1.35)
        car_ratio = np.clip(r["lap_time_s"].to_numpy(dtype=float) / run_fast, 0.95, 1.35)
        race_frames.append(
            pd.DataFrame(
                {"l14_pace_ratio": l14_ratio, "car_pace_ratio": car_ratio},
                index=idx,
            )
        )

    out = pd.concat(race_frames).reindex(df.index)
    out["tyre_deg_s"] = tyre_deg_s.reindex(df.index)
    return out


FEATURES = [
    race_progress,
    pit_and_stint_state,
    two_compound_rule,
    tyre_allocation_hardness,
    field_strategy_context,
    pace_and_degradation,
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with every feature column added (same rows, same index)."""
    assert df.index.is_unique, "build_features needs a unique index"
    return pd.concat([df] + [f(df) for f in FEATURES], axis=1)


if __name__ == "__main__":
    # Self-check: features of a cut race equal the full-race features on the same rows
    # across multiple cut fractions, guaranteeing zero look-ahead past the cut.
    from src.data import load_train
    from src.validation import cut_race

    train = load_train()
    full = build_features(train)
    new = [c for c in full.columns if c not in train.columns]
    assert not full.columns.duplicated().any(), "duplicate columns produced by build_features"

    races = train["race_id"].unique()
    cut_fracs = (0.3, 0.4, 0.5)
    for u in cut_fracs:
        for race_id in races:
            cut = cut_race(train[train["race_id"] == race_id], u)
            pd.testing.assert_frame_equal(build_features(cut)[new], full.loc[cut.index, new])

    print(f"OK: {len(new)} features identical on full and cut laps ({len(races)} races x {len(cut_fracs)} cuts)")
    print(full[new].describe().T[["mean", "min", "max"]].round(3).to_string())
    print("missing share:", full[new].isna().mean().loc[lambda s: s > 0].round(4).to_dict())

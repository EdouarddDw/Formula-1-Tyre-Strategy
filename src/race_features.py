"""Extra features of our last two submissions (src/late_blends.py), added on top of build_features().

Every row only uses laps finished before it, with two exceptions that Kaggle provides in the test
set too: the *_Lplus14 columns (14 laps ahead) and result_status, which is the final race outcome
and is only known after the race.
"""

import numpy as np
import pandas as pd

FINISHED = r"^(?:Finished|\+\d+ Laps?|Lapped)$"
CRASHED = "Collision|Accident|Spun|Damage|damage|Debris|Puncture"
WET = ["INTERMEDIATE", "WET"]

# Everything the *_Lplus14 columns of earlier rows already reveal about the coming laps.
WINDOW = ["fut_sc", "fut_vsc", "fut_rf", "fut_rain", "fut_rain_last", "fut_sc_first", "fut_neutral",
          "fut_pace_max", "fut_pace_min", "fut_pace_last"]
# Retirements still to come and laps lost or won back until the flag, from result_status.
OUTCOME = ["r_dnf", "r_nodnf", "r_crash", "r_unlap", "r_lead_share", "own_res", "own_unlap", "own_lost"]
# Pit loss of the circuit (other races only), tyre wear and longest stints of the race so far.
TYRES = ["pit_loss", "pit_loss_rel", "race_deg", "deg_x_rem", "max_stint_h", "max_stint_m",
         "max_stint_s", "own_vs_max", "field_life_pct"]
# Green-flag pace ahead, pressure change, places lost by pitting now, stint length in km.
PACE = ["gp_med", "gp_max", "gp_min", "gp_wet_min", "dpress14", "lost_if_pit", "lost_if_pit_sc", "proj_km"]


def _in_time_order(race: pd.DataFrame) -> pd.DataFrame:
    return race.dropna(subset=["race_time_s"]).sort_values(["race_time_s", "lap_number"], kind="stable")


def _best_green_lap(r: pd.DataFrame) -> np.ndarray:
    """Fastest green-flag lap time of the race so far."""
    green = (r.green.fillna(False).astype(bool) & ~r.official_stop.astype(bool) & (r.lap_number > 1)).to_numpy()
    return pd.Series(np.where(green, r.lap_time_s.astype(float), np.nan)).cummin().ffill().to_numpy()


def _known_ahead(lap: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(table, first): values of lap f and the row that first reveals them (a car finishing lap f - 14)."""
    n, size = len(lap), lap.max() + 16
    table, first = np.full((size, values.shape[1]), np.nan), np.full(size, n + 1)
    for i, f in enumerate(lap + 14):
        if f < size and first[f] > n and not np.isnan(values[i, 0]):
            table[f], first[f] = values[i], i
    return table, first


def _window(r: pd.DataFrame) -> pd.DataFrame:
    lap, n = r.lap_number.to_numpy(int), len(r)
    cols = ["safety_car_Lplus14", "virtual_sc_Lplus14", "red_flag_Lplus14", "rainfall_Lplus14", "fastest_lap_Lplus14_s"]
    table, first = _known_ahead(lap, r[cols].astype(float).to_numpy())
    ref, lead = _best_green_lap(r), np.maximum.accumulate(lap)
    out = np.full((n, len(WINDOW)), np.nan)
    for i in range(n):
        span = slice(lap[i] + 1, min(lead[i] + 14, len(table) - 1) + 1)
        ahead = table[span][first[span] <= i]
        if not len(ahead):
            continue
        sc, vsc, red, rain, pace = ahead.T
        pace = np.clip(pace / ref[i], 0.85, 1.6)
        neutral = np.flatnonzero((sc > 0) | (vsc > 0) | (red > 0))
        known, last = np.isfinite(pace).any(), np.isfinite(pace[-3:]).any()
        out[i] = [sc.sum(), vsc.sum(), red.max(), rain.mean(), rain[-3:].mean(),
                  neutral[0] + 1 if len(neutral) else 20, float(len(neutral) > 0),
                  np.nanmax(pace) if known else np.nan, np.nanmin(pace) if known else np.nan,
                  np.nanmedian(pace[-3:]) if last else np.nan]
    return pd.DataFrame(out, index=r.index, columns=WINDOW)


def _outcome(r: pd.DataFrame) -> pd.DataFrame:
    status, n = r.result_status.astype(str), len(r)
    fin = status.str.match(FINISHED).to_numpy(bool)
    dnf = (~fin & ~status.isin(["Disqualified"]).to_numpy()).astype(float)
    crash = status.str.contains(CRASHED).to_numpy(float)
    lost = pd.to_numeric(status.str.extract(r"^\+(\d+) Lap")[0]).fillna(0).to_numpy(float).copy()
    lost[(status == "Lapped").to_numpy()] = 1
    lap = r.lap_number.to_numpy(float)
    lap_time = (r.race_time_s / r.lap_number).to_numpy(float)
    done = np.clip(lap / r.scheduled_laps.astype(float).to_numpy(), 0.05, 1)
    down = r.laps_down.astype(float).fillna(0).to_numpy()
    # Laps down at the flag if the gap to the leader keeps growing at the same rate.
    projected = np.clip(np.floor(r.gap_to_leader_s.astype(float).fillna(0).to_numpy() / lap_time / done), 0, 6)
    res = np.clip(lost - projected, -3, 3)
    car, names = pd.factorize(r.driver_code.to_numpy())
    lead = np.maximum.accumulate(lap)
    state, out = np.full((len(names), 6), np.nan), np.empty((n, 8))
    for i in range(n):
        state[car[i]] = lap[i], dnf[i], crash[i], res[i], lost[i] == 0, fin[i]
        running = state[:, 0] >= lead[i] - 4
        others = state[running & (np.arange(len(names)) != car[i]) & (state[:, 5] == 1)]
        n_dnf = state[running, 1].sum()
        out[i] = [min(n_dnf, 5), n_dnf == 0, min(state[running, 2].sum(), 4),
                  -others[:, 3].mean() if len(others) else 0, others[:, 4].mean() if len(others) else 0,
                  res[i], float(down[i] > lost[i]), min(lost[i], 4)]
    d = pd.DataFrame(out, index=r.index, columns=OUTCOME)
    later_stint = (r.eff_stint >= 2).astype(float)
    return d.assign(**{f"s2_{c}": later_stint * d[c] for c in ("r_unlap", "own_res")})


def _median_pit_loss(*tables: pd.DataFrame) -> pd.Series:
    """Median pit lane time per (circuit, race)."""
    stops = pd.concat([t.loc[t.official_stop.astype(bool), ["race_id", "circuit_id", "pit_lane_time_s"]] for t in tables])
    seconds = pd.to_numeric(stops.pit_lane_time_s, errors="coerce").astype(float)
    ok = seconds.between(12, 45).fillna(False)
    return stops.assign(seconds=seconds)[ok].groupby(["circuit_id", "race_id"]).seconds.median()


def _tyres(r: pd.DataFrame, pit_loss: pd.Series) -> pd.DataFrame:
    circuit, n = r.circuit_id.iloc[0], len(r)
    known = circuit in pit_loss.index.get_level_values(0)
    other = pit_loss[circuit].drop(r.race_id.iloc[0], errors="ignore") if known else pit_loss.iloc[:0]
    loss = other.median() if len(other) else pit_loss.median()
    lap_time = pd.Series(r.lap_time_s.astype(float).to_numpy()).expanding().median().to_numpy()
    life, laps = r.tyre_life_laps.astype(float).to_numpy(), r.scheduled_laps.astype(float).to_numpy()
    wear = pd.Series(np.where(life >= 8, r.tyre_deg_s.astype(float), np.nan))
    wear = wear.rolling(4 * r.driver_code.nunique(), min_periods=8).median().ffill().to_numpy()
    dry = ("HARD", "MEDIUM", "SOFT")
    fitted = [r.compound.to_numpy() == c for c in dry]
    longest = [pd.Series(np.where(f, life, 0)).cummax().to_numpy() / laps for f in fitted]
    age, cars = r.eff_tyre_life.astype(float).to_numpy(), r.driver_code.to_numpy()
    current, pct = {}, np.empty(n)
    for i in range(n):
        current[cars[i]] = age[i]
        pct[i] = (np.fromiter(current.values(), float) <= age[i]).mean()
    left = r.laps_remaining.astype(float).to_numpy() / laps
    return pd.DataFrame(
        np.c_[np.full(n, loss), loss / lap_time, wear, np.nan_to_num(wear) * left, longest[0], longest[1],
              longest[2], age / laps - np.select(fitted, longest, np.nan), pct],
        index=r.index, columns=TYRES)


def _pace(r: pd.DataFrame, pit_loss: np.ndarray) -> pd.DataFrame:
    lap, n = r.lap_number.to_numpy(int), len(r)
    cols = ["safety_car_Lplus14", "virtual_sc_Lplus14", "red_flag_Lplus14", "fastest_lap_Lplus14_s"]
    table, first = _known_ahead(lap, r[cols].astype(float).to_numpy())
    green = (first <= n) & ~(np.nan_to_num(table[:, :3], nan=1.0) != 0).any(axis=1)
    ref, lead = _best_green_lap(r), np.maximum.accumulate(lap)
    wet = r.compound.isin(WET).to_numpy(float)
    time, (car, names) = r.race_time_s.to_numpy(float), pd.factorize(r.driver_code)
    penalty = r.penalty_pending_s.astype(float).fillna(0).to_numpy()
    passed = np.full((len(names), len(table)), np.nan)  # race time of each car at the end of each lap
    out = np.full((n, len(PACE)), np.nan)
    for i in range(n):
        passed[car[i], lap[i]] = time[i]
        span = slice(lap[i] + 1, min(lead[i] + 14, len(table) - 1) + 1)
        pace = np.clip(table[span, 3][(first[span] <= i) & green[span]] / ref[i], 0.6, 1.6)
        pace = pace[np.isfinite(pace)]
        if len(pace):
            out[i, :4] = [np.median(pace), pace.max(), pace.min(), wet[i] * pace.min()]
        if lap[i] >= 2:
            behind = passed[:, lap[i] - 1] - passed[car[i], lap[i] - 1]
            out[i, 5] = ((behind > 0) & (behind < pit_loss[i] + penalty[i])).sum()
            out[i, 6] = ((behind > 0) & (behind < 0.55 * pit_loss[i] + penalty[i])).sum()
    out[:, 4] = (r.pressure_Lplus14_mbar.astype(float) - r.pressure_mbar.astype(float)).to_numpy()
    stint = r.tyre_life_laps.astype(float) + r.laps_remaining.astype(float)
    out[:, 7] = (stint * r.circuit_length_km.astype(float)).to_numpy()
    return pd.DataFrame(out, index=r.index, columns=PACE)


def add_race_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both laps tables (after build_features) with the WINDOW, OUTCOME, TYRES and PACE columns."""
    pit_loss = _median_pit_loss(train, test)

    def add(df: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for _, race in df.groupby("race_id", sort=False):
            r = _in_time_order(race)
            tyres = _tyres(r, pit_loss)
            parts.append(pd.concat([_window(r), _outcome(r), tyres, _pace(r, tyres.pit_loss.to_numpy())], axis=1))
        return pd.concat([df, pd.concat(parts).reindex(df.index)], axis=1)

    return add(train), add(test)

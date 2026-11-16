"""Chronos-2 forecasting service for airport security queue wait times.

All airports are forecast in a single batched ``predict_df(cross_learning=True)``
call so the model can share signal across related series (helps the low-data
airports most). Forecasts are persisted to disk and reloaded on startup, so
``/forecast`` always serves the last-good result — across restarts and before
the first fresh run of a freshly started worker completes.

FORECAST_MODEL=timestral serves Mistral's Timestral through the same predict_df
contract instead (see _TimestralPipeline); it has no cross-series mode.

Module import is side-effect-free: the backtest harness imports the context
helpers directly. Call :func:`_initialize` (from ``__main__`` or the gunicorn
``post_worker_init`` hook) to load persisted state and start the scheduler.
"""
from __future__ import annotations

import datetime
import importlib
import json
import logging
import os
import platform
import tempfile
import threading
import time
import typing

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify

_chronos_import_error = None
try:
    from chronos import BaseChronosPipeline
except Exception as exc:  # pragma: no cover - runtime dependency availability check
    BaseChronosPipeline = None
    _chronos_import_error = exc

_timestral_import_error = None
try:
    from timestral import TimestralForecaster
except Exception as exc:  # pragma: no cover - runtime dependency availability check
    TimestralForecaster = None
    _timestral_import_error = exc

# Imported lazily so the module (and its context helpers) stay importable in
# environments without apscheduler — e.g. the backtest harness and unit tests.
_apscheduler_import_error = None
try:
    from apscheduler.schedulers.background import BackgroundScheduler
except Exception as exc:  # pragma: no cover - runtime dependency availability check
    BackgroundScheduler = None
    _apscheduler_import_error = exc

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if os.environ.get("CPHAPI_HOST"):
    CPHAPI_HOST = os.environ.get("CPHAPI_HOST")
else:
    # Local testing endpoint
    CPHAPI_HOST = "http://apisix:9080/api/v1/all"


def _detect_default_device_map():
    """Pick a safe default device without requiring a GPU-enabled runtime."""
    if platform.system() == "Darwin":
        return "cpu"

    try:
        torch = importlib.import_module("torch")
    except Exception as exc:  # pragma: no cover - depends on runtime image
        logger.warning("Unable to import torch while selecting device map: %s", exc)
        return "cpu"

    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception as exc:  # pragma: no cover - depends on runtime image
        logger.warning("Unable to query torch.cuda availability: %s", exc)

    return "cpu"


# Chronos-2 settings (aligned with the Chronos-2 quickstart usage).
CHRONOS2_MODEL_ID = os.environ.get("CHRONOS2_MODEL_ID", "amazon/chronos-2")
CHRONOS2_DEVICE_MAP = os.environ.get("CHRONOS2_DEVICE_MAP")
if CHRONOS2_DEVICE_MAP is None:
    CHRONOS2_DEVICE_MAP = _detect_default_device_map()

# Which foundation model serves forecasts. Timestral sits behind Chronos-2's
# predict_df contract (see _TimestralPipeline), so switching is a config change;
# whether to switch is decided by eval/backtest.py --timestral, not by benchmarks.
FORECAST_MODELS = ("chronos2", "timestral")
FORECAST_MODEL = os.environ.get("FORECAST_MODEL", "chronos2").strip().lower()
if FORECAST_MODEL not in FORECAST_MODELS:
    # Fail loudly: a typo falling back to some default would serve a model nobody chose.
    raise ValueError(f"FORECAST_MODEL={FORECAST_MODEL!r}; expected one of {FORECAST_MODELS}")
TIMESTRAL_MODEL_ID = os.environ.get("TIMESTRAL_MODEL_ID", "mistralai/Timestral-28M")
TIMESTRAL_DEVICE = os.environ.get("TIMESTRAL_DEVICE", CHRONOS2_DEVICE_MAP)
# 15 min rather than 5 min. The scrapers do not reliably deliver a sample every
# 5 minutes, so a 5-minute grid was only 81% populated and the resulting gaps
# fragmented the context; at 15 minutes raw coverage is 98.7%. 32 steps keeps the
# published horizon at 8 h. Changing RESAMPLE_FREQUENCY without also changing
# PREDICTION_LENGTH silently rescales the horizon.
PREDICTION_LENGTH = int(os.environ.get("PREDICTION_LENGTH", "32"))
RESAMPLE_FREQUENCY = os.environ.get("RESAMPLE_FREQUENCY", "15min")
CONTEXT_DAYS = int(os.environ.get("CONTEXT_DAYS", "60"))

# Longest interior gap we are willing to bridge, in grid steps (64 x 15 min = 16 h).
# Measured against real history: the 60-day window contains a handful of scraper
# outages, the largest 13 h, and a single unbridged gap truncates the context to
# whatever follows it -- which is how 60 days of history became 2.6 usable days.
# Gaps longer than this are left as holes and still split the series, because a
# multi-day outage carries no information worth reconstructing.
MAX_FILL_GAP_STEPS = int(os.environ.get("MAX_FILL_GAP_STEPS", "64"))

# How stale the end of the context may be before we decline to forecast at all.
# The horizon is PREDICTION_LENGTH steps from the context end (32 x 15 min = 8 h),
# so at 6 h roughly two usable hours remain -- which is what the site reports.
MAX_CONTEXT_AGE_MINUTES = int(os.environ.get("MAX_CONTEXT_AGE_MINUTES", "360"))

# How much future coverage a served forecast must still have for /health to call
# itself ok. Below this the horizon has essentially elapsed and consumers will
# render nothing, so the service should report unhealthy rather than "ok".
MIN_FUTURE_HORIZON_MINUTES = int(os.environ.get("MIN_FUTURE_HORIZON_MINUTES", "30"))

# Cross-series learning: forecast all airports jointly so the model shares
# information across related series. Task-dependent, hence backtest-gated
# (eval/backtest.py can toggle it with --chronos-no-cross-learning).
CROSS_LEARNING = os.environ.get("CROSS_LEARNING", "true").strip().lower() in ("1", "true", "yes", "on")

# What the metrics report as served. Timestral has no cross-series mode, so
# reporting CROSS_LEARNING for it would claim behaviour that never happened.
if FORECAST_MODEL == "timestral":
    FORECAST_MODEL_ID, FORECAST_DEVICE, FORECAST_CROSS_LEARNING = TIMESTRAL_MODEL_ID, TIMESTRAL_DEVICE, False
else:
    FORECAST_MODEL_ID, FORECAST_DEVICE, FORECAST_CROSS_LEARNING = CHRONOS2_MODEL_ID, CHRONOS2_DEVICE_MAP, CROSS_LEARNING

# Refresh cadence (hours). Shorter than the old 4 h so forecasts stay fresh;
# combined with on-disk persistence this removes stale/empty windows.
FORECAST_INTERVAL_HOURS = float(os.environ.get("FORECAST_INTERVAL_HOURS", "1"))

# Where last-good forecasts are persisted so restarts don't blank /forecast.
FORECAST_DIR = os.environ.get("FORECAST_DIR", os.environ.get("MODELS_DIR", "forecasts"))

FETCH_TIMEOUT = int(os.environ.get("FETCH_TIMEOUT", "60"))

# The only columns the forecaster reads. Everything else the API returns (today
# just the row id) is downloaded, parsed and dropped.
RAW_COLUMNS = ("airport", "timestamp", "queue")

# Longest lag looked up as a covariate, in days -- see queue_lag_365d in
# _add_history_queue_covariates. History shorter than this makes the lag resolve to
# nothing and silently fall back to the seasonal profile for every row.
MAX_COVARIATE_LAG_DAYS = 365

# How much history to ask the API for. Derived from its two consumers -- the context
# window and the longest lag -- rather than hard-coded, so raising CONTEXT_DAYS
# cannot quietly outrun the fetch and degrade the lag covariates instead of erroring.
# The extra week absorbs clock skew and late-arriving rows.
HISTORY_DAYS = int(os.environ.get(
    "HISTORY_DAYS", str(CONTEXT_DAYS + MAX_COVARIATE_LAG_DAYS + 7)
))

# 21-level quantile grid (was 9). Deciles keep 1-decimal public API keys
# ("0.1".."0.9") for backward compatibility; finer levels use their shortest
# string form ("0.05", "0.15", ...). See _api_quantile_key.
QUANTILE_LEVELS = [
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
]

VALID_AIRPORTS = ["ARN", "CPH", "DUB", "DUS", "FRA", "IST", "LHR", "EDI", "MUC"]

# Calendar and queue-history covariates. Full by construction: they are pure
# functions of the timestamp and of history we already hold, so a NaN in one of
# these is a bug to surface, not a degradation to absorb.
BASE_COVARIATE_COLUMNS = [
    "hour", "minute", "day_of_week", "is_weekend", "month",
    "tod_sin", "tod_cos", "tow_sin", "tow_cos", "doy_sin", "doy_cos",
    "queue_lag_30d", "queue_lag_365d", "queue_avg_dow_time", "queue_avg_time",
]

# Airport -> (holidays-package calendar, tz for resolving the local date).
# Ported from ml_api/project/features.py so both models read the same calendar.
# The timezone matters most for is_holiday_eve: the eve signal lives in the
# evening hours, which is exactly the window where the naive-UTC date and the
# local date disagree, so dating off UTC would misplace the flag where it counts.
_HOLIDAY_COUNTRIES = {
    "ARN": ("Sweden", "Europe/Stockholm"),
    "CPH": ("Denmark", "Europe/Copenhagen"),
    "DUB": ("Ireland", "Europe/Dublin"),
    "DUS": ("Germany", "Europe/Berlin"),
    "FRA": ("Germany", "Europe/Berlin"),
    "IST": ("Turkey", "Europe/Istanbul"),
    "LHR": ("UnitedKingdom", "Europe/London"),
    "EDI": ("UnitedKingdom", "Europe/London"),
    "MUC": ("Germany", "Europe/Berlin"),
}


class _ExogSource(typing.NamedTuple):
    """One exogenous covariate source.

    ``load(code)`` resolves whatever the source needs (an import, a client, a
    calendar) and returns an opaque payload, or None when the source cannot
    serve this airport at all. ``values(index, payload)`` then maps timestamps
    to numbers. The split exists so an unavailable *source* and a failing
    *computation* are separately observable -- both degrade to NaN, but they are
    different operational problems.

    ``columns`` is declared rather than inferred: it is what lets
    _add_exogenous_covariates create the columns before asking the source for
    anything, so the frame's schema does not depend on the source succeeding.
    """

    name: str
    columns: tuple
    load: typing.Callable
    values: typing.Callable


EXOG_SOURCES = (
    _ExogSource(
        name="holidays",
        columns=("is_holiday", "is_holiday_eve"),
        # Bound late via lambda: the functions are defined further down, next to
        # the other covariate builders, rather than hoisted above this constant.
        load=lambda code: _load_holiday_calendar(code),
        values=lambda index, payload: _holiday_values(index, payload),
    ),
)

EXOG_COLUMNS = [c for source in EXOG_SOURCES for c in source.columns]

# The declared superset: every covariate column a frame can carry. Static on
# purpose -- a schema that varied with which sources happened to answer would
# make metrics incomparable between refreshes. Columns no source could fill are
# dropped just before predict (see _align_covariate_columns), and the drop is
# recorded, so "absent" is always visible rather than inferred from a shape.
COVARIATE_COLUMNS = BASE_COVARIATE_COLUMNS + EXOG_COLUMNS

# Loaded pipelines keyed by (model, model_id): the backtest scores several models
# in one process, so a single global would hand every arm the first one loaded.
_pipelines = {}


def _future_frame(df, id_column, timestamp_column, prediction_length):
    """The ``prediction_length`` grid steps after each item's last context row."""
    out_rows = []
    offset = pd.tseries.frequencies.to_offset(RESAMPLE_FREQUENCY)
    for item_id, grp in df.groupby(id_column):
        last_ts = pd.to_datetime(grp[timestamp_column]).max()
        future_ts = pd.date_range(last_ts + offset, periods=prediction_length, freq=offset)
        out_rows.append(pd.DataFrame({id_column: item_id, timestamp_column: future_ts}))
    if not out_rows:
        return pd.DataFrame(columns=[id_column, timestamp_column])
    return pd.concat(out_rows, ignore_index=True)


class _NaiveFallbackPipeline:
    """Minimal predict_df-compatible fallback used when Chronos isn't installed.

    Mirrors the real Chronos-2 output schema (a ``predictions`` point column and
    ``str(q)`` quantile columns) so the serving/formatting code path is the same
    whether or not the model is present. Predictions are last-value carry-forward.
    """

    @staticmethod
    def predict_df(
        df,
        future_df=None,
        prediction_length=96,
        quantile_levels=None,
        id_column="item_id",
        timestamp_column="timestamp",
        target="queue",
        **_,
    ):
        if quantile_levels is None:
            quantile_levels = [0.1, 0.5, 0.9]

        if future_df is not None and len(future_df) > 0:
            base = future_df[[id_column, timestamp_column]].copy()
        else:
            base = _future_frame(df, id_column, timestamp_column, prediction_length)

        out = base.copy()
        last_values = (
            df.sort_values(timestamp_column)
            .groupby(id_column)[target]
            .last()
            .to_dict()
        )
        out["predictions"] = out[id_column].map(last_values).astype(float)
        for q in quantile_levels:
            out[str(q)] = out["predictions"]
        return out


class _TimestralPipeline:
    """Timestral behind the Chronos-2 ``predict_df`` contract.

    The service and eval/backtest.py speak long-format frames; Timestral takes
    ``(series, variates, time)`` arrays. Converting at this boundary keeps the model
    choice a config switch instead of a second forecasting code path.

    Covariate roles follow the rule the frame builders already rely on for
    Chronos-2: a column in both frames is known-future, one only in ``df`` is
    past-only. Items of different lengths are left-padded with NaN, which Timestral
    masks as missing. ``cross_learning`` is accepted and ignored: Timestral
    forecasts each airport as its own batch row, with nothing shared between rows.
    """

    def __init__(self, forecaster):
        self.forecaster = forecaster

    def _level_indices(self, quantile_levels):
        model_levels = self.forecaster.quantile_levels
        indices = {}
        for q in quantile_levels:
            idx = next((i for i, m in enumerate(model_levels) if abs(m - q) < 1e-9), None)
            if idx is None:
                # Not interpolated: a published quantile the model never emitted
                # would be a number nobody can evaluate against its own forecast.
                raise ValueError(f"Timestral does not emit quantile {q}; its levels are {model_levels}")
            indices[q] = idx
        return indices

    def predict_df(
        self,
        df,
        future_df=None,
        prediction_length=96,
        quantile_levels=None,
        id_column="item_id",
        timestamp_column="timestamp",
        target="queue",
        **_,
    ):
        if quantile_levels is None:
            quantile_levels = [0.1, 0.5, 0.9]
        level_indices = self._level_indices(quantile_levels)
        if future_df is None or len(future_df) == 0:
            future_df = _future_frame(df, id_column, timestamp_column, prediction_length)

        covariates = [c for c in df.columns if c not in (id_column, timestamp_column, target)]
        known_cols = [c for c in covariates if c in future_df.columns]
        past_cols = [c for c in covariates if c not in future_df.columns]

        contexts = {k: g.sort_values(timestamp_column) for k, g in df.groupby(id_column, sort=False)}
        futures = {k: g.sort_values(timestamp_column) for k, g in future_df.groupby(id_column, sort=False)}
        items = list(contexts)
        h = prediction_length
        t = max(len(g) for g in contexts.values())

        target_arr = np.full((len(items), 1, t), np.nan)
        past_arr = np.full((len(items), len(past_cols), t), np.nan) if past_cols else None
        known_arr = np.full((len(items), len(known_cols), t + h), np.nan) if known_cols else None
        bases = []
        for i, item in enumerate(items):
            ctx, fut = contexts[item], futures.get(item)
            if fut is None or len(fut) != h:
                raise ValueError(
                    f"future_df must hold exactly {h} rows for {item!r}, "
                    f"got {0 if fut is None else len(fut)}"
                )
            start = t - len(ctx)
            target_arr[i, 0, start:] = ctx[target].to_numpy(dtype=float)
            if past_arr is not None:
                past_arr[i, :, start:] = ctx[past_cols].to_numpy(dtype=float).T
            if known_arr is not None:
                known_arr[i, :, start:t] = ctx[known_cols].to_numpy(dtype=float).T
                known_arr[i, :, t:] = fut[known_cols].to_numpy(dtype=float).T
            bases.append(fut[[id_column, timestamp_column]])

        forecast = self.forecaster.forecast(
            target_arr,
            prediction_length=h,
            past_covariates=past_arr,
            known_covariates=known_arr,
        )
        # (B, 1, H, Q) -> (B, H, Q); flattened item-major to match the concatenated bases.
        quantiles = forecast.quantiles[:, 0].cpu().numpy()
        out = pd.concat(bases, ignore_index=True)
        # The median, as Chronos-2's "predictions" column is.
        out["predictions"] = forecast.median[:, 0].cpu().numpy().reshape(-1)
        for q, idx in level_indices.items():
            out[str(q)] = quantiles[..., idx].reshape(-1)
        return out


def _add_time_covariates(df, timestamp_col="timestamp"):
    """Add deterministic calendar covariates that are known for future timestamps."""
    out = df.copy()
    ts = pd.to_datetime(out[timestamp_col])

    out["hour"] = ts.dt.hour.astype(float)
    out["minute"] = ts.dt.minute.astype(float)
    out["day_of_week"] = ts.dt.dayofweek.astype(float)
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype(float)
    out["month"] = ts.dt.month.astype(float)

    minute_of_day = (ts.dt.hour * 60 + ts.dt.minute).astype(float)
    week_minute = (ts.dt.dayofweek * 1440 + minute_of_day).astype(float)
    day_of_year = ts.dt.dayofyear.astype(float)

    out["tod_sin"] = np.sin(2 * np.pi * minute_of_day / 1440.0)
    out["tod_cos"] = np.cos(2 * np.pi * minute_of_day / 1440.0)
    out["tow_sin"] = np.sin(2 * np.pi * week_minute / 10080.0)
    out["tow_cos"] = np.cos(2 * np.pi * week_minute / 10080.0)
    out["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return out


def _load_holiday_calendar(code):
    """Resolve ``code``'s holiday calendar factory, or None if unavailable.

    ``holidays`` is imported lazily (the idiom used for torch above) so a runtime
    image without it degrades to NaN holiday covariates instead of failing to
    start the service. An airport with no mapped country returns None for the
    same reason.
    """
    country = _HOLIDAY_COUNTRIES.get(code)
    if country is None:
        return None
    name, tz = country
    try:
        holidays = importlib.import_module("holidays")
    except Exception as exc:  # pragma: no cover - depends on runtime image
        logger.warning("Unable to import holidays: %s", exc)
        return None
    factory = getattr(holidays, name, None)
    if factory is None:
        logger.warning("holidays package has no calendar %r (airport %s)", name, code)
        return None
    return factory, tz


def _holiday_values(index, payload):
    """is_holiday / is_holiday_eve for a DatetimeIndex of naive-UTC timestamps.

    Floats, not strings: Chronos-2 one-hot encodes string columns, so a string
    flag would change the model's input width between refreshes depending on
    which categories happened to appear in the window.
    """
    factory, tz = payload
    local = pd.DatetimeIndex(index)
    local = (local.tz_localize("UTC") if local.tz is None else local).tz_convert(tz)

    if len(local) == 0:
        empty = np.zeros(0, dtype=float)
        return {"is_holiday": empty, "is_holiday_eve": empty}

    # Explicit year range, as ml_api does: the calendar is then fully populated
    # and membership tests don't depend on the package's lazy expansion. +1 year
    # because the eve lookup reaches one day past the end of the window.
    years = range(int(local.year.min()), int(local.year.max()) + 2)
    calendar = factory(years=list(years))

    dates = local.date
    one_day = datetime.timedelta(days=1)
    return {
        "is_holiday": np.fromiter(
            (1.0 if d in calendar else 0.0 for d in dates), dtype=float, count=len(dates)
        ),
        "is_holiday_eve": np.fromiter(
            ((d + one_day) in calendar for d in dates), dtype=float, count=len(dates)
        ),
    }


def _add_exogenous_covariates(df, code, exog=None, timestamp_col="timestamp"):
    """Attach every EXOG_COLUMNS to ``df``, NaN wherever a source can't supply it.

    This function must not raise. Each source is isolated in its own try/except,
    because an exogenous input is by definition something outside our control:
    an unreachable provider or a bad response should cost us that covariate, not
    the whole forecast. NaN is the right encoding for "unknown" -- Chronos-2
    attention-masks NaN past covariates and ignores NaN future ones -- whereas
    zero-filling would assert something false (zero departures is a statement;
    "no data" is not).

    ``exog`` selects the active sources and defaults to EXOG_SOURCES. Passing an
    empty sequence yields all-NaN exogenous columns, which is how the backtest
    runs a control arm in the same process as a treatment arm; a module-level
    toggle could not do that without the two arms racing.
    """
    out = df.copy()
    # Unconditionally, and before consulting any source: the schema is a promise
    # this function keeps on its own, not one contingent on the sources.
    for col in EXOG_COLUMNS:
        out[col] = np.nan

    sources = EXOG_SOURCES if exog is None else tuple(exog)
    if len(out) == 0 or not sources:
        return out

    index = pd.DatetimeIndex(pd.to_datetime(out[timestamp_col]))
    for source in sources:
        try:
            payload = source.load(code)
            if payload is None:
                logger.debug("Exogenous source %r has nothing for %s", source.name, code)
                continue
            values = source.values(index, payload)
            # Materialise every column before assigning any, so a source that
            # fails halfway cannot leave a half-populated set behind -- which
            # would read downstream as a genuine partial-coverage signal.
            resolved = {}
            for col in source.columns:
                arr = np.asarray(values[col], dtype=float)
                if arr.shape != (len(out),):
                    raise ValueError(
                        f"{source.name}.{col} returned {arr.shape}, expected ({len(out)},)"
                    )
                resolved[col] = arr
            for col, arr in resolved.items():
                out[col] = arr
        except Exception as exc:  # noqa: BLE001 - a source may never break the forecast
            logger.warning(
                "Exogenous source %r failed for %s (%s); leaving %s as NaN",
                source.name, code, exc, ", ".join(source.columns),
            )
    return out


def _add_covariates(df, code, cov_tables, exog=None, timestamp_col="timestamp"):
    """The single covariate builder.

    Context and horizon frames both go through here -- that is what makes column
    parity structural rather than a coincidence of two call sites calling the
    same adders in the same order. Chronos-2 treats a column present in both
    frames as known-future and one present only in the context as past-only, so
    a column that silently appears in one frame and not the other changes what
    the model is told without changing anything visible.
    """
    out = _add_time_covariates(df, timestamp_col=timestamp_col)
    out = _add_history_queue_covariates(out, cov_tables, timestamp_col=timestamp_col)
    return _add_exogenous_covariates(out, code, exog=exog, timestamp_col=timestamp_col)


def _build_historical_covariate_tables(history_df):
    """Build lookup tables for historical queue-derived covariates."""
    hist_series = history_df["queue"].copy().sort_index()

    hist_tmp = hist_series.to_frame("queue").reset_index()
    hist_tmp["hour"] = hist_tmp["timestamp"].dt.hour
    hist_tmp["minute"] = hist_tmp["timestamp"].dt.minute
    hist_tmp["day_of_week"] = hist_tmp["timestamp"].dt.dayofweek

    profile_dow_hm = hist_tmp.groupby(["day_of_week", "hour", "minute"])["queue"].mean()
    profile_hm = hist_tmp.groupby(["hour", "minute"])["queue"].mean()
    global_mean = float(hist_series.mean()) if len(hist_series) > 0 else 0.0

    return {
        "hist_series": hist_series,
        "profile_dow_hm": profile_dow_hm,
        "profile_hm": profile_hm,
        "global_mean": global_mean,
    }


def _profile_for_index(index, cov_tables):
    """Seasonal expectation (day-of-week x time-of-day) for each timestamp."""
    ts = pd.Series(pd.to_datetime(index))
    keys_dow_hm = pd.MultiIndex.from_arrays(
        [ts.dt.dayofweek.to_numpy(), ts.dt.hour.to_numpy(), ts.dt.minute.to_numpy()],
        names=["day_of_week", "hour", "minute"],
    )
    keys_hm = pd.MultiIndex.from_arrays(
        [ts.dt.hour.to_numpy(), ts.dt.minute.to_numpy()],
        names=["hour", "minute"],
    )
    profile = cov_tables["profile_dow_hm"].reindex(keys_dow_hm).to_numpy(dtype=float)
    fallback = cov_tables["profile_hm"].reindex(keys_hm).to_numpy(dtype=float)
    profile = np.where(np.isnan(profile), fallback, profile)
    profile = np.where(np.isnan(profile), cov_tables["global_mean"], profile)
    return pd.Series(profile, index=index)


def _nan_runs(mask):
    """Start/stop index pairs of each consecutive True run in a boolean array."""
    runs, start = [], -1
    for i, flag in enumerate(mask):
        if flag and start == -1:
            start = i
        elif not flag and start != -1:
            runs.append((start, i))
            start = -1
    if start != -1:
        runs.append((start, len(mask)))
    return runs


def _seasonal_fill(series, cov_tables, max_gap_steps):
    """Bridge interior gaps with the seasonal profile plus a drifting offset.

    Plain linear interpolation is fine over a few missing samples but destroys
    the signal over long ones: a straight line across a 13 h scraper outage
    flattens an entire night-and-morning cycle into a ramp, and the model reads
    that fabrication as real. Instead we interpolate the *residual* (observed
    minus seasonal profile) and add the profile back, which reproduces the usual
    daily shape while still matching the observed values at both gap edges. For
    short gaps the profile is nearly constant, so this degrades to the linear
    behaviour it replaces.

    Only interior gaps of at most ``max_gap_steps`` are bridged. Leading and
    trailing gaps are never extrapolated, and longer gaps stay NaN so they still
    split the series. Returns ``(filled_series, rows_filled, longest_gap_filled)``.
    """
    filled = series.copy()
    isna = series.isna().to_numpy()
    if not isna.any():
        return filled, 0, 0

    profile = _profile_for_index(series.index, cov_tables)
    residual = series - profile
    # np.array, not to_numpy(): under copy-on-write pandas hands back a read-only
    # view of the Series' own buffer when the dtype already matches, and writing to
    # it raises. This is the only array below that gets mutated.
    values = np.array(filled, dtype=float)
    residual_values = residual.to_numpy(dtype=float)
    profile_values = profile.to_numpy(dtype=float)

    rows_filled = 0
    longest = 0
    for start, stop in _nan_runs(isna):
        # Interior only: an edge gap has no anchor on one side, so bridging it
        # would be extrapolation.
        if start == 0 or stop == len(values):
            continue
        if (stop - start) > max_gap_steps:
            continue

        left_residual = residual_values[start - 1]
        right_residual = residual_values[stop]
        span = stop - start + 1
        for offset, i in enumerate(range(start, stop), start=1):
            weight = offset / span
            drift = left_residual + (right_residual - left_residual) * weight
            # A downward drift can push a low-season slot below zero; a queue
            # cannot be negative, and feeding one to the model invents a value no
            # observation could ever take.
            values[i] = max(0.0, profile_values[i] + drift)

        rows_filled += stop - start
        longest = max(longest, stop - start)

    return pd.Series(values, index=series.index, name=series.name), rows_filled, longest


def _add_history_queue_covariates(df, cov_tables, timestamp_col="timestamp"):
    """Add lag/profile covariates from historical queue values."""
    out = df.copy()
    ts = pd.to_datetime(out[timestamp_col])
    hist_series = cov_tables["hist_series"]
    profile_dow_hm = cov_tables["profile_dow_hm"]
    profile_hm = cov_tables["profile_hm"]
    global_mean = cov_tables["global_mean"]

    # Exact lag lookups.
    lag_30d = hist_series.reindex(ts - pd.Timedelta(days=30)).to_numpy(dtype=float)
    lag_365d = hist_series.reindex(ts - pd.Timedelta(days=365)).to_numpy(dtype=float)

    # Seasonal profile lookups.
    keys_dow_hm = pd.MultiIndex.from_arrays(
        [ts.dt.dayofweek.to_numpy(), ts.dt.hour.to_numpy(), ts.dt.minute.to_numpy()],
        names=["day_of_week", "hour", "minute"],
    )
    keys_hm = pd.MultiIndex.from_arrays(
        [ts.dt.hour.to_numpy(), ts.dt.minute.to_numpy()],
        names=["hour", "minute"],
    )
    profile_slot = profile_dow_hm.reindex(keys_dow_hm).to_numpy(dtype=float)
    profile_time = profile_hm.reindex(keys_hm).to_numpy(dtype=float)

    # Fill lag covariates with profile-based fallbacks when exact timestamp match is unavailable.
    lag_30d = np.where(np.isnan(lag_30d), profile_slot, lag_30d)
    lag_30d = np.where(np.isnan(lag_30d), profile_time, lag_30d)
    lag_30d = np.where(np.isnan(lag_30d), global_mean, lag_30d)

    lag_365d = np.where(np.isnan(lag_365d), profile_slot, lag_365d)
    lag_365d = np.where(np.isnan(lag_365d), profile_time, lag_365d)
    lag_365d = np.where(np.isnan(lag_365d), global_mean, lag_365d)

    profile_slot = np.where(np.isnan(profile_slot), profile_time, profile_slot)
    profile_slot = np.where(np.isnan(profile_slot), global_mean, profile_slot)
    profile_time = np.where(np.isnan(profile_time), global_mean, profile_time)

    out["queue_lag_30d"] = lag_30d.astype(float)
    out["queue_lag_365d"] = lag_365d.astype(float)
    out["queue_avg_dow_time"] = profile_slot.astype(float)
    out["queue_avg_time"] = profile_time.astype(float)
    return out


def get_forecast_pipeline(model=None, model_id=None):
    """Load a forecaster lazily and keep it in memory across retraining cycles.

    Defaults to the configured FORECAST_MODEL. The backtest passes both arguments
    to score several models side by side through this same loader.
    """
    model = model or FORECAST_MODEL
    if model not in FORECAST_MODELS:
        raise ValueError(f"model={model!r}; expected one of {FORECAST_MODELS}")
    if model_id is None:
        model_id = TIMESTRAL_MODEL_ID if model == "timestral" else CHRONOS2_MODEL_ID
    key = (model, model_id)
    if key in _pipelines:
        return _pipelines[key]

    if model == "timestral":
        available, import_error, device = TimestralForecaster is not None, _timestral_import_error, TIMESTRAL_DEVICE
    else:
        available, import_error, device = BaseChronosPipeline is not None, _chronos_import_error, CHRONOS2_DEVICE_MAP
    if not available:
        logger.warning(
            "%s import failed; using naive fallback pipeline. error=%s", model, import_error,
        )
        _pipelines[key] = _NaiveFallbackPipeline()
        return _pipelines[key]

    start = time.time()
    if model == "timestral":
        pipeline = _TimestralPipeline(TimestralForecaster.from_pretrained(model_id, device=device))
    else:
        pipeline = BaseChronosPipeline.from_pretrained(model_id, device_map=device)
    logger.info(
        "Loaded %s pipeline model=%s device=%s in %.2fs",
        model, model_id, device, time.time() - start,
    )
    _pipelines[key] = pipeline
    return pipeline


def _single_line_message(code, message):
    return [{
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "message": f"{code}: {message}",
    }]


def _as_naive_utc(ts):
    """Coerce a timestamp to the naive-UTC convention used throughout this module.

    Every internal index is naive UTC, so an aware timestamp handed in from
    outside (the backtest origins are tz-aware) would raise on subtraction
    rather than compare wrongly. Converting is the difference between a caller
    being able to pass whatever it holds and having to know our convention.
    """
    ts = pd.Timestamp(ts)
    return ts.tz_convert("UTC").tz_localize(None) if ts.tz is not None else ts


def _prepare_airport_context(df_raw, code, now=None, exog=None):
    """Prepare univariate context dataframe for Chronos-2 predict_df.

    ``now`` is injectable so a backtest can evaluate at a historical origin. The
    staleness gate below exists to stop production serving an already-elapsed
    horizon; at a backtest origin *every* context is stale by construction, so
    with a wall clock the gate rejects all of them -- which is exactly what
    silently zeroed the Chronos arm of eval/backtest.py. Callers that omit it get
    the wall clock, so serving behaviour is unchanged.

    ``exog`` selects the exogenous covariate sources (see
    _add_exogenous_covariates); it is a parameter rather than module state so the
    backtest can hold a control and a treatment arm open at the same time.
    """
    df_code = df_raw[df_raw["airport"] == code].copy()
    stats = {
        "raw_rows": int(len(df_code)),
        "valid_rows": 0,
        "negative_sentinel_rows": 0,
        "rows_needing_fill": 0,
        "rows_not_needing_fill": 0,
        "rows_ffilled": 0,
        "rows_not_ffilled": 0,
        "rows_seasonally_filled": 0,
        "longest_gap_filled_steps": 0,
        "rows_missing_after_fill": 0,
        "context_rows": 0,
        "context_synthetic_ratio": 0.0,
        "context_age_minutes": None,
        "window_days": CONTEXT_DAYS,
        "window_start": None,
        "window_end": None,
        "window_grid_rows": 0,
        "window_observed_rows": 0,
        "window_coverage_ratio": 0.0,
        "selected_segment_start": None,
        "selected_segment_end": None,
        "status": "ok",
        "status_message": "",
    }

    if df_code.empty:
        stats["status"] = "no_rows"
        stats["status_message"] = "No rows found for airport"
        return None, stats, None

    df_code["timestamp"] = pd.to_datetime(df_code["timestamp"], utc=True).dt.tz_convert(None)
    df_code["queue"] = pd.to_numeric(df_code["queue"], errors="coerce")
    # Upstream feeds use -1 as a "closed / no reading" sentinel (LHR does this
    # overnight). Stored as-is it becomes a queue of minus one minute, which drags
    # the seasonal profile for those slots below zero. It means "unknown", so drop
    # it and let the gap machinery deal with it.
    negative_sentinels = int((df_code["queue"] < 0).sum())
    df_code.loc[df_code["queue"] < 0, "queue"] = np.nan
    stats["negative_sentinel_rows"] = negative_sentinels
    df_code = df_code.dropna(subset=["timestamp", "queue"])
    stats["valid_rows"] = int(len(df_code))
    if df_code.empty:
        stats["status"] = "no_valid_rows"
        stats["status_message"] = "No valid queue history after cleanup"
        return None, stats, None

    df_code["timestamp"] = df_code["timestamp"].dt.floor(RESAMPLE_FREQUENCY)
    df_code = (
        df_code[["timestamp", "queue"]]
        .groupby("timestamp", as_index=True)
        .mean()
        .sort_index()
    )

    full_history = df_code.copy()
    cov_tables = _build_historical_covariate_tables(full_history)

    # Focus on recent history to make context and fill metrics meaningful for near-term forecasting.
    window_end = df_code.index.max()
    window_start = window_end - pd.Timedelta(days=CONTEXT_DAYS)
    df_code = df_code[df_code.index >= window_start]
    stats["window_start"] = window_start.isoformat()
    stats["window_end"] = window_end.isoformat()
    stats["window_observed_rows"] = int(len(df_code))

    if df_code.empty:
        stats["status"] = "no_recent_rows"
        stats["status_message"] = f"No rows in last {CONTEXT_DAYS} days"
        return None, stats, None

    # Build a strictly regular time grid so Chronos can infer frequency.
    regular_index = pd.date_range(
        start=df_code.index.min(),
        end=df_code.index.max(),
        freq=RESAMPLE_FREQUENCY,
    )
    df_code = df_code.reindex(regular_index)
    df_code.index.name = "timestamp"
    stats["window_grid_rows"] = int(len(df_code))
    missing_before_fill = int(df_code["queue"].isna().sum())
    stats["rows_needing_fill"] = missing_before_fill
    stats["rows_not_needing_fill"] = int(len(df_code) - missing_before_fill)
    stats["rows_ffilled"] = stats["rows_needing_fill"]
    stats["rows_not_ffilled"] = stats["rows_not_needing_fill"]
    if len(df_code) > 0:
        stats["window_coverage_ratio"] = float(stats["rows_not_needing_fill"] / len(df_code))

    # Bridge gaps up to MAX_FILL_GAP_STEPS using the seasonal profile, so an
    # outage costs us its own duration rather than every observation before it.
    was_missing = df_code["queue"].isna().to_numpy()
    df_code["queue"], rows_filled, longest_gap = _seasonal_fill(
        df_code["queue"], cov_tables, MAX_FILL_GAP_STEPS
    )
    stats["rows_seasonally_filled"] = rows_filled
    stats["longest_gap_filled_steps"] = longest_gap
    stats["rows_missing_after_fill"] = int(df_code["queue"].isna().sum())

    # Select the most recent contiguous non-missing segment. It must be the most
    # recent one rather than the longest: the forecast is anchored to the end of
    # the context, so a longer but older segment yields a forecast for a window
    # that has already elapsed -- which every consumer then discards, while the
    # retrain still reports success.
    valid_mask = (~df_code["queue"].isna()).to_numpy()
    seg_start = seg_end = -1
    for i in range(len(valid_mask) - 1, -1, -1):
        if valid_mask[i]:
            if seg_end == -1:
                seg_end = i + 1
            seg_start = i
        elif seg_end != -1:
            break

    if seg_end == -1:
        stats["status"] = "no_contiguous_segment"
        stats["status_message"] = "No contiguous segment available after gap handling"
        return None, stats, None

    df_code = df_code.iloc[seg_start:seg_end].copy()
    stats["selected_segment_start"] = df_code.index.min().isoformat()
    stats["selected_segment_end"] = df_code.index.max().isoformat()

    # What share of the context we reconstructed rather than observed. Exposed so
    # a degrading scraper shows up as rising synthetic content instead of quietly
    # turning the forecast into a replay of the seasonal profile.
    segment_missing = was_missing[seg_start:seg_end]
    if len(segment_missing) > 0:
        stats["context_synthetic_ratio"] = float(segment_missing.mean())

    # Refuse to forecast from a context that has already gone cold: the horizon
    # is anchored to the context end, so most or all of it would lie in the past.
    # Reporting no forecast is honest; emitting an elapsed one is not.
    now = pd.Timestamp.now("UTC").tz_localize(None) if now is None else _as_naive_utc(now)
    context_age = now - df_code.index.max()
    stats["context_age_minutes"] = int(context_age.total_seconds() // 60)
    if context_age > pd.Timedelta(minutes=MAX_CONTEXT_AGE_MINUTES):
        stats["status"] = "stale_history"
        stats["status_message"] = (
            f"Most recent history ends {df_code.index.max().isoformat()}, "
            f"{stats['context_age_minutes']} min ago (limit "
            f"{MAX_CONTEXT_AGE_MINUTES}); refusing to forecast an elapsed window"
        )
        return None, stats, None
    df_code = df_code.reset_index()
    stats["context_rows"] = int(len(df_code))

    if len(df_code) < PREDICTION_LENGTH * 2:
        stats["status"] = "insufficient_history"
        stats["status_message"] = (
            f"Not enough history after preprocessing: {len(df_code)} rows"
        )
        return None, stats, None

    df_code["item_id"] = code
    if getattr(df_code["timestamp"].dt, "tz", None) is not None:
        df_code["timestamp"] = df_code["timestamp"].dt.tz_localize(None)
    df_code = _add_covariates(df_code, code, cov_tables, exog=exog)
    return df_code, stats, cov_tables


def _build_future_covariates(context_df, code, cov_tables, exog=None):
    """Build known future covariates for the forecast horizon."""
    offset = pd.tseries.frequencies.to_offset(RESAMPLE_FREQUENCY)
    last_ts = pd.to_datetime(context_df["timestamp"]).max()
    future_timestamps = pd.date_range(
        start=last_ts + offset,
        periods=PREDICTION_LENGTH,
        freq=offset,
    )
    future_df = pd.DataFrame({
        "item_id": code,
        "timestamp": future_timestamps,
    })
    return _add_covariates(future_df, code, cov_tables, exog=exog)


def _align_covariate_columns(context_df, future_df):
    """Drop exogenous covariates that cannot teach the model anything this refresh.

    Chronos-2 is in-context: it infers the covariate->target relationship from the
    context window at inference time. A column that is all-NaN across the whole
    context is a dead channel -- masked in the past, and per the docs "not
    utilized" in the future -- so carrying it only widens the input.

    Populated for an item's context but missing for that same item's horizon means
    a source outage mid-refresh. Dropping from BOTH frames makes that degrade to
    "forecast without this covariate" rather than a horizon that loses it halfway
    through, which is the case the model has no way to express. Items with no
    context values at all are ignored, which is what lets partial airport coverage
    survive while a real outage does not.

    Only exogenous columns are considered. Calendar and queue covariates are full
    by construction, so a NaN there is a bug to surface, not a degradation to
    absorb -- silently dropping one would hide it.

    Returns ``(context_df, future_df, dropped)``.
    """
    dropped = []
    for col in EXOG_COLUMNS:
        if col not in context_df.columns or col not in future_df.columns:
            continue
        ctx_covered = context_df.groupby("item_id")[col].apply(lambda s: bool(s.notna().any()))
        covered_items = [item for item, ok in ctx_covered.items() if ok]
        if not covered_items:
            dropped.append(col)
            continue
        fut_covered = future_df.groupby("item_id")[col].apply(lambda s: bool(s.notna().any()))
        if not all(bool(fut_covered.get(item, False)) for item in covered_items):
            dropped.append(col)

    if dropped:
        logger.warning(
            "Dropping covariate(s) with no usable coverage this refresh: %s",
            ", ".join(dropped),
        )
        context_df = context_df.drop(columns=dropped)
        future_df = future_df.drop(columns=dropped)
    return context_df, future_df, dropped


def _quantile_column_name(pred_df, quantile):
    """Find the column in a predict_df output holding ``quantile``.

    Chronos-2 names quantile columns by ``str(q)`` (e.g. "0.1", "0.05"). We try
    the shortest string forms and the float key, and only fall back to 1-decimal
    formatting for true deciles — otherwise 0.05 would map onto the "0.1" column.
    """
    q = float(quantile)
    columns = pred_df.columns
    candidates = [str(q), f"{q:g}", q]
    if abs(round(q, 1) - q) < 1e-9:
        candidates.append(f"{q:.1f}")
    for c in candidates:
        if c in columns:
            return c
    return None


def _api_quantile_key(quantile):
    """Public JSON key for a quantile level.

    Deciles keep their historical 1-decimal keys ("0.1".."0.9") for backward
    compatibility; finer levels use their shortest string form ("0.05", ...).
    """
    q = float(quantile)
    if abs(round(q, 1) - q) < 1e-9:
        return f"{q:.1f}"
    return f"{q:g}"


def _format_predictions(pred_df):
    """Format a Chronos prediction dataframe into API response records."""
    quantile_cols = {q: _quantile_column_name(pred_df, q) for q in QUANTILE_LEVELS}
    if "predictions" in pred_df.columns:
        mean_col = "predictions"
    elif "mean" in pred_df.columns:
        mean_col = "mean"
    else:
        mean_col = quantile_cols.get(0.5)

    rows = []
    for _, row in pred_df.sort_values("timestamp").iterrows():
        mean_val = row[mean_col] if mean_col is not None else None
        rec = {
            "timestamp": pd.to_datetime(row["timestamp"]).strftime("%Y-%m-%dT%H:%M:%S"),
            "mean": float(mean_val) if mean_val is not None and pd.notna(mean_val) else None,
        }

        for q in QUANTILE_LEVELS:
            col = quantile_cols.get(q)
            if col is not None and pd.notna(row[col]):
                rec[_api_quantile_key(q)] = float(row[col])

        # Frontend Low/High band aliases (waitport airport page).
        if "0.3" in rec:
            rec["q30"] = rec["0.3"]
        if "0.7" in rec:
            rec["q70"] = rec["0.7"]

        rows.append(rec)

    return rows


def _prep_only_metrics(stats):
    """Metrics record for an airport that never reached the model (prep failed)."""
    record = {
        "model": FORECAST_MODEL_ID,
        "device_map": FORECAST_DEVICE,
        "cross_learning": FORECAST_CROSS_LEARNING,
        "prediction_length": PREDICTION_LENGTH,
        "total_time_seconds": 0.0,
        "last_trained": datetime.datetime.now().isoformat(),
    }
    record.update(stats or {})
    return record


def _reject_truncated_history(response, rows):
    """Refuse a partial history rather than forecasting from an arbitrary slice.

    PostgREST caps responses silently when db-max-rows is set, answering 206 with the
    true total after the slash in Content-Range; nothing else in the response tells a
    capped result apart from a complete one. Because the query is unordered, the rows
    we would keep are arbitrary, so a cap introduced upstream -- or a proxy limit --
    would quietly degrade every forecast rather than break anything visibly.

    retrain() treats the raise as a failed refresh and carries on serving the
    last-good forecasts, which is the honest outcome; /health surfaces it if the
    condition persists long enough to matter.
    """
    content_range = response.headers.get("Content-Range")
    if not content_range or "/" not in content_range:
        # Not every proxy forwards it, and count=exact is a request, not a promise.
        return
    total = content_range.rsplit("/", 1)[1].strip()
    if not total.isdigit():
        return
    if rows < int(total):
        raise RuntimeError(
            f"History truncated by the API: received {rows} of {total} rows. "
            "A server-side row cap (PostgREST db-max-rows, or a proxy limit) makes "
            "the forecast depend on an arbitrary subset of history."
        )


def _load_raw():
    """Fetch the slice of history the forecaster actually uses.

    This used to request every row and every column on every refresh: 2.85 M rows and
    roughly 240 MB an hour, of which three columns and the last ~14 months are read.
    The remainder was transferred, JSON-parsed and discarded -- and at that size the
    transfer is itself a liability. Filtering server-side takes it to ~940 k rows and
    ~67 MB.
    """
    cutoff = (
        pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(days=HISTORY_DAYS)
    ).strftime("%Y-%m-%dT%H:%M:%S")
    response = requests.get(
        CPHAPI_HOST,
        params={"select": ",".join(RAW_COLUMNS), "timestamp": f"gte.{cutoff}"},
        # Makes PostgREST report the unpaginated total in Content-Range. Without it
        # the header reads "/*" and a row cap would be undetectable.
        headers={"Prefer": "count=exact"},
        timeout=FETCH_TIMEOUT,
    )
    response.raise_for_status()
    df = pd.DataFrame(response.json())
    _reject_truncated_history(response, len(df))
    logger.info(
        "Fetched %d rows of history covering %d days (since %s)",
        len(df), HISTORY_DAYS, cutoff,
    )
    return df


def _run_forecast(df_raw):
    """Forecast every airport in one batched cross-learning predict_df call.

    Returns ``(forecasts, metrics)`` dicts keyed by airport code. Airports
    without enough history get an informational message instead of a forecast.
    """
    contexts, futures, prep_stats = [], [], {}
    forecasts, metrics = {}, {}

    for code in VALID_AIRPORTS:
        ctx, stats, cov = _prepare_airport_context(df_raw, code)
        prep_stats[code] = stats
        if ctx is None:
            forecasts[code] = _single_line_message(code, stats["status_message"])
            metrics[code] = _prep_only_metrics(stats)
            continue
        contexts.append(ctx)
        futures.append(_build_future_covariates(ctx, code, cov))

    if not contexts:
        return forecasts, metrics

    context_df = pd.concat(contexts, ignore_index=True)
    future_df = pd.concat(futures, ignore_index=True)
    context_df, future_df, dropped_covariates = _align_covariate_columns(context_df, future_df)
    used_covariates = [c for c in COVARIATE_COLUMNS if c not in dropped_covariates]

    pipeline = get_forecast_pipeline()
    start = time.time()
    pred_df = pipeline.predict_df(
        context_df,
        future_df=future_df,
        cross_learning=CROSS_LEARNING,
        prediction_length=PREDICTION_LENGTH,
        quantile_levels=QUANTILE_LEVELS,
        id_column="item_id",
        timestamp_column="timestamp",
        target="queue",
    )
    duration = time.time() - start

    by_item = {code: g for code, g in pred_df.groupby("item_id")} if "item_id" in pred_df.columns else {}
    ctx_lengths = context_df.groupby("item_id").size().to_dict()
    fut_lengths = future_df.groupby("item_id").size().to_dict()
    n_items = len(contexts)

    for ctx in contexts:
        code = ctx["item_id"].iloc[0]
        group = by_item.get(code)
        stats = prep_stats.get(code, {})
        if group is None or len(group) == 0:
            forecasts[code] = _single_line_message(code, "No predictions returned by model")
            metrics[code] = _prep_only_metrics(stats)
            continue

        forecasts[code] = _format_predictions(group)
        record = {
            "model": FORECAST_MODEL_ID,
            "device_map": FORECAST_DEVICE,
            "cross_learning": FORECAST_CROSS_LEARNING,
            "batched_items": n_items,
            "history_rows": int(ctx_lengths.get(code, len(ctx))),
            "future_rows": int(fut_lengths.get(code, 0)),
            "prediction_length": PREDICTION_LENGTH,
            "quantile_levels": QUANTILE_LEVELS,
            # What the model was actually given, plus what it was denied. Recording
            # only the declared superset would report a covariate we dropped.
            "covariate_columns": used_covariates,
            "covariates_dropped": dropped_covariates,
            "total_time_seconds": duration,  # shared across the batched call
            "last_trained": datetime.datetime.now().isoformat(),
        }
        record.update(stats)
        metrics[code] = record

    return forecasts, metrics


# ---------------------------------------------------------------------------
# Forecast persistence (survive restarts; never serve an empty /forecast).
# ---------------------------------------------------------------------------
def _forecast_state_path():
    return os.path.join(FORECAST_DIR, "forecasts.json")


def _persist_forecasts(forecasts, metrics):
    try:
        os.makedirs(FORECAST_DIR, exist_ok=True)
        payload = {
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "predictions": forecasts,
            "metrics": metrics,
        }
        fd, tmp = tempfile.mkstemp(dir=FORECAST_DIR, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(payload, fh)
            os.replace(tmp, _forecast_state_path())
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    except Exception as exc:  # noqa: BLE001 - persistence is best-effort
        logger.warning("Could not persist forecasts to %s: %s", FORECAST_DIR, exc)


def _load_persisted_forecasts():
    path = _forecast_state_path()
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load persisted forecasts from %s: %s", path, exc)
        return None


# Latest per-airport forecasts and metrics (rebound atomically by retrain()).
train_metrics = {}
df_preds = {}
_state_lock = threading.Lock()

_scheduler = None
_initialized = False
_init_lock = threading.Lock()

app = Flask(__name__)


def retrain():
    """Refresh all forecasts. Best-effort: on failure, keep the last-good state."""
    global df_preds, train_metrics

    try:
        df_raw = _load_raw()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to load history for retrain; keeping last-good: %s", exc)
        return

    try:
        forecasts, metrics = _run_forecast(df_raw)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Batched forecast failed; keeping last-good: %s", exc)
        return

    with _state_lock:
        df_preds = forecasts
        train_metrics = metrics

    _persist_forecasts(forecasts, metrics)
    n_ok = sum(1 for recs in forecasts.values() if recs and "mean" in recs[0])
    logger.info("Retrain complete: %d/%d airports forecast", n_ok, len(VALID_AIRPORTS))


def _initialize():
    """Load persisted forecasts and start the scheduler. Idempotent."""
    global df_preds, train_metrics, _scheduler, _initialized

    with _init_lock:
        if _initialized:
            return

        payload = _load_persisted_forecasts()
        if payload:
            with _state_lock:
                df_preds = payload.get("predictions", {}) or {}
                train_metrics = payload.get("metrics", {}) or {}
            logger.info("Loaded persisted forecasts for %d airports", len(df_preds))

        if BackgroundScheduler is None:
            logger.warning(
                "apscheduler unavailable (%s); running one-shot retrain without scheduling.",
                _apscheduler_import_error,
            )
            _initialized = True
            retrain()
            return

        scheduler = BackgroundScheduler()
        scheduler.add_job(
            func=retrain,
            trigger="interval",
            hours=FORECAST_INTERVAL_HOURS,
            next_run_time=datetime.datetime.now(),  # kick an immediate, non-blocking refresh
            id="retrain",
            max_instances=1,
            coalesce=True,
        )
        scheduler.start()
        _scheduler = scheduler
        _initialized = True
        logger.info("Scheduler started: retrain every %.2f h", FORECAST_INTERVAL_HOURS)


@app.route('/forecast/<airport>', methods=['GET'])
def get_forecast(airport):
    code = airport.upper()
    if code not in VALID_AIRPORTS:
        return jsonify({'error': f'Invalid airport code: {airport}'}), 404
    with _state_lock:
        preds = df_preds.get(code, [])
    return jsonify({'predictions': preds})


def _forecast_freshness(now=None):
    """Per-airport freshness of what we are currently serving.

    ``/health`` used to answer ``{"status": "ok"}`` unconditionally, reporting only
    how many airports were loaded -- never whether those forecasts were for the
    future. That is precisely how the service spent a week serving an elapsed
    window while logging "10/10 airports forecast" every hour: the frontend
    correctly discarded every point, and nothing anywhere went red.
    """
    now = now or pd.Timestamp.now("UTC").tz_localize(None)

    with _state_lock:
        preds = dict(df_preds)
        metrics = dict(train_metrics)

    airports, usable = {}, 0
    for code in VALID_AIRPORTS:
        recs = preds.get(code) or []
        record = {
            "has_forecast": False,
            "horizon_remaining_minutes": None,
            "status": (metrics.get(code) or {}).get("status"),
            "context_age_minutes": (metrics.get(code) or {}).get("context_age_minutes"),
            "context_synthetic_ratio": (metrics.get(code) or {}).get("context_synthetic_ratio"),
        }
        # Status placeholders carry no "mean", which is also how consumers tell
        # them apart from a real forecast.
        points = [r for r in recs if isinstance(r, dict) and r.get("mean") is not None]
        if points:
            last = pd.Timestamp(max(r["timestamp"] for r in points))
            remaining = (last - now).total_seconds() / 60.0
            record["has_forecast"] = True
            record["horizon_remaining_minutes"] = int(remaining)
            if remaining >= MIN_FUTURE_HORIZON_MINUTES:
                usable += 1
        airports[code] = record

    return {
        # Serving nothing usable is the failure worth restarting for. A single
        # dead feed (EDI has sent nothing since 2025-11-21) must not flap the
        # container, so this deliberately does not require every airport.
        "status": "ok" if usable else "stale",
        "airports_usable": usable,
        "airports_loaded": len(preds),
        "min_future_horizon_minutes": MIN_FUTURE_HORIZON_MINUTES,
        "airports": airports,
    }


@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Return latest forecasting metrics."""
    with _state_lock:
        return jsonify(dict(train_metrics))


@app.route('/health', methods=['GET'])
def health():
    freshness = _forecast_freshness()
    payload = {
        "model": FORECAST_MODEL_ID,
        "chronos_available": BaseChronosPipeline is not None,
        "timestral_available": TimestralForecaster is not None,
        "cross_learning": FORECAST_CROSS_LEARNING,
        "prediction_length": PREDICTION_LENGTH,
        "resample_frequency": RESAMPLE_FREQUENCY,
        "quantile_levels": QUANTILE_LEVELS,
    }
    payload.update(freshness)
    # 503 so a container healthcheck or load balancer can act on it, instead of
    # the only symptom being an empty graph on the website.
    return jsonify(payload), (200 if freshness["status"] == "ok" else 503)


if __name__ == '__main__':
    _initialize()
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", "5000")))

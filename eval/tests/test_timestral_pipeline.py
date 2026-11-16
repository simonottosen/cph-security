"""Tests for the service's Timestral wrapper: long frames in, predict_df schema out.

A fake forecaster stands in for the network, so these check the frame <-> array
conversion (padding, covariate roles, output mapping) without downloading weights.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

_EVAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

import backtest  # noqa: E402

mod = backtest._load_forecast_module()
if mod is None:
    pytest.skip("forecast service module not importable", allow_module_level=True)

LEVELS = tuple(mod.QUANTILE_LEVELS)
MEDIAN = LEVELS.index(0.5)


class _Forecast:
    def __init__(self, quantiles):
        self.quantiles = quantiles

    @property
    def median(self):
        return self.quantiles[..., MEDIAN]


class FakeForecaster:
    """Records its inputs; quantile k of item b at step h is 1000*b + 10*h + k."""

    quantile_levels = LEVELS

    def forecast(self, context, prediction_length, past_covariates=None, known_covariates=None):
        self.context, self.past, self.known = context, past_covariates, known_covariates
        b = context.shape[0]
        values = (
            1000 * np.arange(b)[:, None, None, None]
            + 10 * np.arange(prediction_length)[None, None, :, None]
            + np.arange(len(LEVELS))[None, None, None, :]
        )
        return _Forecast(torch.as_tensor(values, dtype=torch.float32))


def _frames(h=4):
    t0 = pd.Timestamp("2026-10-01 00:00")
    step = pd.Timedelta("15min")

    def ctx(item, n):
        ts = [t0 + i * step for i in range(n)]
        return pd.DataFrame({
            "item_id": item, "timestamp": ts,
            "queue": np.arange(n, dtype=float) + 1,
            "hour": [x.hour + 0.5 for x in ts],
            "past_only": np.full(n, 7.0),
        })

    def fut(item, n_ctx):
        ts = [t0 + (n_ctx + i) * step for i in range(h)]
        return pd.DataFrame({"item_id": item, "timestamp": ts, "hour": [x.hour + 0.25 for x in ts]})

    df = pd.concat([ctx("CPH", 5), ctx("ARN", 3)], ignore_index=True)
    future_df = pd.concat([fut("CPH", 5), fut("ARN", 3)], ignore_index=True)
    return df, future_df


def test_left_pads_shorter_items_and_assigns_covariate_roles():
    fake = FakeForecaster()
    df, future_df = _frames()
    mod._TimestralPipeline(fake).predict_df(
        df, future_df=future_df, prediction_length=4, quantile_levels=list(LEVELS))

    assert fake.context.shape == (2, 1, 5)
    assert np.isnan(fake.context[1, 0, :2]).all()  # ARN padded on the left
    np.testing.assert_array_equal(fake.context[1, 0, 2:], [1.0, 2.0, 3.0])
    # In both frames -> known-future; only in df -> past-only.
    assert fake.known.shape == (2, 1, 5 + 4)
    assert fake.past.shape == (2, 1, 5)
    np.testing.assert_array_equal(fake.known[0, 0, 5:], future_df.loc[future_df.item_id == "CPH", "hour"])
    assert np.isnan(fake.past[1, 0, :2]).all() and (fake.past[1, 0, 2:] == 7.0).all()


def test_output_matches_predict_df_schema_and_maps_values_back():
    df, future_df = _frames()
    out = mod._TimestralPipeline(FakeForecaster()).predict_df(
        df, future_df=future_df, prediction_length=4, quantile_levels=list(LEVELS))

    assert len(out) == 2 * 4
    assert list(out["item_id"]) == ["CPH"] * 4 + ["ARN"] * 4
    assert list(out["timestamp"]) == list(future_df["timestamp"])
    arn = out[out.item_id == "ARN"].reset_index(drop=True)
    # Item 1, step 2: 1000 + 20 + level index.
    assert arn.loc[2, "predictions"] == 1000 + 20 + MEDIAN
    assert arn.loc[2, "0.9"] == 1000 + 20 + LEVELS.index(0.9)
    # Column names resolve the way the service's formatter looks them up.
    assert mod._quantile_column_name(out, 0.05) == "0.05"


def test_rejects_a_quantile_the_model_does_not_emit():
    df, future_df = _frames()
    with pytest.raises(ValueError, match="does not emit quantile"):
        mod._TimestralPipeline(FakeForecaster()).predict_df(
            df, future_df=future_df, prediction_length=4, quantile_levels=[0.5, 0.33])


def test_rejects_a_future_frame_shorter_than_the_horizon():
    df, future_df = _frames()
    with pytest.raises(ValueError, match="exactly 4 rows"):
        mod._TimestralPipeline(FakeForecaster()).predict_df(
            df, future_df=future_df.iloc[:-1], prediction_length=4, quantile_levels=[0.5])

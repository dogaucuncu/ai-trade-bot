"""
Offline tests: what the ML model learns is what the bot reads from it.

A training example showed the model bars up to *t* and asked for the move from
*t+1* to *t+2*, while the live prediction is read as the move right after *t*.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.bot import engine
from src.ml import lstm_model
from src.ml.lstm_model import LABEL_TO_IDX, LSTMPredictor

LOOKBACK = 20


def _prices(n=400) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    close = 100.0 * np.cumprod(1 + rng.normal(0, 0.01, n))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close) * 1.001,
        "low": np.minimum(open_, close) * 0.999, "close": close, "volume": rng.uniform(1, 2, n),
    })


def test_each_example_asks_for_the_move_after_its_last_bar():
    df = _prices()
    predictor = LSTMPredictor(hidden_size=4, num_layers=1, device="cpu")
    train, val = predictor.prepare_data(df, lookback=LOOKBACK, val_split=0.25)
    X = np.concatenate([t.dataset.tensors[0].numpy() for t in (train, val)])
    y = np.concatenate([t.dataset.tensors[1].numpy() for t in (train, val)])

    features = lstm_model._add_features(df)[predictor._feature_columns]
    bars = features.dropna().index  # the first bars have no indicators yet
    scaled = predictor._scaler.transform(features.loc[bars].to_numpy())
    next_move = df["close"].shift(-1) / df["close"]
    assert len(X) == len(bars) - LOOKBACK  # the newest bar has no next move to learn
    for k in range(len(X)):
        last = bars[k + LOOKBACK - 1]
        np.testing.assert_allclose(X[k][-1], scaled[k + LOOKBACK - 1], rtol=1e-5)
        expected = "UP" if next_move[last] > 1.003 else "DOWN" if next_move[last] < 0.997 else "SIDEWAYS"
        assert y[k] == LABEL_TO_IDX[expected]

    # The scaler may know the training bars only.
    seen = len(train.dataset) + LOOKBACK - 1
    np.testing.assert_allclose(
        predictor._scaler.data_max_, features.loc[bars].to_numpy()[:seen].max(axis=0))


def test_models_trained_on_the_old_target_are_not_used(tmp_path, monkeypatch):
    predictor = LSTMPredictor(hidden_size=4, num_layers=1, device="cpu")
    predictor.prepare_data(_prices(), lookback=LOOKBACK)
    for coin in ("NEW", "OLD"):
        predictor.save_model(tmp_path / "models" / f"{coin}_USDT_15m")
    meta = tmp_path / "models" / "OLD_USDT_15m" / "metadata.json"
    saved = json.loads(meta.read_text(encoding="utf-8"))
    del saved["target_version"]
    meta.write_text(json.dumps(saved), encoding="utf-8")

    monkeypatch.setattr(engine, "__file__", str(tmp_path / "src" / "bot" / "engine.py"))
    assert engine.BotEngine._symbols_with_model(["NEW/USDT", "OLD/USDT"], "15m") == ["NEW/USDT"]

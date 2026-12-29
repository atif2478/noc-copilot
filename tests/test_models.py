import numpy as np
import pandas as pd

from src.models.evaluate import episode_metrics
from src.models.features import KPIS, TARGET, add_features, split_by_time
from src.models.predictor import Predictor, confirmed
from src.monitoring.drift import psi
from src.pipeline import train_all
from src.simulator.generate import generate


def test_simulator_is_repeatable_and_labelled():
    first, live = generate(days=8, live_days=1)
    second, _ = generate(days=8, live_days=1)
    pd.testing.assert_frame_equal(first, second)
    assert len(live) == 10 * 96
    assert set(first["fault_type"]) == {"normal", "congestion", "interference", "hardware_failure"}


def test_split_keeps_time_order(bundle):
    train, validation, test = split_by_time(bundle[1])
    assert train["time"].max() < validation["time"].min()
    assert validation["time"].max() < test["time"].min()


def test_live_features_equal_training_features(bundle):
    """The last row built from 3 hours of data must equal the one from full history."""
    models, data = bundle
    tables = models["tables"]
    full = add_features(data, tables)
    recent = add_features(data[data["time"] > data["time"].max() - pd.Timedelta(hours=3)], tables)
    columns = models["classifier"]["features"] + models["detector"]["features"]
    for _, row in recent.groupby("tower_id").tail(1).iterrows():
        same = full[(full["tower_id"] == row["tower_id"]) & (full["time"] == row["time"])].iloc[0]
        np.testing.assert_allclose(row[columns].astype(float), same[columns].astype(float))


def test_features_never_use_the_future(bundle):
    models, data = bundle
    one = data[data["tower_id"] == "TWR001"].reset_index(drop=True)
    changed = one.copy()
    changed.loc[101:, KPIS] = 1
    before = add_features(one, models["tables"]).loc[100].drop(TARGET)
    after = add_features(changed, models["tables"]).loc[100].drop(TARGET)
    assert before.equals(after)


def test_models_are_better_than_guessing(bundle):
    models, data = bundle
    assert models["classifier"]["validation_macro_f1"] > 0.6
    _, _, test = split_by_time(data)
    result, _ = train_all.score_period(Predictor(models), data, test)
    assert result["macro_f1"] > 0.6
    assert result["alerts"]["caught_share"] > 0.7


def test_alert_needs_two_readings_from_the_same_tower():
    scored = pd.DataFrame({
        "tower_id": ["A", "A", "A", "B", "B"],
        "verdict": ["normal", "congestion", "congestion", "congestion", "normal"]})
    assert confirmed(scored).tolist() == [False, False, True, False, False]


def test_episode_metrics_on_a_known_case():
    times = pd.date_range("2026-01-01", periods=10, freq="15min", tz="UTC")
    truth = pd.DataFrame({"time": times, "tower_id": "A",
                          "fault_type": ["normal"] * 3 + ["congestion"] * 4 + ["normal"] * 3})
    scored = pd.DataFrame({"time": times, "tower_id": "A", "verdict":
                           ["normal"] * 4 + ["congestion"] * 3 + ["normal"] * 3})
    result = episode_metrics(truth, scored)
    assert (result["episodes"], result["caught_share"]) == (1, 1.0)
    assert result["median_delay_min"] == 30
    assert result["false_alarms_per_tower_week"] == 0


def test_psi_is_low_for_same_data_and_high_for_shifted_data():
    rng = np.random.default_rng(0)
    reference = rng.normal(50, 10, 20_000)
    edges = np.quantile(reference, np.arange(0.1, 1, 0.1))
    assert psi(edges, rng.normal(50, 10, 5_000)) < 0.02
    assert psi(edges, rng.normal(65, 10, 5_000)) > 0.2


def test_a_worse_model_is_not_promoted(bundle, tmp_path, monkeypatch):
    import joblib

    models, data = bundle
    _, validation, _ = split_by_time(data)
    path = tmp_path / "models.joblib"
    monkeypatch.setattr(train_all, "MODEL_PATH", path)
    assert train_all.better_than_current(0.1, data, validation) == (True, None)

    joblib.dump(models, path)
    monkeypatch.setattr(train_all.Predictor, "load", classmethod(lambda c: c(joblib.load(path))))
    promote, current = train_all.better_than_current(0.1, data, validation)
    assert not promote and current > 0.6
    assert train_all.better_than_current(current + 0.01, data, validation)[0]

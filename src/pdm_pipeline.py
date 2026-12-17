"""Hydropower predictive maintenance: dataset -> preprocessing -> RUL model -> alert level.
Runs on a SIMULATED dataset (make_sim_csv). Replace data/turbine_data.csv with real plant data later."""
import os
import numpy as np, pandas as pd
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["vibration", "temperature", "speed", "pressure"]

def make_sim_csv(path="data/turbine_data.csv", days=90, seed=0):
    """Simulated data: vibration/temperature rise (and speed/pressure drift) as each cycle ages."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-01-01", periods=days * 288, freq="5min")     # one row every 5 minutes
    day = np.arange(len(t)) / 288.0
    ends, d = [], 0.0
    while d < days:                                                      # cycles of 3-6 days
        d += rng.uniform(3, 6); ends.append(d)
    cyc_end = np.array([next(e for e in ends if e > x) for x in day])
    cyc_len = np.array([e - s for s, e in zip([0] + ends[:-1], ends)])
    start = np.array([next(s for s, e in zip([0] + ends[:-1], ends) if e > x) for x in day])
    prog = (day - start) / (cyc_end - start)                             # 0 (new) -> 1 (end of cycle)
    df = pd.DataFrame({"timestamp": t,
        "vibration":   0.40 + 0.9 * prog**2 + rng.normal(0, 0.05, len(t)),
        "temperature": 46 + 20 * prog + rng.normal(0, 0.8, len(t)),
        "speed":       428 - 12 * prog + rng.normal(0, 1.5, len(t)),
        "pressure":    5.2 - 0.6 * prog + rng.normal(0, 0.08, len(t)),
        "rul_days":    cyc_end - day})                                   # label = days left in the cycle
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)

# ---------- 1. INPUT DATASET ----------
def load_data(path="data/turbine_data.csv"):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.sort_values("timestamp").dropna().reset_index(drop=True)

# ---------- 2. PREPROCESSING ----------
def preprocess(df, window=24):
    split = int(len(df) * 0.8)                                           # chronological split: no future data in training
    train, test = df.iloc[:split], df.iloc[split:]
    pt, sc = PowerTransformer(method="yeo-johnson"), StandardScaler()
    Xtr = sc.fit_transform(pt.fit_transform(train[FEATURES]))            # fit on TRAIN only
    Xte = sc.transform(pt.transform(test[FEATURES]))                     # apply the same transform to TEST
    def windows(X, y):
        Xw = np.array([X[i:i + window].ravel() for i in range(len(X) - window)])
        return Xw, y[window:]
    return (*windows(Xtr, train["rul_days"].values), *windows(Xte, test["rul_days"].values))

# ---------- 3. MODEL (runnable baseline) ----------
def train_baseline(Xtr, ytr):
    return RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=0).fit(Xtr, ytr)

def build_cnn_lstm(window, n_feat):
    """Planned deep model (needs TensorFlow), inspired by the CNN-LSTM in Atsafack et al."""
    from tensorflow.keras import Sequential, layers
    m = Sequential([layers.Input((window, n_feat)),
        layers.Conv1D(64, 3, activation="relu"), layers.BatchNormalization(),
        layers.Conv1D(128, 3, activation="relu"),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.Bidirectional(layers.LSTM(32)), layers.Dropout(0.2),
        layers.Dense(50, activation="relu"), layers.Dense(1)])
    m.compile("adam", "mse", metrics=["mae"]); return m

# ---------- 4. ALERT LEVEL ----------
def alert_level(rul, rul_critical=1.0):
    if rul <= 0: return "ALARM"
    if rul <= rul_critical: return "CRITICAL"
    return "ACCEPTABLE"

if __name__ == "__main__":
    make_sim_csv(); df = load_data(); print(df.head(3).to_string(), "\nrows:", len(df))
    Xtr, ytr, Xte, yte = preprocess(df)
    model = train_baseline(Xtr, ytr); pred = model.predict(Xte)
    print("MAE %.3f  RMSE %.3f  R2 %.3f  (SIMULATED data)" % (mean_absolute_error(yte, pred),
          mean_squared_error(yte, pred) ** 0.5, r2_score(yte, pred)))
    for r in (3.2, 0.8, 0.0): print("predicted RUL", r, "->", alert_level(r))

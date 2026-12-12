"""
preprocessing.py
----------------
Regime normalization: cluster the 3 operating settings into regimes (KMeans),
then z-score each sensor separately inside its own regime. For FD001/FD003
(1 regime) this is just ordinary global normalization.
"""

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from data_loader import OP_SETTING_COLS, SENSOR_COLS


class RegimeNormalizer:
    def __init__(self, n_regimes):
        self.n_regimes = n_regimes
        self.kmeans = KMeans(n_clusters=n_regimes, random_state=42, n_init=10)
        self.scalers = {}

    def fit(self, train_df):
        self.kmeans.fit(train_df[OP_SETTING_COLS])
        regimes = self.kmeans.predict(train_df[OP_SETTING_COLS])
        for r in range(self.n_regimes):
            rows = train_df.loc[regimes == r, SENSOR_COLS].astype(float)
            scaler = StandardScaler()
            if len(rows) > 0:
                scaler.fit(rows)
            self.scalers[r] = scaler
        return self

    def regimes_of(self, df):
        return self.kmeans.predict(df[OP_SETTING_COLS])

    def transform(self, df):
        df = df.copy()
        regimes = self.regimes_of(df)
        df["regime"] = regimes
        # cast to float first so writing z-scores never hits an int-dtype column
        sensors = df[SENSOR_COLS].astype(float)
        for r in range(self.n_regimes):
            mask = regimes == r
            if mask.any():
                sensors.loc[mask, SENSOR_COLS] = self.scalers[r].transform(sensors.loc[mask, SENSOR_COLS])
        df[SENSOR_COLS] = sensors
        return df

    def fit_transform(self, train_df):
        self.fit(train_df)
        return self.transform(train_df)


def drop_flat_sensors(train_df, sensor_cols, std_threshold=1e-6):
    """Sensors that never change carry no information."""
    return [c for c in sensor_cols if train_df[c].std() > std_threshold]

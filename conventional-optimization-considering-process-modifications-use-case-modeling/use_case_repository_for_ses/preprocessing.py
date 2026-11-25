# %%
from pathlib import Path
import pandas as pd
from tsam import aggregate, ExtremeConfig

# %%
DATA_FILE = (
    Path(__file__).resolve().parent
    / "data"
    / "data_260131_messdas_production15&8_rohacell_complete_2024_lorenz.csv"
)

data = pd.read_csv(
    DATA_FILE,
    usecols=[
        "timestamp",
        "020.02.M.00015 z",
        "007.02.M.00015 z",
        "009.02.M.00195 z",
        "009.02.M.00199 z"
        ],
    parse_dates=["timestamp"],
)
data = data.rename(
    columns={
        "timestamp": "Time",
        "020.02.M.00015 z": "compressed_air",
        "007.02.M.00015 z": "steam_7_bar",
        "009.02.M.00195 z": "poly_ring_1",
        "009.02.M.00199 z": "poly_ring_2"
    }
)
data = data.sort_values("Time")

data = data.interpolate(method="linear", limit_direction="both")
data["elec_tempering"] = data.pop("poly_ring_1") + data.pop("poly_ring_2")

consumption_columns = ["compressed_air", "steam_7_bar", "elec_tempering"]
data[consumption_columns] = data[consumption_columns].diff()
data = data.loc[data["Time"].dt.year == 2024]
data = (
    data.set_index("Time")
    .resample("1h")
    .sum(min_count=4)
)
data = data.groupby(data.index.normalize()).filter(
    lambda day: len(day) == 24 and day.notna().all().all()
)

STEAM_KWH_PER_TONNE = 700
COMPRESSED_AIR_KWH_PER_NM3 = 0.1

data["steam_W"] = data.pop("steam_7_bar") * STEAM_KWH_PER_TONNE * 1_000
data["compressed_air_W"] = data.pop("compressed_air") * COMPRESSED_AIR_KWH_PER_NM3 * 1_000
data["elec_tempering_W"] = data.pop("elec_tempering") * 1_000
data.head()


# %%
data.describe()


# %%
extrem_config = ExtremeConfig(
    max_value=["steam_W", "compressed_air_W"]
)
agg = aggregate(
    data=data,
    n_clusters=6,
    period_duration=24,
    temporal_resolution=1.0,
    extremes=extrem_config,
)
agg_periods = agg.cluster_representatives
agg_counts = agg.cluster_counts
print(f'agg_counts: {agg_counts}')


# %%
DATA_DIR = Path(__file__).resolve().parent / "data"

agg_periods.to_csv(DATA_DIR / "agg_periods.csv")

pd.Series(
    agg_counts,
    name="count",
).rename_axis("cluster").to_csv(
    DATA_DIR / "agg_counts.csv"
)


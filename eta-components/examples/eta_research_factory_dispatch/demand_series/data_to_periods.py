import os
import pathlib
import json
import pandas as pd
import numpy as np
import pickle

from tsam.timeseriesaggregation import TimeSeriesAggregation

folder_name = "scenario_data"
step_length = 1
len_period = 24
n_periods = 6

n_typical_periods = 6

dir_path = os.path.dirname(os.path.realpath(__file__))

df_eta_summer = pd.read_csv(pathlib.Path(dir_path, "loadprofile_eta_research_factory_summer.csv"), index_col=0, parse_dates=True) / 1e3
df_eta_winter = pd.read_csv(pathlib.Path(dir_path, "loadprofile_eta_research_factory_winter.csv"), index_col=0, parse_dates=True) / 1e3
df_eta_summer = df_eta_summer.resample("60min").mean()
df_eta_winter = df_eta_winter.resample("60min").mean()
df_eta_transition = (df_eta_summer + df_eta_winter) / 2
# TODO(#1) Fix length of import files
df_eta_transition["Fussbodenkuehlung"] = 0
df_eta_transition["Fussbodenheizung"] = 0
df_eta_summer["Fussbodenkuehlung"] = 0
df_eta_winter["Fussbodenkuehlung"] = 0

df_eta_weather = pd.read_csv(
    pathlib.Path(dir_path, "eta_research_factory_weather.csv"),
    index_col=0,
    parse_dates=True,
    delimiter=";",
    decimal=",",
    usecols=(0, 2, 9),
)

df_eta_weather.columns = ["temperature", "global_irradiation"]
df_eta_weather["temperature"] += 273.15
df_eta_weather["global_irradiation"] /= 1e3
df_eta_weather = df_eta_weather.resample("60min").mean()
df_eta_weather_summer = df_eta_weather["2019-07-01":"2019-09-30"]
df_eta_weather_winter = df_eta_weather["2019-01-01":"2019-03-31"]
df_eta_weather_transition = pd.concat(
    (df_eta_weather["2019-04-01":"2019-06-30"], df_eta_weather["2019-10-01":"2019-12-31"]),
    axis=0
)

def group_by_weekday(df):
    df_grouped = df.groupby(df.index.strftime('%A %H:%M')).mean()
    df_grouped.index = pd.date_range("1970-01-01 00:00:00", "1970-01-07 23:55:00", freq="60min")
    return df_grouped

df_weather_average_summer_week = group_by_weekday(df_eta_weather_summer)
df_weather_average_winter_week = group_by_weekday(df_eta_weather_winter)
df_weather_average_transition_week = group_by_weekday(df_eta_weather_transition)

def concat_df(df_eta_research_factory, df_eta_weather):
    return pd.concat((df_eta_research_factory, df_eta_weather), axis=1)

df_eta_summer = concat_df(df_eta_summer, df_weather_average_summer_week)
df_eta_winter = concat_df(df_eta_winter, df_weather_average_winter_week)
df_eta_transition = concat_df(df_eta_transition, df_weather_average_transition_week)

df_eta_summer = df_eta_summer.resample(f"{60 * step_length}min").mean()
df_eta_winter = df_eta_winter.resample(f"{60 * step_length}min").mean()
df_eta_transition = df_eta_transition.resample(f"{60 * step_length}min").mean()

n_attrs = len(df_eta_transition.columns)
observations_summer = np.zeros((n_periods, len_period, n_attrs))
observations_winter = np.zeros((n_periods, len_period, n_attrs))
observations_transition = np.zeros((n_periods, len_period, n_attrs))
for i in range(n_periods):
    observations_summer[i, :, :] = df_eta_summer.iloc[i*len_period: (i+1) * len_period, :]
    observations_winter[i, :, :] = df_eta_winter.iloc[i*len_period: (i+1) * len_period, :]
    observations_transition[i, :, :] = df_eta_transition.iloc[i*len_period: (i+1) * len_period, :]

attr_names = (
    "cleaning_machine",
    "oven",
    "compressor",
    "floor_cooling",
    "floor_heating",
    "temperature",
    "irradiance"
)

def prepare_dataframe(observations):
    # Reshape from (n_periods, len_period, n_attrs) to (n_periods*len_period, n_attrs)
    n_periods, len_period, n_attrs = observations.shape
    reshaped = observations.reshape((n_periods * len_period, n_attrs))
    index = pd.date_range(start="2024-01-01", periods=n_periods * len_period, freq="1H")
    return pd.DataFrame(reshaped, index=index, columns=attr_names)

tp_observations_summer = prepare_dataframe(observations_summer)
tp_observations_winter = prepare_dataframe(observations_winter)
tp_observations_transition = prepare_dataframe(observations_transition)

def get_typical_period(df):
    aggregation = TimeSeriesAggregation(
        df,
        hoursPerPeriod=len_period,
        noTypicalPeriods=n_typical_periods // 3,
        segmentation=False,
        clusterMethod="k_means"
    )
    aggregated = aggregation.createTypicalPeriods()
    return aggregation, aggregated

agg_summer, tp_summer = get_typical_period(tp_observations_summer)
agg_winter, tp_winter = get_typical_period(tp_observations_winter)
agg_transition, tp_transition = get_typical_period(tp_observations_transition)

weights = {}
for period in range(n_typical_periods // 3):
    weights[period + 1] = agg_summer.clusterPeriodNoOccur[period] / 3
    weights[period + 1 + n_typical_periods // 3] = agg_winter.clusterPeriodNoOccur[period] / 3
    weights[period + 1 + n_typical_periods // 3 * 2] = agg_transition.clusterPeriodNoOccur[period] / 3

def get_dict_with_typical_period_values(idx: int):
    data = {}
    for period in range(n_typical_periods // 3):
        for step in range(len_period):
            data[period + 1, step + 1] = tp_summer.iloc[period * len_period + step, idx]
            data[period + 1 + n_typical_periods // 3, step + 1] = tp_winter.iloc[period * len_period + step, idx]
            data[period + 1 + n_typical_periods // 3 * 2, step + 1] = tp_transition.iloc[period * len_period + step, idx]
    return data

cleaning_machine = get_dict_with_typical_period_values(0)
oven = get_dict_with_typical_period_values(1)
compressor = get_dict_with_typical_period_values(2)
floor_cooling = get_dict_with_typical_period_values(3)
floor_heating = get_dict_with_typical_period_values(4)
outside = get_dict_with_typical_period_values(5)
irradiance = get_dict_with_typical_period_values(6)


os.makedirs(folder_name, exist_ok=True)
with open(pathlib.Path(folder_name, "meta_data.json"), "w") as f:
    json.dump({"n_periods": n_typical_periods, "n_time_steps": len_period, "step_length": step_length}, f)

with open(pathlib.Path(folder_name, "weights.json"), "w") as f:
    json.dump(weights, f)

with open("cleaning_machine.pkl", "wb") as f:
    pickle.dump({"P_in": cleaning_machine}, f)

with open(pathlib.Path(folder_name, "oven.pkl"), "wb") as f:
    pickle.dump({"P_out": oven}, f)

with open(pathlib.Path(folder_name, "compressor.pkl"), "wb") as f:
    pickle.dump({"P_out": compressor}, f)

with open(pathlib.Path(folder_name, "floor_cooling.pkl"), "wb") as f:
    pickle.dump({"P_in": floor_cooling}, f)

with open(pathlib.Path(folder_name, "floor_heating.pkl"), "wb") as f:
    pickle.dump({"P_in": floor_heating}, f)

with open(pathlib.Path(folder_name, "outside.pkl"), "wb") as f:
    pickle.dump({"T_db": outside}, f)

with open(pathlib.Path(folder_name, "irradiance.pkl"), "wb") as f:
    pickle.dump({"solar_irradiance": irradiance}, f)

from pathlib import Path

import pandas as pd
import eta_components.milp_component_library as mcl
import xarray as xr

if __package__:
    from .result_reporting import print_result_breakdown
else:
    from result_reporting import print_result_breakdown


### Data imports ###
DATA_DIR = Path(__file__).resolve().parent / "data"

# Periods
periods = pd.read_csv(
    DATA_DIR / "agg_periods.csv",
    index_col=[0, 1],
)
periods.index.names = ["period", "time"]

period_counts = (
    pd.read_csv(DATA_DIR / "agg_counts.csv", index_col="cluster")["count"]
    .astype(float)
)

# Prices and emission factors
scenario = pd.read_csv(
    DATA_DIR / "scenario_two.csv",
    header=[0, 1],
    index_col=0,
)
scenario.index = scenario.index.astype(int)
scenario.index.name = "year"


### System definition ###
n_years = 10
n_periods = len(period_counts)
n_time_steps = 24
step_length = 1
sys = mcl.systems.BasicSystem(
    n_years=n_years,
    n_periods=n_periods,
    n_time_steps=n_time_steps,
    step_length=step_length
)

# Demand profiles
years = range(1, n_years + 1)
def demand_from_profile(column: str) -> dict[tuple[int, int, int], float]:
    return {
        (year, int(period) + 1, int(time) + 1): -float(value)
        for year in years
        for (period, time), value in periods[column].items()
    }
demand_polymerisation = demand_from_profile("steam_W")
demand_furnace = demand_from_profile("elec_tempering_W")
comp_air_demand_polymerisation = demand_from_profile("compressed_air_W")

# Prices and emission factors
period_indices = range(1, n_periods + 1)
time_indices = range(1, n_time_steps + 1)

def expand_yearly_parameter(
    values: pd.Series,
) -> dict[tuple[int, int, int], float]:
    return {
        (year, period, time): float(values.loc[year])
        for year in years
        for period in period_indices
        for time in time_indices
    }

electricity_price = expand_yearly_parameter(
    scenario[("electricity", "unit_price")]
)
electricity_emission_factor = expand_yearly_parameter(
    scenario[("electricity", "emissions_per_unit")]
)
gas_price = expand_yearly_parameter(
    scenario[("gas", "unit_price")]
)
gas_emission_factor = expand_yearly_parameter(
    scenario[("gas", "emissions_per_unit")]
)
co2_price = scenario[("co2", "unit_price")].to_dict()


### Networks ###
el = mcl.networks.Electrical("el_net", {}, sys)
gas = mcl.networks.Gas("gas_net", {}, sys)
steam = mcl.networks.HeatingFluid("steam_net", {"T_hot": 273.15 + 150, "T_cold": 273.15 + 90}, sys)
comp_air = mcl.networks.CompressedAir("comp_air_net", {}, sys)
exhaust_heat = mcl.networks.HeatingFluid("exhaust_heat_net", {"T_hot": 273.15 + 80, "T_cold": 273.15 + 60}, sys)


### Energy sources ###
_ = mcl.traders.SimpleSeller(
    "el_seller",
    {
        "unit_price": electricity_price,
        "emissions_per_unit": electricity_emission_factor,
    },
    sys,
    network=el,
)
_ = mcl.traders.SimpleBuyer(
    "el_buyer",
    {
        "unit_price": 0, # to be adjusted?
        "emissions_per_unit": 0,
    },
    sys,
    network=el,
)
_ = mcl.traders.SimpleSeller(
    "gas_seller",
    {
        "unit_price": gas_price,
        "emissions_per_unit": gas_emission_factor,
    },
    sys,
    network=gas,
)
_ = mcl.traders.SimpleBuyer("dummy_exhaust_heat_buyer", {"unit_price": 0}, sys, network=exhaust_heat)


### Energy sinks ###
_ = mcl.sources_sinks.SimpleHeatingSink(
    "heat_demand_polymerisation",
    {"P_in": demand_polymerisation},
    sys,
    heating_network=steam)

_ = mcl.sources_sinks.SimpleElectricitySink(
    "el_demand_furnace",
    {"P_in": demand_furnace},
    sys,
    electrical_network=el)

heat_loss_steam_pipe = 5_113
_ = mcl.sources_sinks.SimpleHeatingSink(
    "loss_steam_pipe",
    {"P_in": -heat_loss_steam_pipe},
    sys,
    heating_network=steam)

_ = mcl.sources_sinks.SimpleCompressedAirSink(
    "comp_air_demand_polymerisation",
    {"P_in": comp_air_demand_polymerisation},
    sys,
    compressed_air_network=comp_air)


### Existing energy converters ###
# _ = mcl.units.equipment.operational.GasBoiler(
#     "gas_boiler",
#     {"P_out_nom": 750_000, "eta": 0.9},
#     sys,
#     heating_network=steam,
#     gas_network=gas)

_ = mcl.units.equipment.operational.CompressedAirCompressor(
    "compressor",
    {
        "P_out_nom": 100_000,
        "eta_air": 1, # consideration via demand time series
        "eta_th": 0.8},
    sys,
    compressed_air_network=comp_air,
    electrical_network=el,
    heating_network=exhaust_heat)


### Measures ###

# Substitution of pipe insulation
heat_loss_steam_pipe_new = 3_187
pipe_insu_investment_cost = 14_810
avoided_heat_loss_steam_pipe = heat_loss_steam_pipe - heat_loss_steam_pipe_new
_ = mcl.units.equipment.dimensioning.SimpleHeatingSource(
    "steam_pipe_insulation",
    {
        "P_out": avoided_heat_loss_steam_pipe,
        "investment_cost": pipe_insu_investment_cost},
    sys,
    heating_network=steam)


### Candidate converters ###
# _ = mcl.units.equipment.dimensioning.Chp(
#     "chp",
#     {
#         "P_out_nom_support": (50_000, 400_000, 700_000, 1_000_000, 1_500_000),
#         "eta": 0.87,
#         "eta_th_exhaust": 0.4604,
#         "I_B": 3_000,
#         "K": 0.88,
#     },
#     sys,
#     fuel_network=gas,
#     electrical_network=el,
#     exhaust_heat_network=steam)

_ = mcl.units.equipment.dimensioning.ElectrodeBoiler(
    "electrode_boiler",
    {
        "P_out_nom_support": (10_000, 50_000, 200_000, 400_000, 750_000),
        "eta": 0.99,
        "I_B": 5_230,
        "K": 0.60,
    },
    sys,
    electrical_network=el,
    heating_network=steam)

# _ = mcl.units.equipment.dimensioning.GasBoiler(
#     "gas_boiler_new",
#     {
#         "P_out_nom_support": (10_000, 50_000, 200_000, 400_000, 750_000),
#         "eta": 0.9,
#         "I_B": 2701.6,
#         "K": 0.4502,
#     },
#     sys,
#     gas_network=gas,
#     heating_network=steam,
# )

_ = mcl.units.equipment.dimensioning.AirWaterHeatPump(
    "steam_hp",
    {
        "P_out_nom_support": (10_000, 50_000, 200_000, 400_000, 750_000),
        "eta": 1.35,
        "I_B": 22_200,
        "K": 0.68,
    },
    sys,
    heating_network=steam,
    electrical_network=el)


### Objective function ###
objective_weights = {
    (year, int(cluster) + 1): float(count)
    for year in years
    for cluster, count in period_counts.items()
}
sys.set_objective(
    mcl.objectives.NetPresentCost(
        "npc",
        {
            "interest": 0.03,
            "weights": objective_weights,
            "emission_cost": co2_price,
            "sense": "minimize",
        },
        sys,
    )
)


### Solving & printing ###
results = sys.solve(
    solver="highs",
    options={
        "solver_options": {
            "mip_rel_gap": 1e-4,
        }
    },
)
print("-------------------------------------")
print(results.solve_info)
print("-------------------------------------")

period_coordinates = [int(period) for period in results.vars["el_seller__amount"].coords["period"].values]
representative_period_weights = xr.DataArray(
    [float(period_counts.loc[period - 1]) for period in period_coordinates],
    coords={"period": period_coordinates},
    dims=("period",),
)
electricity_sold_wh = 0.0
if "el_buyer__amount" in results.vars:
    electricity_sold_wh = float(
        (-results.vars["el_buyer__amount"] * representative_period_weights * step_length).sum().item()
    )
print(f"Total electricity sold over the planning horizon: {electricity_sold_wh / 1_000_000:.3f} MWh")
print("-------------------------------------")

print_result_breakdown(sys, results)

investment_variable_names: list[str] = []
for variable_name in results.vars.data_vars:
    if not variable_name.endswith("__is_bought"):
        continue

    investment_variable_names.append(variable_name)
    component_name = variable_name.removesuffix("__is_bought")
    investment_variable_names.extend(
        candidate_name
        for candidate_name in results.vars.data_vars
        if candidate_name.startswith(f"{component_name}__")
        and candidate_name.endswith("_nom")
    )
with xr.set_options(display_max_rows=len(investment_variable_names)):
    print(results.vars[investment_variable_names])
print("-------------------------------------")

def weighted_average_plr(plr: xr.DataArray) -> float:
    return float(plr.weighted(representative_period_weights).mean(skipna=True).item())


print("Part-load ratios:")
components_with_plr: set[str] = set()
for variable_name in results.vars.data_vars:
    if not variable_name.endswith("__plr"):
        continue

    component_name = variable_name.removesuffix("__plr")
    plr = results.vars[variable_name]
    maximum_plr = float(plr.max().item())
    average_plr = weighted_average_plr(plr)
    print(f"{component_name}: max = {maximum_plr:.3f}, average = {average_plr:.3f}")
    components_with_plr.add(component_name)

nominal_to_output_suffix = {
    "__p_heat_out_nom": "__p_heat_out",
    "__p_out_nom": "__p_useful_out",
}
for nominal_name in investment_variable_names:
    for nominal_suffix, output_suffix in nominal_to_output_suffix.items():
        if not nominal_name.endswith(nominal_suffix):
            continue

        component_name = nominal_name.removesuffix(nominal_suffix)
        output_name = f"{component_name}{output_suffix}"
        if component_name in components_with_plr or output_name not in results.vars:
            break

        nominal_capacity = results.vars[nominal_name]
        if float(nominal_capacity.max().item()) <= 0:
            print(f"{component_name}: not applicable (not bought)")
            break

        effective_plr = results.vars[output_name] / nominal_capacity.where(nominal_capacity > 0)
        maximum_plr = float(effective_plr.max(skipna=True).item())
        average_plr = weighted_average_plr(effective_plr)
        print(f"{component_name}: max = {maximum_plr:.3f}, average = {average_plr:.3f}")
        components_with_plr.add(component_name)
        break
print("-------------------------------------")


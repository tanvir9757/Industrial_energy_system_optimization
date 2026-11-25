# Units: Required Inputs and Achieved Outputs (eta-components)

All quantities use **SI units** internally: W (Watts), Wh (Watt-hours), EUR (Euro).

## eta-components (model)

| Quantity | Required input unit | Achieved output unit |
|----------|---------------------|----------------------|
| Trader `amount` (decision variable) | — (internal) | **W** (power per timestep) |
| Trader `unit_price` (config/data) | **EUR/Wh** | — |
| Trader `emissions_per_unit` | **kgCO2/Wh** or tCO2/Wh (document one) | — |
| Step length `step_length` | **h** (hours) | — |
| Objective (NPV) value | — | **EUR** |
| Unit dispatch (power variables) | — | **W** |

**Note**: If config or scenario data supplies prices in EUR/MWh, the input boundary (loader or adapter) must convert to EUR/Wh before passing to the model.

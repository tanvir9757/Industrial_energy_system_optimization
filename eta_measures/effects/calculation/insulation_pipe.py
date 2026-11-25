# %%
import math

# Substance data for dry air


def lambda_air(T):
    if T > -170 and T < 1000:
        return 0.0243 + 7.8421 * 1e-5 * T - 2.0755 * 1e-8 * T**2
    else:
        raise ValueError("Temperature out of range for dry air properties.")


def kinematic_viscosity_air(T):
    if T > -50 and T < 100:
        T_K = T + 273.15  # Convert to Kelvin
        return 4.2113 * 1e-9 * T_K**2.5 / (112 + T_K)
    else:
        raise ValueError("Temperature out of range for dry air properties.")


#  Dimensionless quantities for convective heat transfer


def alpha_convective(Nu, lamb, L):
    return Nu * lamb / L


def Grashof_number(T_amb, T_o, L, v):
    delta_T = abs(T_o - T_amb)  # absolute value of the temperature difference between surface and ambient air or medium
    return (9.81 * delta_T * L**3) / (v**2 * (T_amb + 273.15))


def Reynolds_number(w, v, L):
    return (w * L) / v


# Nusselt number pipe (outer heat transfer)
# Equations for the Nusselt number according to [VDI-Wärmeatlas], medium: dry air; temperature range
# (–50…100) °C; mean Prandtl number: 0,709; mean specific heat capacity of air 1007 J/(kg ∙ K)

# Free convection


# Vertical pipe
def Nu_vertical_pipe_free(Gr, H, d_o):
    if Gr > 0.14 and Gr < 1.4 * 1e12:
        return (0.825 + 0.3063 * Gr ** (1 / 6)) ** 2 + 0.87 * (H / d_o)
    else:
        raise ValueError("Grashof number out of range for this formula.")


# Horizontal pipe
def Nu_horizontal_pipe_free(Gr):
    if Gr > 0.14 and Gr < 1.4 * 1e12:
        return (0.752 + 0.303 * Gr ** (1 / 6)) ** 2
    else:
        raise ValueError("Grashof number out of range for this formula.")


# Forced convection (longitudinal flow around the pipe)
def Nu_forced_pipe(Re):
    if Re > 10 and Re < 1e7:
        Nu_lam = 0.592 * Re**0.5
        Nu_turb = 0.0262 * Re**0.8 / (1 - (0.5 / Re**0.1))
        return 0.3 + math.sqrt(Nu_lam**2 + Nu_turb**2)
    else:
        raise ValueError("Reynolds number out of range for forced convection.")


#  Heat radiation


def alpha_radiation(eps_1, T_o, T_amb):
    if T_o == T_amb:
        return 4 * eps_1 * 5.67e-8 * (T_amb + 273.15) ** 3
    C_12 = eps_1 * 5.67 * 1e-8
    return C_12 * ((T_o + 273.15) ** 4 - (T_amb + 273.15) ** 4) / (T_o - T_amb)


# Calculations Thermal resistance and heat loss of a pipe
# According to VDI 2055: The thermal resistance of the pipe wall and cladding sheet is neglected.


def heat_loss_per_length_pipe_(T_medium, T_amb, d_pipe_i, d_insu_o, d_insu_i, lambda_insu, alpha_i, alpha_o):
    for j in range(len(d_insu_o)):
        if d_insu_o[j] <= d_insu_i[j]:
            raise ValueError(f"Outer diameter of the insulation layer {j + 1} must be larger than the inner diameter.")
    R_l_ins = (
        1
        / (2 * math.pi)
        * sum(
            math.log(d_insu_o_i / d_insu_i_i) / lambda_insu_i
            for d_insu_o_i, d_insu_i_i, lambda_insu_i in zip(d_insu_o, d_insu_i, lambda_insu)
        )
    )
    R_l_o = 1 / (math.pi * alpha_o * d_insu_o[-1])
    R_l_i = 1 / (math.pi * alpha_i * d_pipe_i)
    k_l = 1 / (R_l_ins + R_l_o + R_l_i)
    return k_l * (T_medium - T_amb)


def surface_temperature_pipe(T_amb, q_l, d_o, alpha_o):
    return T_amb + q_l / (math.pi * d_o * alpha_o)


# %% Main function (calculation according to VDI 2055)


def heat_loss_per_length_pipe(
    T_medium: float | int,
    T_ambient: float | int,
    inner_pipe_diameter: float,
    outer_insulation_diameters: list[float],
    inner_insulation_diameters: list[float],
    insulation_thermal_conductivities: list[float],
    eps_outer: float,
    location: str,
    orientation_pipe: str,
    average_air_velocity: float | int | None,  # assumed to always be horizontal
    height_pipe: float | int | None,
    alpha_inner: float = 1e4,
) -> float:
    if not outer_insulation_diameters or len(outer_insulation_diameters) != len(inner_insulation_diameters) or len(outer_insulation_diameters) != len(insulation_thermal_conductivities):
        raise ValueError("Insulation diameter and conductivity lists must have equal nonzero lengths.")
    if inner_pipe_diameter <= 0 or not (0 <= eps_outer <= 1) or alpha_inner <= 0:
        raise ValueError("Pipe diameter and alpha_inner must be positive; emissivity must be in [0, 1].")
    if location not in {"indoor", "outdoor"} or orientation_pipe not in {"horizontal", "vertical"}:
        raise ValueError("location must be indoor/outdoor and orientation_pipe horizontal/vertical.")
    if orientation_pipe == "vertical" and (height_pipe is None or height_pipe <= 0):
        raise ValueError("height_pipe must be positive for vertical pipes.")
    if any(k <= 0 for k in insulation_thermal_conductivities):
        raise ValueError("Insulation thermal conductivity must be positive.")
    if any(a <= 0 or b <= a for a,b in zip(inner_insulation_diameters,outer_insulation_diameters)):
        raise ValueError("Every insulation outer diameter must exceed its positive inner diameter.")
    if not math.isclose(inner_insulation_diameters[0], inner_pipe_diameter, rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError("First insulation inner diameter must match the pipe diameter in this model.")
    for previous, next_inner in zip(outer_insulation_diameters, inner_insulation_diameters[1:]):
        if not math.isclose(previous, next_inner, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError("Insulation layers must be contiguous.")
    d_o = outer_insulation_diameters[-1]
    T_o = T_ambient + 10  # Initial guess for the outer surface temperature of the pipe
    max_iterations = 10
    for iteration in range(max_iterations):
        alpha_conv = None
        T_m = (T_ambient + T_o) / 2
        lamb_air = lambda_air(T_m)
        kin_visc_air = kinematic_viscosity_air(T_m)

        if location == "indoor":
            if orientation_pipe == "vertical":
                L = height_pipe
                Gr = Grashof_number(T_ambient, T_o, L, kin_visc_air)
                Nu = Nu_vertical_pipe_free(Gr, L, d_o)
            elif orientation_pipe == "horizontal":
                L = 0.5 * math.pi * d_o
                Gr = Grashof_number(T_ambient, T_o, L, kin_visc_air)
                Nu = Nu_horizontal_pipe_free(Gr)

        elif location == "outdoor":
            if orientation_pipe == "vertical":
                L = height_pipe
                Gr = Grashof_number(T_ambient, T_o, L, kin_visc_air)
                Nu_free = Nu_vertical_pipe_free(Gr, L, d_o)
                alpha_conv_free = alpha_convective(Nu_free, lamb_air, L)
                if average_air_velocity is not None and average_air_velocity > 0:
                    L_forced = 0.5 * math.pi * d_o
                    Re = Reynolds_number(average_air_velocity, kin_visc_air, L_forced)
                    Nu_forced = Nu_forced_pipe(Re)
                    alpha_conv_forced = alpha_convective(Nu_forced, lamb_air, L_forced)
                    alpha_conv = max(alpha_conv_free, alpha_conv_forced)
                else:
                    alpha_conv = alpha_conv_free

            elif orientation_pipe == "horizontal":
                L = 0.5 * math.pi * d_o
                Gr = Grashof_number(T_ambient, T_o, L, kin_visc_air)
                Nu = Nu_horizontal_pipe_free(Gr)

        if alpha_conv is None:
            alpha_conv = alpha_convective(Nu, lamb_air, L)
        alpha_rad = alpha_radiation(eps_outer, T_o, T_ambient)
        alpha_o_total = alpha_conv + alpha_rad

        q_l = heat_loss_per_length_pipe_(
            T_medium,
            T_ambient,
            inner_pipe_diameter,
            outer_insulation_diameters,
            inner_insulation_diameters,
            insulation_thermal_conductivities,
            alpha_inner,
            alpha_o_total,
        )
        T_o_new = surface_temperature_pipe(T_ambient, q_l, d_o, alpha_o_total)
        if abs(T_o_new - T_o) < 1:
            break
        else:
            T_o = T_o_new

        if iteration == max_iterations - 1:
            print(f"The calculation was terminated after the maximum number of iteration steps ({max_iterations}).")

    return q_l


# %% Economic assessment, only CAPEX (calculation according to VDI 4610 - Blatt 3)

# The costs for insulation consist of: Materials, Installation, Planning,
# Construction supervision, Site setup, Scaffolding


def capex_pipe_insulation(  # first implementation is for one insulation layer only, support for multiple can be extend easily
    base_costs_per_m2: float | int,
    variable_costs_insulation_material_per_m3: float | int,
    outer_insulation_diameters: list[float],
    inner_insulation_diameters: list[float],
) -> float:
    if len(outer_insulation_diameters) != 1 or len(inner_insulation_diameters) != 1:
        raise NotImplementedError("Pipe CAPEX model supports exactly one insulation layer.")
    if base_costs_per_m2 < 0 or variable_costs_insulation_material_per_m3 < 0:
        raise ValueError("Costs cannot be negative.")
    if inner_insulation_diameters[0] <= 0 or outer_insulation_diameters[0] <= inner_insulation_diameters[0]:
        raise ValueError("Insulation diameters must be positive and increasing.")
    c_0 = base_costs_per_m2
    c_1 = variable_costs_insulation_material_per_m3
    s_D = (outer_insulation_diameters[0] - inner_insulation_diameters[0]) / 2
    d_a = outer_insulation_diameters[0]
    c_A = c_0 + c_1 * s_D  # costs in €/m^2
    return c_A * math.pi * d_a  # costs in €/m



# %%
import numpy as np

# Substance data for dry air


def lambda_air(T):
    T = np.asarray(T)

    if not np.all((-170 < T) & (T < 1000)):
        raise ValueError("Temperature out of range for dry air properties.")

    return 0.0243 + 7.8421 * 1e-5 * T - 2.0755 * 1e-8 * T**2


def kinematic_viscosity_air(T):
    T = np.asarray(T)

    if not np.all((-50 < T) & (T < 100)):
        raise ValueError("Temperature out of range for dry air properties.")

    T_K = T + 273.15  # Convert to Kelvin
    return 4.2113 * 1e-9 * T_K**2.5 / (112 + T_K)


#  Dimensionless quantities for convective heat transfer


def alpha_convective(Nu, lamb, L):
    return Nu * lamb / L


def Grashof_number(T_amb, T_o, L, v):
    delta_T = abs(T_o - T_amb)  # absolute value of the temperature difference between surface and ambient air or medium
    T_avg = (T_amb + T_o) / 2
    return (9.81 * delta_T * L**3) / (v**2 * (T_avg + 273.15))


def Reynolds_number(w, v, L):
    return (w * L) / v


# Nusselt number cube (outer heat transfer, free convection)
# Equations for the Nusselt number according to [VDI-Wärmeatlas], medium: dry air; temperature range
# (–50…100) °C; mean Prandtl number: 0,709; mean specific heat capacity of air 1007 J/(kg ∙ K)


# Vertical wall
def Nu_vertical_wall_free(Gr):
    if Gr > 0.14 and Gr < 1.4 * 1e12:
        return (0.825 + 0.3063 * Gr ** (1 / 6)) ** 2
    else:
        raise ValueError("Grashof number out of range for this formula.")


# Horizontal wall (heat loss on the top or cooling on the bottom)
def Nu_horizontal_wall_free_top(Gr):
    if Gr > 2.4 * 1e5:  # turbulent
        return 0.0988 * Gr ** (1 / 3)
    else:  # laminar
        return 0.5963 * Gr ** (1 / 5)


# Horizontal wall (heat loss on the bottom or cooling on the top)
def Nu_horizontal_wall_free_bottom(Gr):
    if Gr > 4 * 1e3 and Gr < 4 * 1e10:
        return 0.453 * Gr ** (1 / 5)
    else:
        raise ValueError("Grashof number out of range for this formula.")


# Contact with the soil
def heat_loss_contact_with_soil(T_medium, A, s_concrete, lamb_concrete, s_ins, lamb_ins):
    pass  # only defined for cylindrical containers
    # neglect ground losses for now, as adding additional insulation is not easily feasible


#  Heat radiation


def alpha_radiation(eps_1, T_o, T_amb):
    C_12 = eps_1 * 5.67 * 1e-8
    # Finite limiting value when the surface equals ambient temperature.
    return np.where(
        np.abs(np.asarray(T_o) - T_amb) < 1e-12,
        4 * C_12 * (T_amb + 273.15) ** 3,
        C_12 * ((np.asarray(T_o) + 273.15) ** 4 - (T_amb + 273.15) ** 4)
        / np.where(np.abs(np.asarray(T_o) - T_amb) < 1e-12, 1, np.asarray(T_o) - T_amb),
    )


# Calculations Thermal resistance and heat loss of a wall
# According to VDI 2055: The thermal resistance of the wall and the cladding is neglected.
# Assumption: The inner wall temperature equals the temperature of the inside medium.


def heat_loss_per_m2_wall(T_medium, T_amb, s_insu, lambda_insu, alpha_o):
    R_A_ins = sum(s / lamb for s, lamb in zip(s_insu, lambda_insu))
    alpha_i = 100000  # for assumption testing purposes
    k = 1 / (R_A_ins + 1 / alpha_o + 1 / alpha_i)
    return k * (T_medium - T_amb)


def surface_temperature_wall(T_amb, q, alpha_o):
    return T_amb + q / alpha_o


# %% Main function (calculation according to VDI 2055)


def heat_loss_cube(
    T_medium: float | int,  # assumed to be constant in the process
    T_ambient: float | int,
    contact_with_soil: bool,
    length: float | int,
    width: float | int,
    height: float | int,
    insulation_thicknesses: list[float],
    insulation_thermal_conductivities: list[float],
    eps_outer: float,
) -> float:
    if min(length, width, height) <= 0:
        raise ValueError("Process dimensions must be positive.")
    if len(insulation_thicknesses) != len(insulation_thermal_conductivities) or not insulation_thicknesses:
        raise ValueError("Insulation thicknesses and conductivities must have equal nonzero lengths.")
    if any(s <= 0 for s in insulation_thicknesses) or any(k <= 0 for k in insulation_thermal_conductivities):
        raise ValueError("Insulation thicknesses and conductivities must be positive.")
    if not 0 <= eps_outer <= 1:
        raise ValueError("Emissivity must be in [0, 1].")
    L_top_bottom = length * width / (2 * (length + width))

    # 1: sides, 2: top, 3: bottom
    T_o = np.full(3, T_ambient + 10)  # Initial guess for the outer surface temperature of the pipe
    continue_calc = [True] * 3
    max_iterations = 10
    for iteration in range(max_iterations):
        T_m = (T_ambient + T_o) / 2
        lamb_air = lambda_air(T_m)
        kin_visc_air = kinematic_viscosity_air(T_m)
        alpha_rad = alpha_radiation(eps_outer, T_o, T_ambient)

        # 1: sides
        if continue_calc[0]:
            Gr_sides = Grashof_number(T_ambient, T_o[0], height, kin_visc_air[0])
            Nu_sides = Nu_vertical_wall_free(Gr_sides)
            alpha_conv_sides = alpha_convective(Nu_sides, lamb_air[0], height)
            alpha_o_total_sides = alpha_conv_sides + alpha_rad[0]
            q_sides = heat_loss_per_m2_wall(
                T_medium, T_ambient, insulation_thicknesses, insulation_thermal_conductivities, alpha_o_total_sides
            )
            T_o_new_sides = surface_temperature_wall(T_ambient, q_sides, alpha_o_total_sides)
            if abs(T_o_new_sides - T_o[0]) < 1:
                continue_calc[0] = False
            else:
                T_o[0] = T_o_new_sides

        # 2: top
        if continue_calc[1]:
            Gr_top = Grashof_number(T_ambient, T_o[1], L_top_bottom, kin_visc_air[1])
            if T_medium > T_ambient:
                Nu_top = Nu_horizontal_wall_free_top(Gr_top)
            else:
                Nu_top = Nu_horizontal_wall_free_bottom(Gr_top)
            alpha_conv_top = alpha_convective(Nu_top, lamb_air[1], L_top_bottom)
            alpha_o_total_top = alpha_conv_top + alpha_rad[1]
            q_top = heat_loss_per_m2_wall(
                T_medium, T_ambient, insulation_thicknesses, insulation_thermal_conductivities, alpha_o_total_top
            )
            T_o_new_top = surface_temperature_wall(T_ambient, q_top, alpha_o_total_top)
            if abs(T_o_new_top - T_o[1]) < 1:
                continue_calc[1] = False
            else:
                T_o[1] = T_o_new_top

        # 3: bottom
        if continue_calc[2]:
            if not contact_with_soil:
                Gr_bottom = Grashof_number(T_ambient, T_o[2], L_top_bottom, kin_visc_air[2])
                if T_medium > T_ambient:
                    Nu_bottom = Nu_horizontal_wall_free_bottom(Gr_bottom)
                else:
                    Nu_bottom = Nu_horizontal_wall_free_top(Gr_bottom)
                alpha_conv_bottom = alpha_convective(Nu_bottom, lamb_air[2], L_top_bottom)
                alpha_o_total_bottom = alpha_conv_bottom + alpha_rad[2]
                q_bottom = heat_loss_per_m2_wall(
                    T_medium, T_ambient, insulation_thicknesses, insulation_thermal_conductivities, alpha_o_total_bottom
                )
                T_o_new_bottom = surface_temperature_wall(T_ambient, q_bottom, alpha_o_total_bottom)
                if abs(T_o_new_bottom - T_o[2]) < 1:
                    continue_calc[2] = False
                else:
                    T_o[2] = T_o_new_bottom
            else:
                q_bottom = 0
                continue_calc[2] = False

        if not any(continue_calc):
            break

        if iteration == max_iterations - 1:
            print(f"The calculation was terminated after the maximum number of iteration steps ({max_iterations}).")

    return q_sides * 2 * height * (length + width) + (q_top + q_bottom) * length * width


def heat_loss_per_m2_cylinder():
    pass


# %% Economic assessment, only CAPEX (calculation according to VDI 4610 - Blatt 3)

# The costs for insulation consist of: Materials, Installation, Planning,
# Construction supervision, Site setup, Scaffolding


def capex_process_insulation(  # first implementation is for one insulation layer only, support for multiple can be extend easily
    base_costs_per_m2: float | int,
    variable_costs_insulation_material_per_m3: float | int,
    basic_shape: str,  # currently, only cubes are supported
    contact_with_soil: bool,
    length: float | int,
    width: float | int,
    height: float | int,
    insulation_thicknesses: list[float],
) -> float:
    if base_costs_per_m2 < 0 or variable_costs_insulation_material_per_m3 < 0:
        raise ValueError("Costs cannot be negative.")
    if min(length, width, height) <= 0 or any(s <= 0 for s in insulation_thicknesses):
        raise ValueError("Dimensions and insulation thickness must be positive.")
    if len(insulation_thicknesses) != 1:
        raise NotImplementedError("CAPEX calculation currently supports exactly one insulation layer.")

    if basic_shape == "cube":
        c_0 = base_costs_per_m2
        c_1 = variable_costs_insulation_material_per_m3
        s_D = insulation_thicknesses[0]

        A_surface_bottom = length * width if not contact_with_soil else 0
        A_surface = 2 * height * (length + width) + length * width + A_surface_bottom

        length_outer = length + 2 * s_D
        width_outer = width + 2 * s_D
        height_outer = height + (s_D if contact_with_soil else 2 * s_D)

        V_inner = length * width * height
        V_outer = length_outer * width_outer * height_outer
        V_insulation = V_outer - V_inner

        return c_0 * A_surface + c_1 * V_insulation  # costs in €
    else:
        raise NotImplementedError("Currently, cube is the only supported shape.")



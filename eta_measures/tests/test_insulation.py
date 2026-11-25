import copy
import json
from pathlib import Path

import pytest

from eta_measures.model import ThermalInsulation
from eta_measures.effects.calculation.insulation import evaluate_insulation
from eta_measures.effects.calculation.insulation_pipe import capex_pipe_insulation, heat_loss_per_length_pipe
from eta_measures.effects.calculation.insulation_process import capex_process_insulation, heat_loss_cube

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples' / 'insulation_parameters.json'


@pytest.fixture
def cases():
    return json.loads(EXAMPLES.read_text(encoding='utf-8'))['cases']


def test_metadata_class_connects_to_calculation(cases):
    result = ThermalInsulation().evaluate(cases[0])
    assert result['heat_saving_w'] > 0
    assert result['investment_cost_eur'] > 0


def test_pipe_heat_loss_reduces_with_more_insulation(cases):
    result = evaluate_insulation(cases[0])
    assert result['heat_loss_before_w'] > result['heat_loss_after_w'] > 0
    assert result['heat_saving_w'] == pytest.approx(562.8394043, rel=1e-5)


def test_process_heat_loss_reduces_with_more_insulation(cases):
    result = evaluate_insulation(cases[1])
    assert result['heat_loss_before_w'] > result['heat_loss_after_w'] > 0
    assert result['heat_saving_w'] == pytest.approx(1826.156618, rel=1e-5)


def test_annual_economics_units(cases):
    result = evaluate_insulation(cases[0])
    assert result['purchased_energy_saving_kwh_per_year'] == pytest.approx(result['heat_saving_w'] * 6000 / 900)
    assert result['annual_energy_cost_saving_eur'] == pytest.approx(result['purchased_energy_saving_kwh_per_year'] * .2)


def test_pipe_capex_is_per_meter(cases):
    sample = cases[0]
    per_meter = capex_pipe_insulation(**sample['cost_parameters'],
        outer_insulation_diameters=sample['improved']['outer_insulation_diameters'],
        inner_insulation_diameters=sample['improved']['inner_insulation_diameters'])
    assert evaluate_insulation(sample)['investment_cost_eur'] == pytest.approx(20 * per_meter)


def test_pipe_invalid_layer_lengths(cases):
    bad = copy.deepcopy(cases[0]['baseline'])
    bad['inner_insulation_diameters'] = []
    with pytest.raises(ValueError):
        heat_loss_per_length_pipe(**bad)


def test_process_invalid_dimension(cases):
    bad = copy.deepcopy(cases[1]['baseline'])
    bad['length'] = 0
    with pytest.raises(ValueError):
        heat_loss_cube(**bad)


def test_pipe_capex_unsupported_two_layers(cases):
    with pytest.raises(NotImplementedError):
        capex_pipe_insulation(10, 20, [0.08, 0.1], [0.06, 0.08])


def test_process_capex_unsupported_geometry(cases):
    bad = copy.deepcopy(cases[1])
    bad['cost_parameters']['basic_shape'] = 'cylinder'
    with pytest.raises(NotImplementedError):
        evaluate_insulation(bad)


def test_unknown_type_raises(cases):
    bad = copy.deepcopy(cases[0])
    bad['type'] = 'unknown'
    with pytest.raises(ValueError):
        evaluate_insulation(bad)


def test_invalid_efficiency(cases):
    bad = copy.deepcopy(cases[1])
    bad['operating']['heat_source_efficiency'] = 0
    with pytest.raises(ValueError):
        evaluate_insulation(bad)


def test_no_operating_parameters(cases):
    sample = copy.deepcopy(cases[0])
    del sample['operating']
    result = evaluate_insulation(sample)
    assert 'annual_energy_cost_saving_eur' not in result


def test_pipe_multi_layer_heat_loss_finite(cases):
    args = copy.deepcopy(cases[0]['improved'])
    args['inner_insulation_diameters'] = [0.06, 0.10]
    args['outer_insulation_diameters'] = [0.10, 0.16]
    args['insulation_thermal_conductivities'] = [0.04, 0.04]
    assert heat_loss_per_length_pipe(**args) > 0


def test_rejects_changing_process_conditions(cases):
    bad = copy.deepcopy(cases[1])
    bad['improved']['T_medium'] = 40
    with pytest.raises(ValueError, match='T_medium'):
        evaluate_insulation(bad)


def test_rejects_changing_pipe_conditions(cases):
    bad = copy.deepcopy(cases[0])
    bad['improved']['T_ambient'] = 30
    with pytest.raises(ValueError, match='T_ambient'):
        evaluate_insulation(bad)

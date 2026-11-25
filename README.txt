Insulation measure
==================

Changes made so far:

* In ``eta_measures/model.py``, added the ``ThermalInsulation.evaluate()``
  method so the insulation calculations can be called directly from the use
  case.
* Added ``eta_measures/effects/calculation/insulation.py`` as a common entry
  point for the pipe and process insulation calculations. It returns the heat
  loss before and after insulation, the thermal saving and the investment cost.
* Modified ``insulation_pipe.py`` and ``insulation_process.py`` in the same
  directory to take parameters as inputs instead of depending on a fixed JSON
  file. The existing heat loss and cost calculations were reused.
* Added example parameters in ``eta_measures/examples/insulation_parameters.json``
  and tests in ``eta_measures/tests/test_insulation.py``. The 15 insulation
  tests passed during the initial implementation.
* Added ``use_case_repository_for_ses/insulation_integration.py`` to connect the
  results from ETA Measures to ETA Components. The thermal saving is converted
  to an input energy reduction using the conversion efficiency of the asset.
  The reduction is limited by the demand at each time step.
* Added ``DemandImpact``, ``MeasureCandidate`` and ``SelectableMeasure`` in
  the integration file. Each measure gets its own binary investment variable
  and its calculated investment cost is included in the objective.
* Added ``insulation_integration_demo.py`` and
  ``test/test_insulation_integration.py`` in the use-case repository to test the
  integration. The seven integration tests passed before the multi-asset test.
* Changed ``use_case_repository_for_ses/joint_system.py`` to read the assets
  and measures from the config file. The insulation saving and investment cost
  are no longer given as fixed values in this file.
* Tested the model with two furnaces and two steam pipes. HiGHS solved the model
  with four binary investment variables and selected all four measures with the
  current example inputs.

The pipe losses are currently represented as equivalent electrical loads for
this test. The actual steam network integration still needs to be done. The
interaction between measures is also left for later. The new furnace calculation
has not yet been matched to the original hard-coded saving and investment cost.
The current data are for testing, not actual plant measurements. No changes
were made to the ETA Components library itself.

Changing the config
-------------------

All four input files are in ``use_case_repository_for_ses/data/``.

* ``config.yaml``: Add or remove assets under ``assets`` and define the
  corresponding insulation measures under ``measures``. Each measure needs a
  unique ID and a ``target_asset`` matching one of the assets. Use
  ``case.type: process`` for furnace/enclosure insulation and ``case.type: pipe``
  for pipe insulation. Change the dimensions, temperatures, insulation
  thicknesses or diameters, thermal conductivities and cost parameters in the
  baseline and improved cases as needed. The planning horizon and solver
  settings can also be changed here. Currently only electrical assets are
  supported, and only one measure per asset is allowed.
* ``agg_periods.csv``: Change the demand profiles or add a column for each new
  asset as needed. The ``demand_column`` in the config must match the CSV column
  name. Demand is given in W. For different operating schedules, change the
  hourly demand profiles.
* ``agg_counts.csv``: Change the weights of the representative days if needed.
  These should match the periods in the demand file.
* ``scenario_two.csv``: Change the energy prices, emission factors and CO2
  prices for the planning years. The number of years must cover the horizon
  given in the config. Energy prices in this file are given per Wh.

Running the model
-----------------

The current setup uses the local ``eta_measures`` and ``eta-components``
repositories in the same parent directory as the use-case repository.
Python 3.12 is used through Poetry.

Run from the root of the use-case repository in Git Bash::

    PYTHONPATH=.. python -m poetry run python -m use_case_repository_for_ses.joint_system

The model prints the calculated saving, investment cost and selection result
for each measure, followed by the objective value. PYTHONPATH is currently
needed because the local ETA Measures editable installation still has a
packaging issue.

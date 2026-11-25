ETA Components
==============

ETA Components is a component library for the mathematical modeling of
industrial production sites.

It provides models for energy converters, energy networks, traders,
mock sources and sinks, and system orchestration — all built on a
**Linopy + xarray** backend (Linopy-only, no Pyomo fallback).


Overview
--------

The library includes:

* Energy converters (e.g. CHP, boilers, chillers, heat pumps, storages)
* Energy networks (Gas, Hydrogen, Electrical, HeatingFluid, CoolingFluid)
* Traders (SimpleBuyer, SimpleSeller)
* Mock sources and sinks (e.g. heating, cooling, electricity)
* System orchestration via ``BasicSystem``

Key features:

* On/off operating decisions
* Part-load efficiency modeling
* Objective-term registry (e.g. ``StaticCost``, ``Emissions``)
* Vectorized modeling via labelled dimensions
* Plotting utilities for networks
* Support for time, typical periods, and stochastic samples


Quick Links
-----------

.. toctree::
   :maxdepth: 2
   :caption: User Documentation

   quickstart_linopy
   indexing_and_parameters
   solver_options
   architecture_overview


API Reference
-------------

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/modules


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

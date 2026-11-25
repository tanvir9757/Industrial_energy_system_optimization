import pytest

from eta_components.milp_component_library.systems import BasicSystem


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", default=False, help="Also run slow tests")


def pytest_runtest_setup(item):
    """Skip tests if they are marked as slow and --slow is not given"""
    if "slow" in item.keywords and not item.config.getoption("--slow"):
        pytest.skip("need --slow option to run this test")


@pytest.fixture
def sl_uc_fw_1_1_1() -> BasicSystem:
    return BasicSystem(1, 1, 1)


@pytest.fixture
def sl_uc_fw_1_1_2() -> BasicSystem:
    return BasicSystem(1, 1, 2)


@pytest.fixture
def sl_uc_fw_1_1_4() -> BasicSystem:
    return BasicSystem(1, 1, 4)

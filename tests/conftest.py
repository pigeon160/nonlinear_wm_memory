"""Pytest configuration allowing contract tests to run against either 'naive' or 'custom' solver."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.baseline_naive import NaiveLinearWindowManager
from src.hardware import HardwareSimulator
from src.interfaces import BaseWindowManager
from src.solver_template import MyNonlinearMemoryManager


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--solver",
        action="store",
        default="naive",
        choices=["naive", "custom"],
        help="Memory manager solver to test: 'naive' (default) or 'custom'.",
    )


@pytest.fixture
def solver_name(request: pytest.FixtureRequest) -> str:
    return str(request.config.getoption("--solver"))


@pytest.fixture
def manager_factory(solver_name: str) -> Callable[[HardwareSimulator, int], BaseWindowManager]:
    def _factory(hw: HardwareSimulator, window_size: int) -> BaseWindowManager:
        if solver_name == "naive":
            return NaiveLinearWindowManager(hw=hw, window_size=window_size)
        return MyNonlinearMemoryManager(hw=hw, window_size=window_size)

    return _factory

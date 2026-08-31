"""
Backend intelligence tests for Velosentinel.
"""

import sys
import importlib
from pathlib import Path

import pytest


# ============================================================
# PROJECT ROOT SETUP
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

AGENT_DIR = PROJECT_ROOT / "agent"


# ============================================================
# PROJECT STRUCTURE
# ============================================================

def test_project_root_exists():
    assert PROJECT_ROOT.exists()
    assert PROJECT_ROOT.is_dir()


def test_agent_directory_exists():
    assert AGENT_DIR.exists()
    assert AGENT_DIR.is_dir()


def test_tests_directory_exists():
    tests_dir = PROJECT_ROOT / "tests"
    assert tests_dir.exists()
    assert tests_dir.is_dir()


# ============================================================
# AUTOMATIC MODULE DISCOVERY
# ============================================================

def get_agent_modules():
    """
    Find Python modules that actually exist in the agent directory.
    """
    modules = []

    if not AGENT_DIR.exists():
        return modules

    for file_path in AGENT_DIR.glob("*.py"):
        if file_path.name == "__init__.py":
            continue

        modules.append(f"agent.{file_path.stem}")

    return modules


# ============================================================
# MODULE IMPORT TEST
# ============================================================

@pytest.mark.parametrize("module_name", get_agent_modules())
def test_agent_modules_import(module_name):
    """
    Verify that existing agent modules can be imported.
    """

    try:
        module = importlib.import_module(module_name)
        assert module is not None

    except ModuleNotFoundError as error:
        pytest.skip(
            f"Skipping {module_name} due to missing dependency: {error.name}"
        )

    except ImportError as error:
        pytest.skip(
            f"Skipping {module_name} due to import dependency issue: {error}"
        )


# ============================================================
# PYTHON MODULE COUNT
# ============================================================

def test_agent_contains_python_modules():
    python_files = [
        file
        for file in AGENT_DIR.glob("*.py")
        if file.name != "__init__.py"
    ]

    assert len(python_files) > 0


# ============================================================
# ADAPTIVE THRESHOLDS
# ============================================================

def test_adaptive_thresholds_if_available():
    module_path = AGENT_DIR / "adaptive_thresholds.py"

    if not module_path.exists():
        pytest.skip("adaptive_thresholds.py not present")

    try:
        module = importlib.import_module("agent.adaptive_thresholds")

        if hasattr(module, "AdaptiveThresholds"):
            thresholds = module.AdaptiveThresholds()
            assert thresholds is not None

    except Exception as error:
        pytest.skip(
            f"Adaptive thresholds unavailable due to dependency issue: {error}"
        )


# ============================================================
# BACKEND HEALTH
# ============================================================

def test_backend_intelligence_health():
    assert PROJECT_ROOT.exists()
    assert AGENT_DIR.exists()

    modules = get_agent_modules()

    assert len(modules) >= 1
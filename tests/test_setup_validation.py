"""
Validation tests to ensure the testing infrastructure is properly set up.

These tests verify that:
1. All testing dependencies are available
2. Pytest configuration is working
3. Coverage reporting is functional
4. Fixtures are accessible
5. The main module can be imported
"""

import pytest
import sys
import importlib
from pathlib import Path


def test_pytest_is_available():
    """Verify pytest is installed and available."""
    assert pytest is not None
    assert hasattr(pytest, 'main')


def test_coverage_is_available():
    """Verify pytest-cov is installed and available."""
    try:
        import pytest_cov
        assert pytest_cov is not None
    except ImportError:
        pytest.fail("pytest-cov is not available")


def test_mock_is_available():
    """Verify pytest-mock is installed and available."""
    try:
        import pytest_mock
        assert pytest_mock is not None
    except ImportError:
        pytest.fail("pytest-mock is not available")


def test_main_dependencies_available():
    """Verify all main project dependencies are available."""
    required_modules = ['numpy', 'pandas', 'PIL', 'shapely']
    
    for module_name in required_modules:
        try:
            importlib.import_module(module_name)
        except ImportError:
            pytest.fail(f"Required dependency '{module_name}' is not available")


def test_main_module_import():
    """Verify the main tile_yolo module can be imported."""
    # Add the project root to the Python path if not already there
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    try:
        import tile_yolo
        assert hasattr(tile_yolo, 'tiler')
        assert hasattr(tile_yolo, 'splitter')
        assert callable(tile_yolo.tiler)
        assert callable(tile_yolo.splitter)
    except (ImportError, OSError) as e:
        # Handle cases where system dependencies (like GEOS for Shapely) are not available
        # This is common in CI/testing environments
        if "geos_c" in str(e) or "shapely" in str(e).lower():
            pytest.skip(f"Skipping main module import due to missing system dependencies: {e}")
        else:
            pytest.fail(f"Could not import main module: {e}")


def test_project_structure():
    """Verify the expected project structure exists."""
    project_root = Path(__file__).parent.parent
    
    # Check for essential files
    essential_files = [
        'pyproject.toml',
        'tile_yolo.py',
        'README.md',
        'tests/__init__.py',
        'tests/conftest.py'
    ]
    
    for file_path in essential_files:
        full_path = project_root / file_path
        assert full_path.exists(), f"Essential file missing: {file_path}"


def test_test_directories_exist():
    """Verify test directory structure is correct."""
    test_root = Path(__file__).parent
    
    expected_dirs = [
        'unit',
        'integration'
    ]
    
    for dir_name in expected_dirs:
        dir_path = test_root / dir_name
        assert dir_path.exists(), f"Test directory missing: {dir_name}"
        assert (dir_path / '__init__.py').exists(), f"Missing __init__.py in {dir_name}"


@pytest.mark.unit
def test_unit_marker():
    """Test that unit test marker works."""
    assert True


@pytest.mark.integration
def test_integration_marker():
    """Test that integration test marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow test marker works."""
    assert True


def test_fixtures_available(temp_dir, sample_image_data, mock_args):
    """Test that common fixtures from conftest.py are available."""
    # Test temp_dir fixture
    assert temp_dir is not None
    assert Path(temp_dir).exists()
    
    # Test sample_image_data fixture
    assert sample_image_data is not None
    assert sample_image_data.shape == (416, 416, 3)
    
    # Test mock_args fixture
    assert mock_args is not None
    assert hasattr(mock_args, 'source')
    assert hasattr(mock_args, 'target')
    assert hasattr(mock_args, 'size')


class TestExampleTestClass:
    """Example test class to verify pytest class discovery works."""
    
    def test_class_method(self):
        """Test that class-based tests work."""
        assert True
        
    def test_another_class_method(self):
        """Another test method to verify multiple methods work."""
        assert 1 + 1 == 2
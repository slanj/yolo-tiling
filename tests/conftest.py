"""Shared pytest fixtures for the YOLO tiling tool test suite."""

import pytest
import tempfile
import os
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock
import numpy as np
from PIL import Image
import pandas as pd


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_image_data():
    """Generate sample image data for testing."""
    # Create a simple 416x416 RGB image
    image_array = np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8)
    return image_array


@pytest.fixture
def sample_image(temp_dir, sample_image_data):
    """Create a sample image file for testing."""
    image_path = os.path.join(temp_dir, "test_image.JPG")
    image = Image.fromarray(sample_image_data)
    image.save(image_path)
    yield image_path


@pytest.fixture
def sample_labels_data():
    """Generate sample YOLO label data."""
    return pd.DataFrame({
        'class': [0, 1, 0],
        'x1': [0.5, 0.3, 0.7],
        'y1': [0.5, 0.4, 0.6],
        'w': [0.2, 0.15, 0.25],
        'h': [0.3, 0.2, 0.35]
    })


@pytest.fixture
def sample_labels_file(temp_dir, sample_labels_data):
    """Create a sample labels file for testing."""
    labels_path = os.path.join(temp_dir, "test_image.txt")
    sample_labels_data.to_csv(labels_path, sep=' ', index=False, header=False, float_format='%.6f')
    yield labels_path


@pytest.fixture
def sample_dataset_structure(temp_dir, sample_image, sample_labels_file):
    """Create a complete sample dataset structure."""
    # Create classes.names file
    classes_path = os.path.join(temp_dir, "classes.names")
    with open(classes_path, 'w') as f:
        f.write("person\ncar\nbike\n")
    
    dataset_info = {
        'source_dir': temp_dir,
        'image_path': sample_image,
        'labels_path': sample_labels_file,
        'classes_path': classes_path
    }
    yield dataset_info


@pytest.fixture
def mock_args():
    """Create mock command line arguments."""
    args = Mock()
    args.source = "./test_source/"
    args.target = "./test_target/"
    args.ext = ".JPG"
    args.falsefolder = None
    args.size = 416
    args.ratio = 0.8
    return args


@pytest.fixture
def mock_file_system(monkeypatch):
    """Mock file system operations for testing."""
    mock_glob = Mock()
    mock_os = Mock()
    mock_makedirs = Mock()
    mock_exists = Mock(return_value=True)
    mock_listdir = Mock(return_value=[])
    
    monkeypatch.setattr("glob.glob", mock_glob)
    monkeypatch.setattr("os.makedirs", mock_makedirs)
    monkeypatch.setattr("os.path.exists", mock_exists)
    monkeypatch.setattr("os.listdir", mock_listdir)
    
    return {
        'glob': mock_glob,
        'makedirs': mock_makedirs,
        'exists': mock_exists,
        'listdir': mock_listdir
    }


@pytest.fixture
def mock_image_operations():
    """Mock PIL Image operations for testing."""
    mock_image = Mock()
    mock_array = np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8)
    mock_image.return_value = mock_array
    
    mock_pil_image = Mock()
    mock_pil_image.open.return_value.size = (416, 416)
    mock_pil_image.fromarray.return_value = Mock()
    
    return {
        'np_array': mock_image,
        'pil_image': mock_pil_image
    }


@pytest.fixture
def empty_target_dir(temp_dir):
    """Create an empty target directory for testing."""
    target_dir = os.path.join(temp_dir, "target")
    os.makedirs(target_dir)
    yield target_dir


@pytest.fixture
def validation_test_data():
    """Provide data for validation tests."""
    return {
        'expected_slice_count': 4,  # For a 416x416 image with 208x208 tiles
        'expected_label_format': ['class', 'x1', 'y1', 'w', 'h'],
        'slice_size': 208
    }


@pytest.fixture(scope="session", autouse=True)
def configure_test_environment():
    """Configure the test environment for all tests."""
    # Set random seed for reproducible tests
    np.random.seed(42)
    
    # Configure pandas display options for consistent test output
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    
    yield
    
    # Cleanup after all tests
    pd.reset_option('display.max_columns')
    pd.reset_option('display.width')
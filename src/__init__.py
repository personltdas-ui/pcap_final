# Network Intrusion Detection System (NIDS)
# ==========================================
# Warning suppression - must be before other imports
import os
import warnings

# Suppress all sklearn internal deprecation warnings
os.environ['PYTHONWARNINGS'] = 'ignore::DeprecationWarning:sklearn'
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', module='sklearn.*')
warnings.filterwarnings('ignore', message='.*pairwise_distances_reduction.*')
warnings.filterwarnings('ignore', message='.*radius_neighbors.*')
warnings.filterwarnings('ignore', message='.*EuclideanRadiusNeighbors.*')
warnings.filterwarnings('ignore', message='.*_compute_and_reduce_distances_on_chunks.*')

__version__ = "1.0.0"
__author__ = "NIDS Development Team"

from .data_processing import NFStreamProcessor, DataLoader
from .feature_engineering import FeatureEngineer
from .models import (
    KMeansClusterer,
    DBSCANClusterer, 
    GMMClusterer,
    IsolationForestDetector,
    DeepAutoencoder,
    LSTMSequenceDetector,
    CNN1DClassifier,
    AttackClassifier
)
from .training import ModelTrainer
from .inference import InferencePipeline
from .visualization import Visualizer

__all__ = [
    'NFStreamProcessor',
    'DataLoader',
    'FeatureEngineer',
    'KMeansClusterer',
    'DBSCANClusterer',
    'GMMClusterer',
    'IsolationForestDetector',
    'DeepAutoencoder',
    'LSTMSequenceDetector',
    'CNN1DClassifier',
    'AttackClassifier',
    'ModelTrainer',
    'InferencePipeline',
    'Visualizer'
]

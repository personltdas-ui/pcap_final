"""
Model Training Pipeline Module
==============================
Comprehensive training pipeline for all ML/DL models with
cross-validation, early stopping, and model persistence.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime
import json

import numpy as np
import pandas as pd
import yaml
import joblib
from tqdm import tqdm

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    confusion_matrix, classification_report, roc_auc_score
)

from .models import (
    KMeansClusterer, DBSCANClusterer, GMMClusterer, IsolationForestDetector,
    DeepAutoencoder, LSTMSequenceDetector, CNN1DClassifier,
    AttackClassifier, ModelRegistry
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Unified training pipeline for all models.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the model trainer."""
        self.config = self._load_config(config_path)
        
        # Paths
        self.models_dir = Path("models")
        self.clustering_dir = self.models_dir / "clustering"
        self.dl_dir = self.models_dir / "deep_learning"
        
        # Create directories
        self.clustering_dir.mkdir(parents=True, exist_ok=True)
        self.dl_dir.mkdir(parents=True, exist_ok=True)
        
        # Model registry
        self.registry = ModelRegistry(str(self.models_dir))
        
        # Training config
        train_config = self.config.get('training', {})
        self.test_size = train_config.get('test_size', 0.2)
        self.val_size = train_config.get('validation_size', 0.1)
        self.random_state = train_config.get('random_state', 42)
        
        # Training history
        self.training_history: Dict = {}
        
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def prepare_data(
        self, 
        X: np.ndarray, 
        y: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Prepare data splits for training.
        
        Args:
            X: Feature matrix
            y: Labels (optional, for supervised learning)
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        if y is not None:
            # Supervised split
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
            )
            
            val_ratio = self.val_size / (1 - self.test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_ratio, random_state=self.random_state, stratify=y_temp
            )
            
            logger.info(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
            return X_train, X_val, X_test, y_train, y_val, y_test
        else:
            # Unsupervised split
            X_temp, X_test = train_test_split(X, test_size=self.test_size, random_state=self.random_state)
            
            val_ratio = self.val_size / (1 - self.test_size)
            X_train, X_val = train_test_split(X_temp, test_size=val_ratio, random_state=self.random_state)
            
            logger.info(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
            return X_train, X_val, X_test, None, None, None
    
    # =========================================================================
    # CLUSTERING MODEL TRAINING
    # =========================================================================
    
    def train_kmeans(self, X: np.ndarray) -> Dict:
        """
        Train K-Means clustering model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with model and metrics
        """
        logger.info("="*50)
        logger.info("Training K-Means Clustering")
        logger.info("="*50)
        
        model = KMeansClusterer(self.config)
        
        # Find optimal k
        model.find_optimal_k(X)
        
        # Fit model
        model.fit(X)
        
        # Calculate metrics with sampling for large datasets
        sample_size = min(10000, len(X))
        if len(X) > sample_size:
            # Use consistent random seed for reproducibility
            rng = np.random.RandomState(42)
            sample_indices = rng.choice(len(X), sample_size, replace=False)
            X_sample = X[sample_indices]
            labels_sample = model.labels[sample_indices]
        else:
            X_sample = X
            labels_sample = model.labels
        
        metrics = {
            'silhouette_score': silhouette_score(X_sample, labels_sample, sample_size=min(5000, len(X_sample))),
            'calinski_harabasz_score': calinski_harabasz_score(X_sample, labels_sample),
            'davies_bouldin_score': davies_bouldin_score(X_sample, labels_sample),
            'n_clusters': model.optimal_k,
            'inertia': model.model.inertia_,
            'n_samples': len(X),
            'use_minibatch': model.use_minibatch
        }
        
        logger.info(f"K-Means metrics: {metrics}")
        
        # Save model
        model_path = self.clustering_dir / "kmeans_model.joblib"
        model.save(model_path)
        
        # Register model
        self.registry.register_model(
            name="kmeans",
            model_type="clustering",
            path=str(model_path),
            metrics=metrics,
            metadata={'optimal_k': model.optimal_k}
        )
        
        self.training_history['kmeans'] = {
            'model': model,
            'metrics': metrics,
            'inertias': model.inertias,
            'silhouette_scores': model.silhouette_scores
        }
        
        return self.training_history['kmeans']
    
    def train_dbscan(self, X: np.ndarray) -> Dict:
        """
        Train DBSCAN clustering model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with model and metrics
        """
        logger.info("="*50)
        logger.info("Training DBSCAN Clustering")
        logger.info("="*50)
        
        model = DBSCANClusterer(self.config)
        
        # Find optimal epsilon
        model.find_optimal_eps(X)
        
        # Fit model
        model.fit(X)
        
        # Calculate metrics (only if more than 1 cluster found)
        metrics = {
            'n_clusters': model.n_clusters,
            'n_noise': model.n_noise,
            'noise_ratio': model.n_noise / len(X),
            'optimal_eps': model.optimal_eps
        }
        
        if model.n_clusters > 1:
            # Filter out noise for metrics calculation
            mask = model.labels != -1
            if mask.sum() > model.n_clusters:
                metrics['silhouette_score'] = silhouette_score(
                    X[mask], model.labels[mask], sample_size=min(10000, mask.sum())
                )
        
        logger.info(f"DBSCAN metrics: {metrics}")
        
        # Save model
        model_path = self.clustering_dir / "dbscan_model.joblib"
        model.save(model_path)
        
        # Register model
        self.registry.register_model(
            name="dbscan",
            model_type="clustering",
            path=str(model_path),
            metrics=metrics,
            metadata={'optimal_eps': model.optimal_eps, 'min_samples': model.min_samples}
        )
        
        self.training_history['dbscan'] = {
            'model': model,
            'metrics': metrics
        }
        
        return self.training_history['dbscan']
    
    def train_gmm(self, X: np.ndarray) -> Dict:
        """
        Train Gaussian Mixture Model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with model and metrics
        """
        logger.info("="*50)
        logger.info("Training Gaussian Mixture Model")
        logger.info("="*50)
        
        model = GMMClusterer(self.config)
        
        # Find optimal n_components
        model.find_optimal_n(X)
        
        # Fit model
        model.fit(X)
        
        # Calculate metrics with sampling for large datasets
        sample_size = min(10000, len(X))
        if len(X) > sample_size:
            sample_indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X[sample_indices]
            labels_sample = model.labels[sample_indices]
        else:
            X_sample = X
            labels_sample = model.labels
        
        # Handle potential inf values in BIC/AIC
        valid_bic = [s for s in model.bic_scores if s != float('inf')]
        valid_aic = [s for s in model.aic_scores if s != float('inf')]
        
        metrics = {
            'silhouette_score': silhouette_score(X_sample, labels_sample, sample_size=min(5000, len(X_sample))),
            'calinski_harabasz_score': calinski_harabasz_score(X_sample, labels_sample),
            'n_components': model.optimal_n,
            'bic': min(valid_bic) if valid_bic else float('inf'),
            'aic': min(valid_aic) if valid_aic else float('inf'),
            'n_samples': len(X)
        }
        
        logger.info(f"GMM metrics: {metrics}")
        
        # Save model
        model_path = self.clustering_dir / "gmm_model.joblib"
        model.save(model_path)
        
        # Register model
        self.registry.register_model(
            name="gmm",
            model_type="clustering",
            path=str(model_path),
            metrics=metrics,
            metadata={'optimal_n': model.optimal_n}
        )
        
        self.training_history['gmm'] = {
            'model': model,
            'metrics': metrics,
            'bic_scores': model.bic_scores,
            'aic_scores': model.aic_scores
        }
        
        return self.training_history['gmm']
    
    def train_isolation_forest(self, X: np.ndarray) -> Dict:
        """
        Train Isolation Forest for anomaly detection.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with model and metrics
        """
        logger.info("="*50)
        logger.info("Training Isolation Forest")
        logger.info("="*50)
        
        model = IsolationForestDetector(self.config)
        model.fit(X)
        
        # Calculate metrics
        n_anomalies = (model.labels == -1).sum()
        metrics = {
            'n_anomalies': int(n_anomalies),
            'anomaly_ratio': n_anomalies / len(X),
            'contamination': model.contamination,
            'mean_score': float(model.scores.mean()),
            'score_std': float(model.scores.std())
        }
        
        logger.info(f"Isolation Forest metrics: {metrics}")
        
        # Save model
        model_path = self.clustering_dir / "isolation_forest_model.joblib"
        model.save(model_path)
        
        # Register model
        self.registry.register_model(
            name="isolation_forest",
            model_type="anomaly_detection",
            path=str(model_path),
            metrics=metrics
        )
        
        self.training_history['isolation_forest'] = {
            'model': model,
            'metrics': metrics,
            'scores': model.scores
        }
        
        return self.training_history['isolation_forest']
    
    # =========================================================================
    # DEEP LEARNING MODEL TRAINING
    # =========================================================================
    
    def train_autoencoder(self, X: np.ndarray) -> Dict:
        """
        Train Deep Autoencoder for anomaly detection.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with model and metrics
        """
        logger.info("="*50)
        logger.info("Training Deep Autoencoder")
        logger.info("="*50)
        
        X_train, X_val, X_test, _, _, _ = self.prepare_data(X)
        
        model = DeepAutoencoder(self.config)
        model.build(X_train.shape[1])
        model.fit(X_train, validation_split=0.1)
        
        # Evaluate on test set
        test_predictions = model.predict(X_test)
        reconstruction_errors = model.get_reconstruction_error(X_test)
        
        n_anomalies = (test_predictions == -1).sum()
        metrics = {
            'threshold': model.threshold,
            'test_anomaly_ratio': n_anomalies / len(X_test),
            'mean_reconstruction_error': float(reconstruction_errors.mean()),
            'max_reconstruction_error': float(reconstruction_errors.max()),
            'final_train_loss': float(model.history.history['loss'][-1]),
            'final_val_loss': float(model.history.history['val_loss'][-1])
        }
        
        logger.info(f"Autoencoder metrics: {metrics}")
        
        # Save model
        model_path = self.dl_dir / "autoencoder"
        model.save(model_path)
        
        # Register model
        self.registry.register_model(
            name="autoencoder",
            model_type="deep_learning",
            path=str(model_path),
            metrics=metrics,
            metadata={'encoding_dims': model.encoding_dims}
        )
        
        self.training_history['autoencoder'] = {
            'model': model,
            'metrics': metrics,
            'history': model.history.history,
            'reconstruction_errors': reconstruction_errors
        }
        
        return self.training_history['autoencoder']
    
    def train_lstm(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Train LSTM for sequential pattern detection.
        
        Args:
            X: Feature matrix
            y: Labels
            
        Returns:
            Dictionary with model and metrics
        """
        logger.info("="*50)
        logger.info("Training LSTM Sequence Detector")
        logger.info("="*50)
        
        X_train, X_val, X_test, y_train, y_val, y_test = self.prepare_data(X, y)
        
        model = LSTMSequenceDetector(self.config)
        model.fit(X_train, y_train)
        
        # Evaluate on test set (accounting for sequence creation)
        X_test_seq, y_test_seq = model.create_sequences(X_test, y_test)
        predictions = model.predict(X_test)
        
        # Align predictions with labels
        y_test_aligned = y_test_seq[:len(predictions)]
        
        metrics = {
            'accuracy': accuracy_score(y_test_aligned, predictions),
            'precision_macro': precision_score(y_test_aligned, predictions, average='macro', zero_division=0),
            'recall_macro': recall_score(y_test_aligned, predictions, average='macro', zero_division=0),
            'f1_macro': f1_score(y_test_aligned, predictions, average='macro', zero_division=0),
            'n_classes': model.n_classes,
            'sequence_length': model.sequence_length
        }
        
        logger.info(f"LSTM metrics: {metrics}")
        
        # Save model
        model_path = self.dl_dir / "lstm"
        model.save(model_path)
        
        # Register model
        self.registry.register_model(
            name="lstm",
            model_type="deep_learning",
            path=str(model_path),
            metrics=metrics
        )
        
        self.training_history['lstm'] = {
            'model': model,
            'metrics': metrics,
            'history': model.history.history if model.history else {}
        }
        
        return self.training_history['lstm']
    
    def train_cnn(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Train 1D CNN for traffic classification.
        
        Args:
            X: Feature matrix
            y: Labels
            
        Returns:
            Dictionary with model and metrics
        """
        logger.info("="*50)
        logger.info("Training 1D CNN Classifier")
        logger.info("="*50)
        
        X_train, X_val, X_test, y_train, y_val, y_test = self.prepare_data(X, y)
        
        model = CNN1DClassifier(self.config)
        model.fit(X_train, y_train)
        
        # Evaluate on test set
        predictions = model.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, predictions),
            'precision_macro': precision_score(y_test, predictions, average='macro', zero_division=0),
            'recall_macro': recall_score(y_test, predictions, average='macro', zero_division=0),
            'f1_macro': f1_score(y_test, predictions, average='macro', zero_division=0),
            'n_classes': model.n_classes
        }
        
        # ROC-AUC for binary classification
        if model.n_classes == 2:
            proba = model.predict_proba(X_test)
            metrics['roc_auc'] = roc_auc_score(y_test, proba)
        
        logger.info(f"CNN metrics: {metrics}")
        
        # Save model
        model_path = self.dl_dir / "cnn"
        model.save(model_path)
        
        # Register model
        self.registry.register_model(
            name="cnn",
            model_type="deep_learning",
            path=str(model_path),
            metrics=metrics
        )
        
        self.training_history['cnn'] = {
            'model': model,
            'metrics': metrics,
            'history': model.history.history if model.history else {},
            'confusion_matrix': confusion_matrix(y_test, predictions),
            'classification_report': classification_report(y_test, predictions, output_dict=True)
        }
        
        return self.training_history['cnn']
    
    # =========================================================================
    # FULL TRAINING PIPELINE
    # =========================================================================
    
    def train_all_clustering(self, X: np.ndarray) -> Dict:
        """
        Train all clustering models.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with all trained models and metrics
        """
        logger.info("\n" + "="*60)
        logger.info("TRAINING ALL CLUSTERING MODELS")
        logger.info("="*60 + "\n")
        
        results = {}
        
        # K-Means
        try:
            results['kmeans'] = self.train_kmeans(X)
        except Exception as e:
            logger.error(f"K-Means training failed: {e}")
        
        # DBSCAN
        try:
            results['dbscan'] = self.train_dbscan(X)
        except Exception as e:
            logger.error(f"DBSCAN training failed: {e}")
        
        # GMM
        try:
            results['gmm'] = self.train_gmm(X)
        except Exception as e:
            logger.error(f"GMM training failed: {e}")
        
        # Isolation Forest
        try:
            results['isolation_forest'] = self.train_isolation_forest(X)
        except Exception as e:
            logger.error(f"Isolation Forest training failed: {e}")
        
        return results
    
    def train_all_deep_learning(
        self, 
        X: np.ndarray, 
        y: np.ndarray = None
    ) -> Dict:
        """
        Train all deep learning models.
        
        Args:
            X: Feature matrix
            y: Labels (required for LSTM and CNN)
            
        Returns:
            Dictionary with all trained models and metrics
        """
        logger.info("\n" + "="*60)
        logger.info("TRAINING ALL DEEP LEARNING MODELS")
        logger.info("="*60 + "\n")
        
        results = {}
        
        # Autoencoder (unsupervised)
        try:
            results['autoencoder'] = self.train_autoencoder(X)
        except Exception as e:
            logger.error(f"Autoencoder training failed: {e}")
        
        # LSTM and CNN require labels
        if y is not None:
            # LSTM
            try:
                results['lstm'] = self.train_lstm(X, y)
            except Exception as e:
                logger.error(f"LSTM training failed: {e}")
            
            # CNN
            try:
                results['cnn'] = self.train_cnn(X, y)
            except Exception as e:
                logger.error(f"CNN training failed: {e}")
        else:
            logger.warning("Labels not provided. Skipping LSTM and CNN training.")
        
        return results
    
    def train_all(
        self, 
        X: np.ndarray, 
        y: np.ndarray = None,
        feature_names: List[str] = None
    ) -> Dict:
        """
        Train all models and classify attacks.
        
        Args:
            X: Feature matrix
            y: Labels (optional for unsupervised models)
            feature_names: Names of features
            
        Returns:
            Dictionary with all results
        """
        logger.info("\n" + "="*60)
        logger.info("COMPLETE MODEL TRAINING PIPELINE")
        logger.info("="*60 + "\n")
        
        start_time = datetime.now()
        
        results = {
            'clustering': {},
            'deep_learning': {},
            'attack_classification': {}
        }
        
        # Train clustering models
        results['clustering'] = self.train_all_clustering(X)
        
        # Train deep learning models
        results['deep_learning'] = self.train_all_deep_learning(X, y)
        
        # Attack classification using best clustering
        if 'kmeans' in results['clustering'] and feature_names:
            classifier = AttackClassifier(self.config)
            kmeans_model = results['clustering']['kmeans']['model']
            
            attack_labels = classifier.classify_all_clusters(
                X, kmeans_model.labels, feature_names
            )
            
            results['attack_classification'] = {
                'cluster_labels': attack_labels,
                'distribution': classifier.get_attack_distribution(kmeans_model.labels)
            }
            
            logger.info(f"Attack classification: {results['attack_classification']['distribution']}")
        
        # Training summary
        end_time = datetime.now()
        training_time = (end_time - start_time).total_seconds()
        
        results['summary'] = {
            'training_time_seconds': training_time,
            'n_samples': len(X),
            'n_features': X.shape[1],
            'models_trained': len(results['clustering']) + len(results['deep_learning']),
            'timestamp': datetime.now().isoformat()
        }
        
        # Save training summary
        summary_path = self.models_dir / "training_summary.json"
        with open(summary_path, 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            def convert(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            json_results = {
                'summary': results['summary'],
                'metrics': {
                    name: {k: convert(v) for k, v in data.get('metrics', {}).items()}
                    for name, data in {**results['clustering'], **results['deep_learning']}.items()
                }
            }
            json.dump(json_results, f, indent=2)
        
        logger.info(f"\nTraining completed in {training_time:.2f} seconds")
        logger.info(f"Summary saved to {summary_path}")
        
        return results
    
    def get_training_summary(self) -> Dict:
        """Get summary of all trained models."""
        return {
            'models': self.registry.list_models(),
            'training_history': {
                name: data.get('metrics', {})
                for name, data in self.training_history.items()
            }
        }


if __name__ == "__main__":
    # Example usage
    import numpy as np
    
    # Generate sample data
    np.random.seed(42)
    X = np.random.randn(1000, 50)
    y = np.random.randint(0, 5, 1000)
    
    # Train all models
    trainer = ModelTrainer("config.yaml")
    results = trainer.train_all(X, y, feature_names=[f"feature_{i}" for i in range(50)])
    
    print("\nTraining Summary:")
    print(json.dumps(trainer.get_training_summary(), indent=2))

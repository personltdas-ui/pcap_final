"""
Machine Learning and Deep Learning Models Module
=================================================
Comprehensive models for network intrusion detection including:
- Clustering models (K-Means, DBSCAN, GMM, Isolation Forest)
- Deep Learning models (Autoencoder, LSTM, CNN)
- Attack classification and ensemble methods
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
import yaml
import joblib
from tqdm import tqdm

# Scikit-learn models
from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors

# TensorFlow/Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# CLUSTERING MODELS
# ============================================================================

class KMeansClusterer:
    """
    K-Means clustering with automatic k selection using elbow and silhouette methods.
    Uses MiniBatchKMeans for large datasets to prevent memory issues.
    """
    
    def __init__(self, config: Dict = None):
        """Initialize K-Means clusterer."""
        self.config = config or {}
        kmeans_config = self.config.get('models', {}).get('clustering', {}).get('kmeans', {})
        
        self.k_range = kmeans_config.get('n_clusters_range', [5, 30])
        self.max_iter = kmeans_config.get('max_iter', 300)
        self.n_init = kmeans_config.get('n_init', 10)
        self.batch_size = kmeans_config.get('batch_size', 1024)  # For MiniBatchKMeans
        
        # Threshold for using MiniBatchKMeans vs regular KMeans
        self.large_dataset_threshold = 50000
        
        self.model: Optional[Union[KMeans, MiniBatchKMeans]] = None
        self.optimal_k: int = 0
        self.inertias: List[float] = []
        self.silhouette_scores: List[float] = []
        self.labels: Optional[np.ndarray] = None
        self.use_minibatch: bool = False
        
    def find_optimal_k(
        self, 
        X: np.ndarray,
        method: str = 'silhouette',
        sample_size: int = 10000
    ) -> int:
        """
        Find optimal number of clusters.
        
        Args:
            X: Feature matrix
            method: 'elbow' or 'silhouette'
            sample_size: Sample size for large datasets
            
        Returns:
            Optimal k value
        """
        logger.info(f"Finding optimal k using {method} method...")
        
        # Sample for large datasets - use consistent seed for reproducibility
        if len(X) > sample_size:
            logger.info(f"Sampling {sample_size} from {len(X)} samples for k optimization")
            rng = np.random.RandomState(42)
            indices = rng.choice(len(X), sample_size, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        k_range = range(self.k_range[0], min(self.k_range[1] + 1, len(X_sample)))
        self.inertias = []
        self.silhouette_scores = []
        
        for k in tqdm(k_range, desc="Evaluating k values"):
            # Use MiniBatchKMeans for k selection too (faster)
            kmeans = MiniBatchKMeans(
                n_clusters=k, 
                max_iter=self.max_iter, 
                n_init=min(self.n_init, 3),  # Reduce n_init for speed
                batch_size=self.batch_size,
                random_state=42
            )
            labels = kmeans.fit_predict(X_sample)
            
            self.inertias.append(kmeans.inertia_)
            
            if k > 1:
                # Sample for silhouette score to save memory
                sil_sample_size = min(5000, len(X_sample))
                sil_score = silhouette_score(X_sample, labels, sample_size=sil_sample_size)
                self.silhouette_scores.append(sil_score)
            else:
                self.silhouette_scores.append(0)
        
        if method == 'silhouette':
            self.optimal_k = list(k_range)[np.argmax(self.silhouette_scores)]
        else:
            # Elbow method using second derivative
            diffs = np.diff(self.inertias)
            diffs2 = np.diff(diffs)
            self.optimal_k = list(k_range)[np.argmax(np.abs(diffs2)) + 2]
        
        logger.info(f"Optimal k: {self.optimal_k}")
        return self.optimal_k
    
    def fit(self, X: np.ndarray, k: int = None) -> 'KMeansClusterer':
        """
        Fit K-Means model using MiniBatchKMeans for large datasets.
        
        Args:
            X: Feature matrix
            k: Number of clusters (if None, uses optimal_k)
            
        Returns:
            self
        """
        k = k or self.optimal_k or 10
        
        # Determine if we should use MiniBatchKMeans based on dataset size
        self.use_minibatch = len(X) > self.large_dataset_threshold
        
        if self.use_minibatch:
            logger.info(f"Using MiniBatchKMeans (dataset size: {len(X):,}) with k={k}, batch_size={self.batch_size}")
            self.model = MiniBatchKMeans(
                n_clusters=k, 
                max_iter=self.max_iter, 
                n_init=self.n_init,
                batch_size=self.batch_size,
                random_state=42,
                verbose=0
            )
        else:
            logger.info(f"Using standard KMeans (dataset size: {len(X):,}) with k={k}")
            self.model = KMeans(
                n_clusters=k, 
                max_iter=self.max_iter, 
                n_init=self.n_init, 
                random_state=42
            )
        
        self.labels = self.model.fit_predict(X)
        logger.info(f"K-Means fitting complete. Found {k} clusters.")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)
    
    def get_cluster_centers(self) -> np.ndarray:
        """Get cluster centers."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.cluster_centers_
    
    def save(self, path: Path) -> None:
        """Save model."""
        joblib.dump({
            'model': self.model,
            'optimal_k': self.optimal_k,
            'inertias': self.inertias,
            'silhouette_scores': self.silhouette_scores,
            'use_minibatch': self.use_minibatch
        }, path)
        
    def load(self, path: Path) -> 'KMeansClusterer':
        """Load model."""
        data = joblib.load(path)
        self.model = data['model']
        self.optimal_k = data['optimal_k']
        self.inertias = data['inertias']
        self.silhouette_scores = data['silhouette_scores']
        self.use_minibatch = data.get('use_minibatch', False)
        return self




class DBSCANClusterer:
    """
    DBSCAN clustering with automatic epsilon selection.
    Memory-efficient implementation that samples large datasets.
    """
    
    def __init__(self, config: Dict = None):
        """Initialize DBSCAN clusterer."""
        self.config = config or {}
        dbscan_config = self.config.get('models', {}).get('clustering', {}).get('dbscan', {})
        
        self.eps_range = dbscan_config.get('eps_range', [0.1, 2.0])
        self.min_samples = dbscan_config.get('min_samples', 5)
        self.metric = dbscan_config.get('metric', 'euclidean')
        
        # Memory-efficient settings - DBSCAN is O(n²) memory
        # For datasets > threshold, use sampling to prevent memory issues
        self.max_samples_for_full_fit = dbscan_config.get('max_samples', 50000)
        self.sample_size_for_fit = dbscan_config.get('sample_size_for_fit', 30000)
        
        self.model: Optional[DBSCAN] = None
        self.optimal_eps: float = 0.5
        self.labels: Optional[np.ndarray] = None
        self.n_clusters: int = 0
        self.n_noise: int = 0
        self._core_sample_indices: Optional[np.ndarray] = None
        self._core_samples: Optional[np.ndarray] = None
        self._fitted_on_sample: bool = False
        
    def find_optimal_eps(self, X: np.ndarray, sample_size: int = 5000) -> float:
        """
        Find optimal epsilon using k-distance graph.
        
        Args:
            X: Feature matrix
            sample_size: Sample size for large datasets
            
        Returns:
            Optimal epsilon value
        """
        logger.info("Finding optimal epsilon using k-distance method...")
        
        # Sample for large datasets
        if len(X) > sample_size:
            logger.info(f"Sampling {sample_size} from {len(X)} samples for epsilon optimization")
            indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        # Compute k-distances using NearestNeighbors (memory efficient)
        neighbors = NearestNeighbors(n_neighbors=self.min_samples, algorithm='auto', n_jobs=-1)
        neighbors.fit(X_sample)
        distances, _ = neighbors.kneighbors(X_sample)
        
        # Sort k-th distances
        k_distances = np.sort(distances[:, -1])
        
        # Find elbow point
        diffs = np.diff(k_distances)
        diffs2 = np.diff(diffs)
        
        # Find the point of maximum curvature
        if len(diffs2) > 0:
            elbow_idx = np.argmax(diffs2) + 2
            elbow_idx = min(elbow_idx, len(k_distances) - 1)
            self.optimal_eps = float(k_distances[elbow_idx])
        else:
            self.optimal_eps = float(np.median(k_distances))
        
        # Clamp to range
        self.optimal_eps = np.clip(self.optimal_eps, self.eps_range[0], self.eps_range[1])
        
        logger.info(f"Optimal epsilon: {self.optimal_eps:.4f}")
        return self.optimal_eps
    
    def fit(self, X: np.ndarray, eps: float = None) -> 'DBSCANClusterer':
        """
        Fit DBSCAN model with memory-efficient sampling for large datasets.
        
        Args:
            X: Feature matrix
            eps: Epsilon value (if None, uses optimal_eps)
            
        Returns:
            self
        """
        import gc
        
        eps = eps or self.optimal_eps or 0.5
        n_samples = len(X)
        
        # Check if dataset is too large for full DBSCAN (O(n²) memory)
        if n_samples > self.max_samples_for_full_fit:
            logger.warning(f"Dataset too large ({n_samples:,} samples) for full DBSCAN. "
                         f"Using sampling approach with {self.sample_size_for_fit:,} samples.")
            self._fitted_on_sample = True
            
            # Sample data for fitting
            sample_indices = np.random.choice(n_samples, self.sample_size_for_fit, replace=False)
            X_sample = X[sample_indices]
            
            # Fit on sample
            logger.info(f"Fitting DBSCAN on sample with eps={eps:.4f}, min_samples={self.min_samples}")
            self.model = DBSCAN(eps=eps, min_samples=self.min_samples, metric=self.metric, n_jobs=-1)
            sample_labels = self.model.fit_predict(X_sample)
            
            # Store core samples for later prediction
            if hasattr(self.model, 'core_sample_indices_') and len(self.model.core_sample_indices_) > 0:
                self._core_sample_indices = self.model.core_sample_indices_
                self._core_samples = X_sample[self._core_sample_indices]
            
            # Now assign labels to ALL points using nearest neighbor to core samples
            logger.info("Assigning labels to all points using nearest neighbor approach...")
            self.labels = self._assign_labels_via_nn(X, X_sample, sample_labels, eps)
            
            # Clean up
            del X_sample, sample_labels
            gc.collect()
            
        else:
            logger.info(f"Fitting DBSCAN with eps={eps:.4f}, min_samples={self.min_samples}")
            self._fitted_on_sample = False
            self.model = DBSCAN(eps=eps, min_samples=self.min_samples, metric=self.metric, n_jobs=-1)
            self.labels = self.model.fit_predict(X)
        
        self.n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        self.n_noise = int((self.labels == -1).sum())
        
        logger.info(f"Found {self.n_clusters} clusters, {self.n_noise:,} noise points ({100*self.n_noise/n_samples:.2f}%)")
        return self
    
    def _assign_labels_via_nn(self, X_full: np.ndarray, X_sample: np.ndarray, 
                              sample_labels: np.ndarray, eps: float) -> np.ndarray:
        """
        Assign labels to all points based on nearest neighbor to fitted sample.
        Uses batched processing for memory efficiency.
        """
        n_full = len(X_full)
        labels = np.full(n_full, -1, dtype=np.int32)  # Default to noise
        
        # Build NN model from sample points that are NOT noise
        non_noise_mask = sample_labels != -1
        if non_noise_mask.sum() == 0:
            logger.warning("All sample points are noise. Returning all as noise.")
            return labels
        
        X_non_noise = X_sample[non_noise_mask]
        labels_non_noise = sample_labels[non_noise_mask]
        
        # Fit NearestNeighbors on non-noise sample points
        nn = NearestNeighbors(n_neighbors=1, algorithm='auto', n_jobs=-1)
        nn.fit(X_non_noise)
        
        # Process in batches to avoid memory issues
        batch_size = 10000
        n_batches = (n_full + batch_size - 1) // batch_size
        
        for i in tqdm(range(n_batches), desc="Assigning labels"):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, n_full)
            X_batch = X_full[start_idx:end_idx]
            
            # Find nearest non-noise neighbor
            distances, indices = nn.kneighbors(X_batch)
            
            # Assign label if within eps distance, otherwise noise
            for j, (dist, idx) in enumerate(zip(distances.flatten(), indices.flatten())):
                if dist <= eps:
                    labels[start_idx + j] = labels_non_noise[idx]
                # else: remains -1 (noise)
        
        return labels
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels for new data using nearest neighbor to core samples."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if self._core_samples is not None and len(self._core_samples) > 0:
            # Use core samples for prediction
            nn = NearestNeighbors(n_neighbors=1, algorithm='auto', n_jobs=-1)
            nn.fit(self._core_samples)
            
            eps = self.optimal_eps or 0.5
            distances, indices = nn.kneighbors(X)
            
            # Assign based on distance threshold
            labels = np.where(distances.flatten() <= eps, 0, -1)
            return labels
        else:
            logger.warning("No core samples stored. Re-fitting on new data.")
            return self.fit(X).labels
    
    def save(self, path: Path) -> None:
        """Save model."""
        joblib.dump({
            'model': self.model,
            'optimal_eps': self.optimal_eps,
            'n_clusters': self.n_clusters,
            'n_noise': self.n_noise,
            'core_samples': self._core_samples,
            'fitted_on_sample': self._fitted_on_sample
        }, path)
        
    def load(self, path: Path) -> 'DBSCANClusterer':
        """Load model."""
        data = joblib.load(path)
        self.model = data['model']
        self.optimal_eps = data['optimal_eps']
        self.n_clusters = data['n_clusters']
        self.n_noise = data['n_noise']
        self._core_samples = data.get('core_samples')
        self._fitted_on_sample = data.get('fitted_on_sample', False)
        return self


class GMMClusterer:
    """
    Gaussian Mixture Model clustering with automatic component selection.
    Includes robust handling for ill-conditioned covariance matrices.
    """
    
    def __init__(self, config: Dict = None):
        """Initialize GMM clusterer."""
        self.config = config or {}
        gmm_config = self.config.get('models', {}).get('clustering', {}).get('gmm', {})
        
        self.n_components_range = gmm_config.get('n_components_range', [3, 15])
        self.covariance_type = gmm_config.get('covariance_type', 'diag')  # 'diag' is more robust than 'full'
        self.max_iter = gmm_config.get('max_iter', 200)
        self.reg_covar = gmm_config.get('reg_covar', 1e-2)  # High regularization for stability
        
        # Sampling settings for large datasets
        self.max_samples_for_fitting = gmm_config.get('max_samples', 50000)
        self.sample_size_for_selection = gmm_config.get('sample_size_for_selection', 20000)
        
        self.model: Optional[GaussianMixture] = None
        self.optimal_n: int = 0
        self.bic_scores: List[float] = []
        self.aic_scores: List[float] = []
        self.labels: Optional[np.ndarray] = None
        self._fitted_covariance_type: str = self.covariance_type
        self._fitted_reg_covar: float = self.reg_covar
        
    def _preprocess_features(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove near-constant features that cause covariance issues.
        
        Returns:
            Tuple of (cleaned X, mask of valid feature indices)
        """
        # Calculate variance per feature
        variances = np.var(X, axis=0)
        
        # Keep features with variance above threshold
        min_variance = 1e-6
        valid_mask = variances > min_variance
        
        n_removed = (~valid_mask).sum()
        if n_removed > 0:
            logger.info(f"Removed {n_removed} near-constant features for GMM (variance < {min_variance})")
        
        return X[:, valid_mask], valid_mask
    
    def _fit_gmm_with_retry(self, X: np.ndarray, n_components: int) -> Optional[GaussianMixture]:
        """
        Fit GMM with retry logic using progressively simpler covariance types.
        
        Args:
            X: Feature matrix (already preprocessed)
            n_components: Number of components
            
        Returns:
            Fitted GMM or None if all attempts fail
        """
        # Try different configurations in order of decreasing complexity
        configs = [
            (self.covariance_type, self.reg_covar),
            (self.covariance_type, 1e-1),  # Higher regularization
            ('diag', 1e-2),  # Diagonal covariance
            ('diag', 1e-1),  # Diagonal with more regularization
            ('spherical', 1e-2),  # Simplest covariance
            ('spherical', 1e-1),
        ]
        
        for cov_type, reg_covar in configs:
            try:
                gmm = GaussianMixture(
                    n_components=n_components,
                    covariance_type=cov_type,
                    max_iter=self.max_iter,
                    reg_covar=reg_covar,
                    random_state=42,
                    n_init=3,
                    init_params='k-means++'
                )
                gmm.fit(X)
                self._fitted_covariance_type = cov_type
                self._fitted_reg_covar = reg_covar
                return gmm
            except Exception as e:
                logger.debug(f"GMM failed with cov_type={cov_type}, reg_covar={reg_covar}: {e}")
                continue
        
        return None
        
    def find_optimal_n(self, X: np.ndarray, method: str = 'bic') -> int:
        """
        Find optimal number of components using BIC or AIC.
        Uses sampling for large datasets and robust fitting.
        
        Args:
            X: Feature matrix
            method: 'bic' or 'aic'
            
        Returns:
            Optimal n value
        """
        logger.info(f"Finding optimal n_components using {method}...")
        
        # Sample for large datasets
        if len(X) > self.sample_size_for_selection:
            logger.info(f"Sampling {self.sample_size_for_selection} from {len(X)} samples for n_components selection")
            indices = np.random.choice(len(X), self.sample_size_for_selection, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X
        
        # Preprocess to remove near-constant features
        X_clean, valid_mask = self._preprocess_features(X_sample)
        
        if X_clean.shape[1] == 0:
            logger.error("All features have near-zero variance! Cannot fit GMM.")
            self.optimal_n = self.n_components_range[0]
            return self.optimal_n
        
        n_range = range(self.n_components_range[0], min(self.n_components_range[1] + 1, len(X_clean) // 10))
        if len(n_range) == 0:
            n_range = range(2, 6)
            
        self.bic_scores = []
        self.aic_scores = []
        successful_n = []
        
        for n in tqdm(n_range, desc="Evaluating n_components"):
            gmm = self._fit_gmm_with_retry(X_clean, n)
            if gmm is not None:
                try:
                    self.bic_scores.append(gmm.bic(X_clean))
                    self.aic_scores.append(gmm.aic(X_clean))
                    successful_n.append(n)
                except Exception as e:
                    logger.warning(f"GMM scoring failed for n={n}: {e}")
                    self.bic_scores.append(float('inf'))
                    self.aic_scores.append(float('inf'))
            else:
                logger.warning(f"GMM failed for n={n} with all covariance types")
                self.bic_scores.append(float('inf'))
                self.aic_scores.append(float('inf'))
        
        # Find optimal n from successful fits
        if successful_n:
            if method == 'bic':
                best_idx = np.argmin(self.bic_scores)
            else:
                best_idx = np.argmin(self.aic_scores)
            self.optimal_n = list(n_range)[best_idx]
        else:
            # Fallback to minimum if all failed
            self.optimal_n = self.n_components_range[0]
            logger.warning(f"All n_components failed, using fallback n={self.optimal_n}")
        
        logger.info(f"Optimal n_components: {self.optimal_n}")
        return self.optimal_n
    
    def fit(self, X: np.ndarray, n_components: int = None) -> 'GMMClusterer':
        """
        Fit GMM model with robust handling of large datasets and ill-conditioned data.
        
        Args:
            X: Feature matrix
            n_components: Number of components (if None, uses optimal_n)
            
        Returns:
            self
        """
        n_components = n_components or self.optimal_n or 5
        n_samples = len(X)
        
        # Sample for large datasets
        if n_samples > self.max_samples_for_fitting:
            logger.info(f"Sampling {self.max_samples_for_fitting} from {n_samples} samples for GMM fitting")
            sample_indices = np.random.choice(n_samples, self.max_samples_for_fitting, replace=False)
            X_fit = X[sample_indices]
        else:
            X_fit = X
            sample_indices = None
        
        # Preprocess to remove near-constant features
        X_clean, self._valid_feature_mask = self._preprocess_features(X_fit)
        
        if X_clean.shape[1] == 0:
            logger.error("All features have near-zero variance! Using dummy labels.")
            self.labels = np.zeros(n_samples, dtype=np.int32)
            return self
        
        logger.info(f"Fitting GMM with n_components={n_components}, using {X_clean.shape[1]} features")
        
        # Fit with retry logic
        self.model = self._fit_gmm_with_retry(X_clean, n_components)
        
        if self.model is None:
            logger.error("GMM fitting failed with all configurations! Using KMeans fallback.")
            # Fallback to simple KMeans-style labeling
            from sklearn.cluster import MiniBatchKMeans
            fallback = MiniBatchKMeans(n_clusters=n_components, random_state=42, n_init=3)
            self.labels = fallback.fit_predict(X_fit)
            if sample_indices is not None:
                # Extend to full dataset using nearest neighbor
                full_labels = np.zeros(n_samples, dtype=np.int32)
                full_labels[sample_indices] = self.labels
                # For non-sampled points, use nearest sampled point's label
                from sklearn.neighbors import NearestNeighbors
                nn = NearestNeighbors(n_neighbors=1, algorithm='auto', n_jobs=-1)
                nn.fit(X_fit)
                non_sample_mask = np.ones(n_samples, dtype=bool)
                non_sample_mask[sample_indices] = False
                if non_sample_mask.any():
                    distances, indices = nn.kneighbors(X[non_sample_mask])
                    full_labels[non_sample_mask] = self.labels[indices.flatten()]
                self.labels = full_labels
            return self
        
        logger.info(f"GMM fitted successfully with cov_type={self._fitted_covariance_type}, reg_covar={self._fitted_reg_covar}")
        
        # Predict labels for fitted data
        if sample_indices is not None:
            # Predict on sample first
            sample_labels = self.model.predict(X_clean)
            
            # Extend to full dataset
            logger.info("Extending GMM labels to full dataset...")
            self.labels = np.zeros(n_samples, dtype=np.int32)
            self.labels[sample_indices] = sample_labels
            
            # For non-sampled points, predict directly using the model
            non_sample_mask = np.ones(n_samples, dtype=bool)
            non_sample_mask[sample_indices] = False
            
            if non_sample_mask.any():
                X_non_sample = X[non_sample_mask][:, self._valid_feature_mask]
                self.labels[non_sample_mask] = self.model.predict(X_non_sample)
        else:
            self.labels = self.model.predict(X_clean)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster probabilities."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict_proba(X)
    
    def save(self, path: Path) -> None:
        """Save model."""
        joblib.dump({
            'model': self.model,
            'optimal_n': self.optimal_n,
            'bic_scores': self.bic_scores,
            'aic_scores': self.aic_scores
        }, path)
        
    def load(self, path: Path) -> 'GMMClusterer':
        """Load model."""
        data = joblib.load(path)
        self.model = data['model']
        self.optimal_n = data['optimal_n']
        self.bic_scores = data['bic_scores']
        self.aic_scores = data['aic_scores']
        return self


class IsolationForestDetector:
    """
    Isolation Forest for anomaly detection.
    """
    
    def __init__(self, config: Dict = None):
        """Initialize Isolation Forest detector."""
        self.config = config or {}
        if_config = self.config.get('models', {}).get('clustering', {}).get('isolation_forest', {})
        
        self.n_estimators = if_config.get('n_estimators', 200)
        self.contamination = if_config.get('contamination', 0.1)
        self.max_samples = if_config.get('max_samples', 'auto')
        
        self.model: Optional[IsolationForest] = None
        self.labels: Optional[np.ndarray] = None
        self.scores: Optional[np.ndarray] = None
        
    def fit(self, X: np.ndarray) -> 'IsolationForestDetector':
        """Fit Isolation Forest model."""
        logger.info(f"Fitting Isolation Forest with {self.n_estimators} estimators")
        
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            random_state=42,
            n_jobs=-1
        )
        self.labels = self.model.fit_predict(X)
        self.scores = self.model.score_samples(X)
        
        n_anomalies = (self.labels == -1).sum()
        logger.info(f"Detected {n_anomalies} anomalies ({100*n_anomalies/len(X):.2f}%)")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly labels."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)
    
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Get anomaly scores."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.score_samples(X)
    
    def save(self, path: Path) -> None:
        """Save model."""
        joblib.dump(self.model, path)
        
    def load(self, path: Path) -> 'IsolationForestDetector':
        """Load model."""
        self.model = joblib.load(path)
        return self


# ============================================================================
# DEEP LEARNING MODELS
# ============================================================================

class DeepAutoencoder:
    """
    Deep Autoencoder for anomaly detection based on reconstruction error.
    """
    
    def __init__(self, config: Dict = None):
        """Initialize Deep Autoencoder."""
        self.config = config or {}
        ae_config = self.config.get('models', {}).get('deep_learning', {}).get('autoencoder', {})
        
        self.encoding_dims = ae_config.get('encoding_dims', [128, 64, 32, 16])
        self.activation = ae_config.get('activation', 'relu')
        self.dropout = ae_config.get('dropout', 0.2)
        self.epochs = ae_config.get('epochs', 100)
        self.batch_size = ae_config.get('batch_size', 256)
        
        self.model: Optional[Model] = None
        self.encoder: Optional[Model] = None
        self.threshold: float = 0.0
        self.history = None
        
    def build(self, input_dim: int) -> Model:
        """
        Build autoencoder architecture.
        
        Args:
            input_dim: Number of input features
            
        Returns:
            Compiled Keras model
        """
        # Encoder
        inputs = layers.Input(shape=(input_dim,))
        x = inputs
        
        for dim in self.encoding_dims:
            x = layers.Dense(dim, activation=self.activation)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.dropout)(x)
        
        # Bottleneck
        encoded = layers.Dense(self.encoding_dims[-1] // 2, activation=self.activation, name='encoding')(x)
        
        # Decoder
        x = encoded
        for dim in reversed(self.encoding_dims):
            x = layers.Dense(dim, activation=self.activation)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.dropout)(x)
        
        # Output
        decoded = layers.Dense(input_dim, activation='linear')(x)
        
        # Full autoencoder
        self.model = Model(inputs, decoded)
        self.encoder = Model(inputs, encoded)
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse'
        )
        
        logger.info(f"Built autoencoder: {input_dim} -> {self.encoding_dims[-1]//2} -> {input_dim}")
        return self.model
    
    def fit(
        self, 
        X: np.ndarray,
        validation_split: float = 0.1
    ) -> 'DeepAutoencoder':
        """
        Train the autoencoder.
        
        Args:
            X: Feature matrix
            validation_split: Validation split ratio
            
        Returns:
            self
        """
        if self.model is None:
            self.build(X.shape[1])
        
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)
        ]
        
        logger.info(f"Training autoencoder for {self.epochs} epochs...")
        self.history = self.model.fit(
            X, X,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        # Calculate threshold from training data
        reconstructions = self.model.predict(X, verbose=0)
        mse = np.mean(np.power(X - reconstructions, 2), axis=1)
        self.threshold = np.percentile(mse, 95)
        
        logger.info(f"Anomaly threshold set to: {self.threshold:.6f}")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies based on reconstruction error.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of anomaly labels (1=normal, -1=anomaly)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        reconstructions = self.model.predict(X, verbose=0)
        mse = np.mean(np.power(X - reconstructions, 2), axis=1)
        
        labels = np.where(mse > self.threshold, -1, 1)
        return labels
    
    def get_reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Get reconstruction errors."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        reconstructions = self.model.predict(X, verbose=0)
        return np.mean(np.power(X - reconstructions, 2), axis=1)
    
    def get_encodings(self, X: np.ndarray) -> np.ndarray:
        """Get encoded representations."""
        if self.encoder is None:
            raise ValueError("Model not trained. Call fit() first.")
        return self.encoder.predict(X, verbose=0)
    
    def save(self, path: Path) -> None:
        """Save model."""
        path = Path(path)
        self.model.save(path / 'autoencoder_model.keras')
        self.encoder.save(path / 'encoder_model.keras')
        
        with open(path / 'autoencoder_config.json', 'w') as f:
            json.dump({
                'threshold': float(self.threshold),
                'encoding_dims': self.encoding_dims
            }, f)
        
    def load(self, path: Path) -> 'DeepAutoencoder':
        """Load model."""
        path = Path(path)
        self.model = keras.models.load_model(path / 'autoencoder_model.keras')
        self.encoder = keras.models.load_model(path / 'encoder_model.keras')
        
        with open(path / 'autoencoder_config.json', 'r') as f:
            config = json.load(f)
            self.threshold = config['threshold']
            
        return self


class LSTMSequenceDetector:
    """
    LSTM-based model for sequential pattern detection.
    """
    
    def __init__(self, config: Dict = None):
        """Initialize LSTM detector."""
        self.config = config or {}
        lstm_config = self.config.get('models', {}).get('deep_learning', {}).get('lstm', {})
        
        self.units = lstm_config.get('units', [128, 64])
        self.dropout = lstm_config.get('dropout', 0.3)
        self.recurrent_dropout = lstm_config.get('recurrent_dropout', 0.2)
        self.epochs = lstm_config.get('epochs', 50)
        self.batch_size = lstm_config.get('batch_size', 128)
        self.sequence_length = lstm_config.get('sequence_length', 10)
        
        self.model: Optional[Model] = None
        self.history = None
        self.n_classes = 0
        
    def build(self, input_shape: Tuple[int, int], n_classes: int) -> Model:
        """
        Build LSTM architecture.
        
        Args:
            input_shape: (sequence_length, n_features)
            n_classes: Number of output classes
            
        Returns:
            Compiled Keras model
        """
        self.n_classes = n_classes
        
        inputs = layers.Input(shape=input_shape)
        x = inputs
        
        # LSTM layers
        for i, units in enumerate(self.units):
            return_seq = i < len(self.units) - 1
            x = layers.LSTM(
                units,
                return_sequences=return_seq,
                dropout=self.dropout,
                recurrent_dropout=self.recurrent_dropout
            )(x)
        
        # Attention layer
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(self.dropout)(x)
        
        # Output
        if n_classes == 2:
            outputs = layers.Dense(1, activation='sigmoid')(x)
            loss = 'binary_crossentropy'
        else:
            outputs = layers.Dense(n_classes, activation='softmax')(x)
            loss = 'sparse_categorical_crossentropy'
        
        self.model = Model(inputs, outputs)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=loss,
            metrics=['accuracy']
        )
        
        logger.info(f"Built LSTM model: {input_shape} -> {n_classes} classes")
        return self.model
    
    def create_sequences(self, X: np.ndarray, y: np.ndarray = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Create sequences for LSTM input.
        
        Args:
            X: Feature matrix
            y: Labels (optional)
            
        Returns:
            Tuple of (sequences, labels)
        """
        sequences = []
        labels = [] if y is not None else None
        
        for i in range(len(X) - self.sequence_length + 1):
            sequences.append(X[i:i + self.sequence_length])
            if y is not None:
                labels.append(y[i + self.sequence_length - 1])
        
        sequences = np.array(sequences)
        if labels is not None:
            labels = np.array(labels)
        
        return sequences, labels
    
    def fit(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        validation_split: float = 0.1
    ) -> 'LSTMSequenceDetector':
        """Train the LSTM model."""
        # Create sequences
        X_seq, y_seq = self.create_sequences(X, y)
        
        n_classes = len(np.unique(y))
        if self.model is None:
            self.build((X_seq.shape[1], X_seq.shape[2]), n_classes)
        
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)
        ]
        
        logger.info(f"Training LSTM for {self.epochs} epochs...")
        self.history = self.model.fit(
            X_seq, y_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict classes."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        X_seq, _ = self.create_sequences(X)
        predictions = self.model.predict(X_seq, verbose=0)
        
        if self.n_classes == 2:
            return (predictions.flatten() > 0.5).astype(int)
        else:
            return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        X_seq, _ = self.create_sequences(X)
        return self.model.predict(X_seq, verbose=0)
    
    def save(self, path: Path) -> None:
        """Save model."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(path / 'lstm_model.keras')
        
        with open(path / 'lstm_config.json', 'w') as f:
            json.dump({
                'sequence_length': self.sequence_length,
                'n_classes': self.n_classes
            }, f)
        
    def load(self, path: Path) -> 'LSTMSequenceDetector':
        """Load model."""
        path = Path(path)
        self.model = keras.models.load_model(path / 'lstm_model.keras')
        
        with open(path / 'lstm_config.json', 'r') as f:
            config = json.load(f)
            self.sequence_length = config['sequence_length']
            self.n_classes = config['n_classes']
            
        return self


class CNN1DClassifier:
    """
    1D CNN for network traffic classification.
    """
    
    def __init__(self, config: Dict = None):
        """Initialize 1D CNN classifier."""
        self.config = config or {}
        cnn_config = self.config.get('models', {}).get('deep_learning', {}).get('cnn', {})
        
        self.filters = cnn_config.get('filters', [64, 128, 256])
        self.kernel_size = cnn_config.get('kernel_size', 3)
        self.pool_size = cnn_config.get('pool_size', 2)
        self.dense_units = cnn_config.get('dense_units', [128, 64])
        self.epochs = cnn_config.get('epochs', 50)
        self.batch_size = cnn_config.get('batch_size', 128)
        
        self.model: Optional[Model] = None
        self.history = None
        self.n_classes = 0
        
    def build(self, input_dim: int, n_classes: int) -> Model:
        """
        Build 1D CNN architecture.
        
        Args:
            input_dim: Number of input features
            n_classes: Number of output classes
            
        Returns:
            Compiled Keras model
        """
        self.n_classes = n_classes
        
        inputs = layers.Input(shape=(input_dim, 1))
        x = inputs
        
        # Conv1D blocks
        for filters in self.filters:
            x = layers.Conv1D(filters, self.kernel_size, padding='same')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation('relu')(x)
            x = layers.MaxPooling1D(self.pool_size, padding='same')(x)
            x = layers.Dropout(0.25)(x)
        
        # Flatten and Dense layers
        x = layers.GlobalAveragePooling1D()(x)
        
        for units in self.dense_units:
            x = layers.Dense(units, activation='relu')(x)
            x = layers.Dropout(0.5)(x)
        
        # Output
        if n_classes == 2:
            outputs = layers.Dense(1, activation='sigmoid')(x)
            loss = 'binary_crossentropy'
        else:
            outputs = layers.Dense(n_classes, activation='softmax')(x)
            loss = 'sparse_categorical_crossentropy'
        
        self.model = Model(inputs, outputs)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=loss,
            metrics=['accuracy']
        )
        
        logger.info(f"Built 1D CNN model: {input_dim} features -> {n_classes} classes")
        return self.model
    
    def fit(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        validation_split: float = 0.1
    ) -> 'CNN1DClassifier':
        """Train the CNN model."""
        # Reshape for Conv1D: (samples, features, 1)
        X_reshaped = X.reshape(X.shape[0], X.shape[1], 1)
        
        n_classes = len(np.unique(y))
        if self.model is None:
            self.build(X.shape[1], n_classes)
        
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)
        ]
        
        logger.info(f"Training 1D CNN for {self.epochs} epochs...")
        self.history = self.model.fit(
            X_reshaped, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=1
        )
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict classes."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        X_reshaped = X.reshape(X.shape[0], X.shape[1], 1)
        predictions = self.model.predict(X_reshaped, verbose=0)
        
        if self.n_classes == 2:
            return (predictions.flatten() > 0.5).astype(int)
        else:
            return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        X_reshaped = X.reshape(X.shape[0], X.shape[1], 1)
        return self.model.predict(X_reshaped, verbose=0)
    
    def save(self, path: Path) -> None:
        """Save model."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(path / 'cnn_model.keras')
        
        with open(path / 'cnn_config.json', 'w') as f:
            json.dump({'n_classes': self.n_classes}, f)
        
    def load(self, path: Path) -> 'CNN1DClassifier':
        """Load model."""
        path = Path(path)
        self.model = keras.models.load_model(path / 'cnn_model.keras')
        
        with open(path / 'cnn_config.json', 'r') as f:
            config = json.load(f)
            self.n_classes = config['n_classes']
            
        return self


# ============================================================================
# ATTACK CLASSIFIER
# ============================================================================

class AttackClassifier:
    """
    Classifies clusters into attack categories based on feature patterns.
    """
    
    # Attack signatures based on feature patterns
    ATTACK_SIGNATURES = {
        'TCP SYN Flood': {'syn_ratio': (0.8, 1.0), 'ack_ratio': (0.0, 0.2), 'is_tcp': 1},
        'UDP Flood': {'is_udp': 1, 'packets_per_second': (500, float('inf'))},
        'ICMP Flood': {'is_icmp': 1, 'packets_per_second': (100, float('inf'))},
        'Port Scanning': {'bidirectional_packets': (1, 5), 'syn_ratio': (0.5, 1.0)},
        'SSH Brute Force': {'is_ssh': 1, 'bidirectional_duration_ms': (0, 5000)},
        'DNS Tunneling': {'is_dns': 1, 'bidirectional_bytes': (500, float('inf'))},
        'Slowloris': {'is_http': 1, 'bidirectional_duration_ms': (60000, float('inf')), 'bytes_per_second': (0, 100)},
        'Beaconing': {'piat_cv': (0, 0.1), 'bytes_imbalance': (0, 0.5)},
        'Data Exfiltration': {'src2dst_bytes_ratio': (0.8, 1.0), 'bidirectional_bytes': (50000, float('inf'))},
        'Normal Traffic': {}  # Default category
    }
    
    def __init__(self, config: Dict = None):
        """Initialize attack classifier."""
        self.config = config or {}
        self.attack_categories = self._load_categories_from_config()
        self.cluster_labels: Dict[int, str] = {}
        
    def _load_categories_from_config(self) -> List[Dict]:
        """Load attack categories from config."""
        return self.config.get('attack_categories', [])
    
    def classify_cluster(
        self, 
        cluster_features: pd.DataFrame,
        cluster_id: int
    ) -> str:
        """
        Classify a cluster based on its feature statistics.
        
        Args:
            cluster_features: DataFrame of features for flows in this cluster
            cluster_id: Cluster identifier
            
        Returns:
            Attack category name
        """
        # Calculate cluster statistics
        stats = cluster_features.mean()
        
        # Check each attack signature
        best_match = 'Normal Traffic'
        best_score = 0
        
        for attack_name, signature in self.ATTACK_SIGNATURES.items():
            score = 0
            matches = 0
            
            for feature, criteria in signature.items():
                if feature not in stats:
                    continue
                    
                value = stats[feature]
                
                if isinstance(criteria, tuple):
                    if criteria[0] <= value <= criteria[1]:
                        score += 1
                else:
                    if value == criteria:
                        score += 1
                matches += 1
            
            if matches > 0:
                normalized_score = score / matches
                if normalized_score > best_score:
                    best_score = normalized_score
                    best_match = attack_name
        
        self.cluster_labels[cluster_id] = best_match
        return best_match
    
    def classify_all_clusters(
        self, 
        X: np.ndarray,
        cluster_labels: np.ndarray,
        feature_names: List[str]
    ) -> Dict[int, str]:
        """
        Classify all clusters.
        
        Args:
            X: Feature matrix
            cluster_labels: Cluster assignments
            feature_names: Names of features
            
        Returns:
            Dictionary mapping cluster IDs to attack names
        """
        df = pd.DataFrame(X, columns=feature_names)
        df['cluster'] = cluster_labels
        
        unique_clusters = np.unique(cluster_labels)
        
        for cluster_id in unique_clusters:
            if cluster_id == -1:  # Noise in DBSCAN
                self.cluster_labels[cluster_id] = 'Anomaly (Noise)'
                continue
                
            cluster_data = df[df['cluster'] == cluster_id].drop(columns=['cluster'])
            self.classify_cluster(cluster_data, cluster_id)
        
        return self.cluster_labels
    
    def get_attack_distribution(self, cluster_labels: np.ndarray) -> Dict[str, int]:
        """Get distribution of attack types."""
        distribution = {}
        
        for cluster_id, attack_name in self.cluster_labels.items():
            count = (cluster_labels == cluster_id).sum()
            if attack_name in distribution:
                distribution[attack_name] += count
            else:
                distribution[attack_name] = count
        
        return distribution


# ============================================================================
# MODEL REGISTRY
# ============================================================================

class ModelRegistry:
    """
    Registry for managing trained models and their metadata.
    """
    
    def __init__(self, models_dir: str = "models"):
        """Initialize model registry."""
        self.models_dir = Path(models_dir)
        self.registry_path = self.models_dir / "model_registry.json"
        self.registry: Dict = self._load_registry()
        
    def _load_registry(self) -> Dict:
        """Load registry from file."""
        if self.registry_path.exists():
            with open(self.registry_path, 'r') as f:
                return json.load(f)
        return {'models': {}}
    
    def _save_registry(self) -> None:
        """Save registry to file."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2, default=str)
    
    def register_model(
        self,
        name: str,
        model_type: str,
        path: str,
        metrics: Dict = None,
        metadata: Dict = None
    ) -> None:
        """
        Register a trained model.
        
        Args:
            name: Model name
            model_type: Type of model (kmeans, dbscan, autoencoder, etc.)
            path: Path to saved model
            metrics: Performance metrics
            metadata: Additional metadata
        """
        from datetime import datetime
        
        self.registry['models'][name] = {
            'type': model_type,
            'path': str(path),
            'metrics': metrics or {},
            'metadata': metadata or {},
            'created_at': datetime.now().isoformat(),
            'version': len([k for k in self.registry['models'] if k.startswith(name)]) + 1
        }
        
        self._save_registry()
        logger.info(f"Registered model: {name}")
    
    def get_model_info(self, name: str) -> Optional[Dict]:
        """Get model information."""
        return self.registry['models'].get(name)
    
    def list_models(self) -> List[str]:
        """List all registered models."""
        return list(self.registry['models'].keys())
    
    def get_best_model(self, model_type: str, metric: str = 'accuracy') -> Optional[str]:
        """Get best model of a given type based on metric."""
        models = [
            (name, info) for name, info in self.registry['models'].items()
            if info['type'] == model_type
        ]
        
        if not models:
            return None
        
        best = max(models, key=lambda x: x[1].get('metrics', {}).get(metric, 0))
        return best[0]


if __name__ == "__main__":
    # Example usage
    import numpy as np
    
    # Generate sample data
    np.random.seed(42)
    X = np.random.randn(1000, 50)
    
    # Test K-Means
    print("Testing K-Means...")
    kmeans = KMeansClusterer()
    kmeans.find_optimal_k(X)
    kmeans.fit(X)
    print(f"K-Means labels: {np.unique(kmeans.labels)}")
    
    # Test Isolation Forest
    print("\nTesting Isolation Forest...")
    iforest = IsolationForestDetector()
    iforest.fit(X)
    print(f"Anomalies detected: {(iforest.labels == -1).sum()}")
    
    # Test Autoencoder
    print("\nTesting Autoencoder...")
    ae = DeepAutoencoder()
    ae.fit(X[:800])  # Train on 80%
    predictions = ae.predict(X[800:])  # Test on 20%
    print(f"Autoencoder predictions: {np.unique(predictions, return_counts=True)}")
    
    print("\nAll models tested successfully!")

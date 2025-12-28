"""
Inference Pipeline Module
=========================
Pipeline for running trained models on new PCAP files
with confidence scoring and result aggregation.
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

from .data_processing import NFStreamProcessor, DataLoader
from .feature_engineering import FeatureEngineer
from .models import (
    KMeansClusterer, DBSCANClusterer, GMMClusterer, IsolationForestDetector,
    DeepAutoencoder, LSTMSequenceDetector, CNN1DClassifier,
    AttackClassifier, ModelRegistry
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InferencePipeline:
    """
    Inference pipeline for analyzing new PCAP files.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the inference pipeline."""
        self.config = self._load_config(config_path)
        self.config_path = config_path
        
        # Paths
        self.models_dir = Path("models")
        self.clustering_dir = self.models_dir / "clustering"
        self.dl_dir = self.models_dir / "deep_learning"
        self.results_dir = Path("results")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Model registry
        self.registry = ModelRegistry(str(self.models_dir))
        
        # Loaded models
        self.models: Dict = {}
        self.scalers: Dict = {}
        
        # Feature engineer
        self.feature_engineer = FeatureEngineer(config_path)
        
        # Attack classifier
        self.attack_classifier = AttackClassifier(self.config)
        
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def load_models(self, model_names: List[str] = None) -> None:
        """
        Load trained models for inference.
        
        Args:
            model_names: List of model names to load. If None, loads all available.
        """
        available_models = self.registry.list_models()
        
        if model_names is None:
            model_names = available_models
        
        for name in model_names:
            if name not in available_models:
                logger.warning(f"Model '{name}' not found in registry")
                continue
            
            model_info = self.registry.get_model_info(name)
            model_path = Path(model_info['path'])
            model_type = model_info['type']
            
            try:
                if name == 'kmeans':
                    self.models[name] = KMeansClusterer(self.config)
                    self.models[name].load(model_path)
                    
                elif name == 'dbscan':
                    self.models[name] = DBSCANClusterer(self.config)
                    self.models[name].load(model_path)
                    
                elif name == 'gmm':
                    self.models[name] = GMMClusterer(self.config)
                    self.models[name].load(model_path)
                    
                elif name == 'isolation_forest':
                    self.models[name] = IsolationForestDetector(self.config)
                    self.models[name].load(model_path)
                    
                elif name == 'autoencoder':
                    self.models[name] = DeepAutoencoder(self.config)
                    self.models[name].load(model_path)
                    
                elif name == 'lstm':
                    self.models[name] = LSTMSequenceDetector(self.config)
                    self.models[name].load(model_path)
                    
                elif name == 'cnn':
                    self.models[name] = CNN1DClassifier(self.config)
                    self.models[name].load(model_path)
                
                logger.info(f"Loaded model: {name}")
                
            except Exception as e:
                logger.error(f"Failed to load model '{name}': {e}")
        
        # Load scaler
        scaler_path = Path(self.config['data'].get('model_inputs_dir', 'data/model_inputs')) / 'scaler_robust.joblib'
        if scaler_path.exists():
            self.scalers['robust'] = joblib.load(scaler_path)
            logger.info("Loaded feature scaler")
    
    def process_pcap(self, pcap_path: Union[str, Path]) -> pd.DataFrame:
        """
        Process a PCAP file and extract features.
        
        Args:
            pcap_path: Path to the PCAP file
            
        Returns:
            DataFrame with processed features
        """
        pcap_path = Path(pcap_path)
        
        if not pcap_path.exists():
            raise FileNotFoundError(f"PCAP file not found: {pcap_path}")
        
        logger.info(f"Processing PCAP file: {pcap_path}")
        
        # Process PCAP
        processor = NFStreamProcessor(self.config_path)
        df = processor.process_single_pcap(pcap_path, save_intermediate=False)
        
        logger.info(f"Extracted {len(df)} flows from {pcap_path.name}")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Engineer features from raw flow data.
        
        Args:
            df: Raw flow DataFrame
            
        Returns:
            Tuple of (engineered DataFrame, scaled feature matrix)
        """
        # Engineer features
        engineered_df = self.feature_engineer.engineer_features(df)
        
        # Scale features
        scaled_df, X = self.feature_engineer.scale_features(
            engineered_df, 
            method='robust',
            fit=False if 'robust' in self.scalers else True
        )
        
        return scaled_df, X
    
    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Run all loaded models for prediction.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with predictions from each model
        """
        predictions = {}
        
        for name, model in self.models.items():
            try:
                if name in ['kmeans', 'gmm']:
                    predictions[name] = model.predict(X)
                    
                elif name == 'dbscan':
                    # DBSCAN needs special handling
                    predictions[name] = model.fit(X).labels
                    
                elif name == 'isolation_forest':
                    predictions[name] = model.predict(X)
                    predictions[f'{name}_scores'] = model.score_samples(X)
                    
                elif name == 'autoencoder':
                    predictions[name] = model.predict(X)
                    predictions[f'{name}_errors'] = model.get_reconstruction_error(X)
                    
                elif name == 'lstm':
                    predictions[name] = model.predict(X)
                    
                elif name == 'cnn':
                    predictions[name] = model.predict(X)
                    predictions[f'{name}_proba'] = model.predict_proba(X)
                
                logger.info(f"Generated predictions from {name}")
                
            except Exception as e:
                logger.error(f"Prediction failed for {name}: {e}")
        
        return predictions
    
    def aggregate_predictions(
        self, 
        predictions: Dict[str, np.ndarray],
        method: str = 'voting'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Aggregate predictions from multiple models.
        
        Args:
            predictions: Dictionary of predictions from each model
            method: Aggregation method ('voting', 'average', 'max')
            
        Returns:
            Tuple of (aggregated predictions, confidence scores)
        """
        # Collect anomaly predictions
        anomaly_models = ['isolation_forest', 'autoencoder']
        anomaly_preds = []
        
        for model_name in anomaly_models:
            if model_name in predictions:
                # Convert to binary: 1=normal, -1=anomaly -> 0=normal, 1=anomaly
                pred = (predictions[model_name] == -1).astype(int)
                anomaly_preds.append(pred)
        
        if not anomaly_preds:
            logger.warning("No anomaly predictions available for aggregation")
            return np.zeros(0), np.zeros(0)
        
        # Stack predictions
        stacked = np.column_stack(anomaly_preds)
        
        if method == 'voting':
            # Majority voting
            aggregated = (stacked.mean(axis=1) > 0.5).astype(int)
            confidence = np.abs(stacked.mean(axis=1) - 0.5) * 2
            
        elif method == 'average':
            # Average probability
            aggregated = (stacked.mean(axis=1) > 0.5).astype(int)
            confidence = stacked.mean(axis=1)
            
        elif method == 'max':
            # Maximum vote
            aggregated = stacked.max(axis=1)
            confidence = np.ones_like(aggregated, dtype=float)
        
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        
        return aggregated, confidence
    
    def classify_attacks(
        self, 
        X: np.ndarray,
        predictions: Dict[str, np.ndarray],
        feature_names: List[str]
    ) -> Dict[int, str]:
        """
        Classify detected attacks into categories.
        
        Args:
            X: Feature matrix
            predictions: Model predictions
            feature_names: Names of features
            
        Returns:
            Dictionary mapping indices to attack types
        """
        # Use K-Means clusters for attack classification
        if 'kmeans' in predictions:
            cluster_labels = predictions['kmeans']
            attack_labels = self.attack_classifier.classify_all_clusters(
                X, cluster_labels, feature_names
            )
            return attack_labels
        
        return {}
    
    def analyze_pcap(
        self, 
        pcap_path: Union[str, Path],
        output_file: str = None
    ) -> Dict:
        """
        Complete analysis of a PCAP file.
        
        Args:
            pcap_path: Path to PCAP file
            output_file: Optional output file path
            
        Returns:
            Dictionary with complete analysis results
        """
        start_time = datetime.now()
        pcap_path = Path(pcap_path)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"ANALYZING: {pcap_path.name}")
        logger.info(f"{'='*60}\n")
        
        # Step 1: Process PCAP
        raw_df = self.process_pcap(pcap_path)
        
        # Step 2: Engineer features
        engineered_df, X = self.engineer_features(raw_df)
        feature_names = self.feature_engineer.feature_names
        
        # Step 3: Run predictions
        predictions = self.predict(X)
        
        # Step 4: Aggregate predictions
        aggregated, confidence = self.aggregate_predictions(predictions)
        
        # Step 5: Classify attacks
        attack_labels = self.classify_attacks(X, predictions, feature_names)
        
        # Step 6: Compile results
        results = {
            'pcap_file': pcap_path.name,
            'analysis_time': datetime.now().isoformat(),
            'processing_time_seconds': (datetime.now() - start_time).total_seconds(),
            'total_flows': len(raw_df),
            'predictions': {},
            'summary': {}
        }
        
        # Summarize predictions
        for model_name, preds in predictions.items():
            if '_scores' in model_name or '_proba' in model_name or '_errors' in model_name:
                continue
            
            unique, counts = np.unique(preds, return_counts=True)
            results['predictions'][model_name] = {
                'unique_labels': unique.tolist(),
                'label_counts': dict(zip(unique.tolist(), counts.tolist()))
            }
        
        # Summary statistics
        if len(aggregated) > 0:
            results['summary']['total_anomalies'] = int(aggregated.sum())
            results['summary']['anomaly_ratio'] = float(aggregated.mean())
            results['summary']['mean_confidence'] = float(confidence.mean())
        
        # Attack distribution
        if attack_labels:
            results['summary']['attack_distribution'] = self.attack_classifier.get_attack_distribution(
                predictions.get('kmeans', np.zeros(len(X)))
            )
        
        # Create detailed results DataFrame
        results_df = engineered_df.copy()
        
        for model_name, preds in predictions.items():
            if len(preds) == len(results_df):
                results_df[f'pred_{model_name}'] = preds
        
        if len(aggregated) == len(results_df):
            results_df['anomaly'] = aggregated
            results_df['confidence'] = confidence
        
        # Save results
        if output_file:
            output_path = self.results_dir / output_file
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.results_dir / f"{pcap_path.stem}_analysis_{timestamp}.parquet"
        
        results_df.to_parquet(output_path, index=False)
        logger.info(f"Saved detailed results to {output_path}")
        
        # Save summary JSON
        summary_path = output_path.with_suffix('.json')
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved summary to {summary_path}")
        
        # Print summary
        self._print_summary(results)
        
        return results
    
    def _print_summary(self, results: Dict) -> None:
        """Print analysis summary."""
        logger.info("\n" + "="*60)
        logger.info("ANALYSIS SUMMARY")
        logger.info("="*60)
        logger.info(f"File: {results['pcap_file']}")
        logger.info(f"Total flows: {results['total_flows']:,}")
        logger.info(f"Processing time: {results['processing_time_seconds']:.2f}s")
        
        if 'summary' in results:
            summary = results['summary']
            if 'total_anomalies' in summary:
                logger.info(f"Detected anomalies: {summary['total_anomalies']:,} ({summary['anomaly_ratio']*100:.2f}%)")
            if 'attack_distribution' in summary:
                logger.info("\nAttack Distribution:")
                for attack, count in sorted(summary['attack_distribution'].items(), key=lambda x: -x[1]):
                    logger.info(f"  {attack}: {count:,}")
        
        logger.info("="*60 + "\n")
    
    def batch_analyze(
        self, 
        pcap_dir: Union[str, Path],
        pattern: str = "*.pcap"
    ) -> List[Dict]:
        """
        Analyze all PCAP files in a directory.
        
        Args:
            pcap_dir: Directory containing PCAP files
            pattern: Glob pattern for PCAP files
            
        Returns:
            List of analysis results
        """
        pcap_dir = Path(pcap_dir)
        pcap_files = list(pcap_dir.glob(pattern))
        
        if not pcap_files:
            logger.warning(f"No PCAP files found in {pcap_dir}")
            return []
        
        logger.info(f"Found {len(pcap_files)} PCAP files to analyze")
        
        results = []
        for pcap_path in pcap_files:
            try:
                result = self.analyze_pcap(pcap_path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to analyze {pcap_path}: {e}")
        
        return results
    
    def get_threat_report(self, results: Dict) -> str:
        """
        Generate a human-readable threat report.
        
        Args:
            results: Analysis results dictionary
            
        Returns:
            Formatted threat report string
        """
        report = []
        report.append("="*60)
        report.append("NETWORK THREAT ANALYSIS REPORT")
        report.append("="*60)
        report.append("")
        report.append(f"Analysis Date: {results['analysis_time']}")
        report.append(f"PCAP File: {results['pcap_file']}")
        report.append(f"Total Network Flows: {results['total_flows']:,}")
        report.append(f"Analysis Duration: {results['processing_time_seconds']:.2f} seconds")
        report.append("")
        
        summary = results.get('summary', {})
        
        if 'total_anomalies' in summary:
            report.append("-"*40)
            report.append("THREAT DETECTION SUMMARY")
            report.append("-"*40)
            report.append(f"Anomalous Flows Detected: {summary['total_anomalies']:,}")
            report.append(f"Anomaly Rate: {summary['anomaly_ratio']*100:.2f}%")
            report.append(f"Detection Confidence: {summary.get('mean_confidence', 0)*100:.1f}%")
            report.append("")
        
        if 'attack_distribution' in summary:
            report.append("-"*40)
            report.append("DETECTED ATTACK TYPES")
            report.append("-"*40)
            
            total = sum(summary['attack_distribution'].values())
            for attack, count in sorted(summary['attack_distribution'].items(), key=lambda x: -x[1]):
                pct = count / total * 100
                report.append(f"  {attack}: {count:,} flows ({pct:.1f}%)")
            report.append("")
        
        report.append("-"*40)
        report.append("MODEL PREDICTIONS")
        report.append("-"*40)
        for model_name, pred_info in results.get('predictions', {}).items():
            report.append(f"\n{model_name}:")
            for label, count in pred_info.get('label_counts', {}).items():
                report.append(f"  Label {label}: {count:,} flows")
        
        report.append("")
        report.append("="*60)
        report.append("END OF REPORT")
        report.append("="*60)
        
        return "\n".join(report)


if __name__ == "__main__":
    # Example usage
    pipeline = InferencePipeline("config.yaml")
    
    # Load all available models
    pipeline.load_models()
    
    # Analyze a PCAP file
    # result = pipeline.analyze_pcap("data/raw/test.pcap")
    
    # Generate threat report
    # report = pipeline.get_threat_report(result)
    # print(report)

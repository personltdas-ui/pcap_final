#!/usr/bin/env python3
"""
Network Intrusion Detection System (NIDS) - Main Entry Point
=============================================================
Complete pipeline for PCAP processing, model training, and analysis.

Usage:
    python run_analysis.py --mode process --input data/raw/
    python run_analysis.py --mode train --data data/processed/all_flows_combined.parquet
    python run_analysis.py --mode analyze --input new_capture.pcap
    python run_analysis.py --mode full --input data/raw/
"""

# ============================================================
# SUPPRESS WARNINGS - Must be before any other imports!
# ============================================================
import os
import sys
import warnings

# Disable TensorFlow oneDNN optimizations info messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Suppress TensorFlow logging (0=all, 1=info, 2=warning, 3=error)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Suppress all Python warnings comprehensively
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', message='.*np.object.*')

# Specifically suppress sklearn internal deprecation warnings
warnings.filterwarnings('ignore', module='sklearn.*')
warnings.filterwarnings('ignore', message='.*pairwise_distances_reduction.*')
warnings.filterwarnings('ignore', message='.*radius_neighbors.*')
warnings.filterwarnings('ignore', message='.*EuclideanRadiusNeighbors.*')
warnings.filterwarnings('ignore', message='.*_compute_and_reduce_distances_on_chunks.*')

# Suppress numba/numpy warnings
warnings.filterwarnings('ignore', module='numba.*')
warnings.filterwarnings('ignore', module='numpy.*')

# Set environment variable to suppress sklearn deprecation warnings
os.environ['PYTHONWARNINGS'] = 'ignore::DeprecationWarning:sklearn'

# ============================================================

import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime
import yaml

# Create logs directory if it doesn't exist
Path('logs').mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('logs/nids.log', mode='a')
    ]
)
logger = logging.getLogger(__name__)


def setup_directories():
    """Create necessary directories."""
    dirs = [
        'data/raw', 'data/processed', 'data/model_inputs',
        'models/clustering', 'models/deep_learning', 'models/scalers',
        'reports', 'dashboards', 'logs', 'results'
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def process_pcaps(config_path: str, input_dir: str = None):
    """Process all PCAP files and extract features."""
    from src.data_processing import NFStreamProcessor
    from src.feature_engineering import FeatureEngineer
    
    logger.info("="*60)
    logger.info("PHASE 1: PCAP PROCESSING & FEATURE EXTRACTION")
    logger.info("="*60)
    
    # Process PCAPs
    processor = NFStreamProcessor(config_path)
    
    if input_dir:
        processor.raw_dir = Path(input_dir)
    
    df = processor.process_all(merge_final=True)
    
    if len(df) == 0:
        logger.error("No flows extracted. Check PCAP files.")
        return None
    
    # Engineer features
    logger.info("\nEngineering features...")
    engineer = FeatureEngineer(config_path)
    engineered_df = engineer.engineer_features(df)
    
    # Scale features
    scaled_df, X = engineer.scale_features(engineered_df)
    
    # Save
    engineer.save_engineered_features(scaled_df)
    
    logger.info(f"\nProcessed {len(df):,} flows with {X.shape[1]} features")
    return scaled_df


def train_models(config_path: str, data_path: str = None):
    """Train all ML/DL models."""
    import pandas as pd
    import numpy as np
    from src.training import ModelTrainer
    from src.feature_engineering import FeatureEngineer
    from src.visualization import Visualizer
    
    logger.info("="*60)
    logger.info("PHASE 2: MODEL TRAINING")
    logger.info("="*60)
    
    # Load data
    if data_path:
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_parquet('data/model_inputs/engineered_features.parquet')
    
    # Prepare feature matrix
    engineer = FeatureEngineer(config_path)
    X = engineer.get_feature_matrix(df, exclude_identifiers=True)
    feature_names = [c for c in df.columns if c not in ['id', 'src_ip', 'dst_ip', 'source_file']]
    
    logger.info(f"Training on {len(X):,} samples with {X.shape[1]} features")
    
    # Train models
    trainer = ModelTrainer(config_path)
    
    # For unsupervised learning, we don't have labels
    # Generate pseudo-labels from clustering for supervised models
    results = trainer.train_all_clustering(X)
    
    # Use K-Means clusters as pseudo-labels for deep learning
    if 'kmeans' in results and results['kmeans']['model'].labels is not None:
        y = results['kmeans']['model'].labels
        dl_results = trainer.train_all_deep_learning(X, y)
        results['deep_learning'] = dl_results
    else:
        # Train autoencoder (unsupervised)
        results['deep_learning'] = trainer.train_all_deep_learning(X)
    
    # Generate visualizations
    logger.info("\nGenerating visualizations...")
    viz = Visualizer(config_path)
    
    # EDA report
    viz.generate_eda_report(df)
    
    # Training report
    viz.generate_training_report(trainer.training_history)
    
    # Cluster visualizations
    if 'kmeans' in results:
        kmeans = results['kmeans']['model']
        
        # 2D visualization
        fig = viz.plot_clusters_2d(X, kmeans.labels, method='pca')
        viz.save_html(fig, 'cluster_visualization_2d.html')
        
        # Elbow curve
        k_range = range(trainer.config.get('models', {}).get('clustering', {}).get('kmeans', {}).get('n_clusters_range', [5, 30])[0],
                       trainer.config.get('models', {}).get('clustering', {}).get('kmeans', {}).get('n_clusters_range', [5, 30])[1] + 1)
        fig = viz.plot_elbow_curve(list(k_range), kmeans.inertias, kmeans.optimal_k)
        viz.save_html(fig, 'kmeans_elbow.html')
        
        # Cluster distribution
        fig = viz.plot_cluster_distribution(kmeans.labels)
        viz.save_html(fig, 'cluster_distribution.html')
    
    logger.info("\nTraining complete!")
    return results


def analyze_pcap(config_path: str, input_path: str):
    """Analyze a new PCAP file."""
    from src.inference import InferencePipeline
    
    logger.info("="*60)
    logger.info("ANALYZING PCAP FILE")
    logger.info("="*60)
    
    pipeline = InferencePipeline(config_path)
    pipeline.load_models()
    
    if Path(input_path).is_dir():
        results = pipeline.batch_analyze(input_path)
    else:
        results = pipeline.analyze_pcap(input_path)
    
    # Generate threat report
    if isinstance(results, dict):
        report = pipeline.get_threat_report(results)
        print("\n" + report)
        
        # Save report
        report_path = Path('reports') / f"threat_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        logger.info(f"Report saved to {report_path}")
    
    return results


def run_full_pipeline(config_path: str, input_dir: str = None):
    """Run complete pipeline: process, train, analyze."""
    logger.info("\n" + "="*60)
    logger.info("NETWORK INTRUSION DETECTION SYSTEM")
    logger.info("Complete Analysis Pipeline")
    logger.info("="*60 + "\n")
    
    start_time = datetime.now()
    
    # Phase 1: Process PCAPs
    df = process_pcaps(config_path, input_dir)
    if df is None:
        return
    
    # Phase 2: Train models
    results = train_models(config_path)
    
    # Phase 3: Generate final report
    logger.info("\n" + "="*60)
    logger.info("PIPELINE COMPLETE")
    logger.info("="*60)
    
    duration = (datetime.now() - start_time).total_seconds()
    logger.info(f"Total duration: {duration/60:.1f} minutes")
    logger.info(f"Processed flows: {len(df):,}")
    logger.info(f"Models trained: {len(results.get('clustering', {})) + len(results.get('deep_learning', {}))}")
    
    logger.info("\nOutputs:")
    logger.info("  - Processed data: data/processed/")
    logger.info("  - Trained models: models/")
    logger.info("  - Reports: reports/")
    logger.info("  - Dashboards: dashboards/")
    
    return results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Network Intrusion Detection System (NIDS)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Process PCAP files:
    python run_analysis.py --mode process --input data/raw/
  
  Train models on processed data:
    python run_analysis.py --mode train
  
  Analyze new PCAP file:
    python run_analysis.py --mode analyze --input capture.pcap
  
  Run complete pipeline:
    python run_analysis.py --mode full --input data/raw/
        """
    )
    
    parser.add_argument(
        '--mode', '-m',
        choices=['process', 'train', 'analyze', 'full'],
        default='full',
        help='Operation mode'
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        default=None,
        help='Input path (PCAP file or directory)'
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config.yaml',
        help='Configuration file path'
    )
    
    parser.add_argument(
        '--data', '-d',
        type=str,
        default=None,
        help='Processed data file for training'
    )
    
    args = parser.parse_args()
    
    # Setup
    setup_directories()
    
    # Check config exists
    if not Path(args.config).exists():
        logger.error(f"Config file not found: {args.config}")
        sys.exit(1)
    
    # Execute based on mode
    try:
        if args.mode == 'process':
            process_pcaps(args.config, args.input)
            
        elif args.mode == 'train':
            train_models(args.config, args.data)
            
        elif args.mode == 'analyze':
            if not args.input:
                logger.error("Input path required for analyze mode")
                sys.exit(1)
            analyze_pcap(args.config, args.input)
            
        elif args.mode == 'full':
            run_full_pipeline(args.config, args.input)
            
    except KeyboardInterrupt:
        logger.info("\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

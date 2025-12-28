"""
Visualization Module
====================
Interactive visualizations using Plotly for network traffic analysis,
clustering results, and model performance.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json

import numpy as np
import pandas as pd
import yaml

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

# Dimensionality reduction
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Visualizer:
    """
    Interactive visualization generator for NIDS analysis.
    """
    
    def __init__(self, config_path: str = "config.yaml", output_dir: str = "reports"):
        """Initialize the visualizer."""
        self.config = self._load_config(config_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Visualization settings
        viz_config = self.config.get('visualization', {})
        self.theme = viz_config.get('theme', 'plotly_dark')
        self.color_palette = viz_config.get('color_palette', 'viridis')
        
        # Set default template
        pio.templates.default = self.theme
        
        # Attack category colors
        self.attack_colors = {
            'Normal Traffic': '#2ecc71',
            'TCP SYN Flood': '#e74c3c',
            'UDP Flood': '#e67e22',
            'ICMP Flood': '#f39c12',
            'Port Scanning': '#9b59b6',
            'SSH Brute Force': '#1abc9c',
            'DNS Tunneling': '#3498db',
            'Slowloris': '#e91e63',
            'Beaconing': '#00bcd4',
            'Data Exfiltration': '#ff5722',
            'Anomaly (Noise)': '#95a5a6',
        }
        
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def save_html(self, fig: go.Figure, filename: str) -> Path:
        """Save figure as HTML file."""
        output_path = self.output_dir / filename
        fig.write_html(str(output_path), include_plotlyjs='cdn')
        logger.info(f"Saved visualization to {output_path}")
        return output_path
    
    # =========================================================================
    # EDA VISUALIZATIONS
    # =========================================================================
    
    def plot_feature_distributions(
        self, 
        df: pd.DataFrame,
        features: List[str] = None,
        n_cols: int = 3
    ) -> go.Figure:
        """
        Plot distributions of numerical features.
        
        Args:
            df: DataFrame with features
            features: List of features to plot
            n_cols: Number of columns in subplot grid
            
        Returns:
            Plotly figure
        """
        if features is None:
            features = df.select_dtypes(include=[np.number]).columns[:12].tolist()
        
        n_features = len(features)
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=features
        )
        
        for i, feature in enumerate(features):
            row = i // n_cols + 1
            col = i % n_cols + 1
            
            fig.add_trace(
                go.Histogram(x=df[feature], name=feature, showlegend=False),
                row=row, col=col
            )
        
        fig.update_layout(
            title="Feature Distributions",
            height=300 * n_rows,
            showlegend=False
        )
        
        return fig
    
    def plot_correlation_matrix(
        self, 
        df: pd.DataFrame,
        features: List[str] = None
    ) -> go.Figure:
        """
        Plot correlation matrix heatmap.
        
        Args:
            df: DataFrame with features
            features: List of features to include
            
        Returns:
            Plotly figure
        """
        if features is None:
            features = df.select_dtypes(include=[np.number]).columns[:20].tolist()
        
        corr = df[features].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale='RdBu_r',
            zmid=0
        ))
        
        fig.update_layout(
            title="Feature Correlation Matrix",
            height=700,
            width=900
        )
        
        return fig
    
    def plot_protocol_distribution(self, df: pd.DataFrame) -> go.Figure:
        """
        Plot protocol distribution pie chart.
        
        Args:
            df: DataFrame with protocol information
            
        Returns:
            Plotly figure
        """
        protocol_map = {1: 'ICMP', 6: 'TCP', 17: 'UDP'}
        
        if 'protocol' in df.columns:
            protocol_counts = df['protocol'].map(lambda x: protocol_map.get(x, f'Other ({x})')).value_counts()
        elif 'is_tcp' in df.columns:
            protocols = []
            if 'is_tcp' in df.columns:
                protocols.append(('TCP', df['is_tcp'].sum()))
            if 'is_udp' in df.columns:
                protocols.append(('UDP', df['is_udp'].sum()))
            if 'is_icmp' in df.columns:
                protocols.append(('ICMP', df['is_icmp'].sum()))
            protocol_counts = pd.Series(dict(protocols))
        else:
            return go.Figure()
        
        fig = go.Figure(data=[go.Pie(
            labels=protocol_counts.index,
            values=protocol_counts.values,
            hole=0.4,
            marker_colors=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
        )])
        
        fig.update_layout(
            title="Protocol Distribution",
            height=500
        )
        
        return fig
    
    def plot_traffic_timeline(
        self, 
        df: pd.DataFrame,
        time_column: str = 'bidirectional_first_seen_ms',
        value_column: str = 'bidirectional_bytes'
    ) -> go.Figure:
        """
        Plot traffic volume over time.
        
        Args:
            df: DataFrame with timestamp and traffic data
            time_column: Column with timestamp
            value_column: Column with traffic metric
            
        Returns:
            Plotly figure
        """
        if time_column not in df.columns:
            logger.warning(f"Time column '{time_column}' not found")
            return go.Figure()
        
        df_sorted = df.copy()
        df_sorted['timestamp'] = pd.to_datetime(df_sorted[time_column], unit='ms')
        df_sorted = df_sorted.sort_values('timestamp')
        
        # Resample to 1-minute intervals
        df_resampled = df_sorted.set_index('timestamp').resample('1T')[value_column].sum().reset_index()
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df_resampled['timestamp'],
            y=df_resampled[value_column],
            mode='lines',
            fill='tozeroy',
            name='Traffic Volume'
        ))
        
        fig.update_layout(
            title="Network Traffic Timeline",
            xaxis_title="Time",
            yaxis_title="Bytes",
            height=400
        )
        
        return fig
    
    def plot_port_analysis(self, df: pd.DataFrame) -> go.Figure:
        """
        Plot destination port analysis.
        
        Args:
            df: DataFrame with port information
            
        Returns:
            Plotly figure
        """
        if 'dst_port' not in df.columns:
            return go.Figure()
        
        top_ports = df['dst_port'].value_counts().head(20)
        
        fig = go.Figure(data=[
            go.Bar(
                x=top_ports.values,
                y=top_ports.index.astype(str),
                orientation='h',
                marker_color='#3498db'
            )
        ])
        
        fig.update_layout(
            title="Top 20 Destination Ports",
            xaxis_title="Flow Count",
            yaxis_title="Port",
            height=600
        )
        
        return fig
    
    # =========================================================================
    # CLUSTERING VISUALIZATIONS
    # =========================================================================
    
    def plot_elbow_curve(
        self, 
        k_range: List[int],
        inertias: List[float],
        optimal_k: int = None
    ) -> go.Figure:
        """
        Plot elbow curve for K-Means.
        
        Args:
            k_range: Range of k values
            inertias: Inertia values for each k
            optimal_k: Optimal k value to highlight
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=list(k_range),
            y=inertias,
            mode='lines+markers',
            name='Inertia',
            marker=dict(size=10)
        ))
        
        if optimal_k:
            idx = list(k_range).index(optimal_k)
            fig.add_trace(go.Scatter(
                x=[optimal_k],
                y=[inertias[idx]],
                mode='markers',
                name=f'Optimal k={optimal_k}',
                marker=dict(size=20, color='red', symbol='star')
            ))
        
        fig.update_layout(
            title="K-Means Elbow Curve",
            xaxis_title="Number of Clusters (k)",
            yaxis_title="Inertia",
            height=400
        )
        
        return fig
    
    def plot_silhouette_scores(
        self, 
        k_range: List[int],
        scores: List[float],
        optimal_k: int = None
    ) -> go.Figure:
        """
        Plot silhouette scores for different k values.
        
        Args:
            k_range: Range of k values
            scores: Silhouette scores for each k
            optimal_k: Optimal k value to highlight
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=list(k_range),
            y=scores,
            marker_color=['red' if k == optimal_k else '#3498db' for k in k_range]
        ))
        
        fig.update_layout(
            title="Silhouette Scores by Number of Clusters",
            xaxis_title="Number of Clusters (k)",
            yaxis_title="Silhouette Score",
            height=400
        )
        
        return fig
    
    def plot_clusters_2d(
        self, 
        X: np.ndarray,
        labels: np.ndarray,
        method: str = 'pca',
        attack_labels: Dict[int, str] = None
    ) -> go.Figure:
        """
        Plot 2D cluster visualization using dimensionality reduction.
        
        Args:
            X: Feature matrix
            labels: Cluster labels
            method: Reduction method ('pca', 'tsne', 'umap')
            attack_labels: Mapping of cluster IDs to attack names
            
        Returns:
            Plotly figure
        """
        logger.info(f"Performing {method.upper()} dimensionality reduction...")
        
        # Limit samples for t-SNE
        if len(X) > 10000 and method in ['tsne', 'umap']:
            indices = np.random.choice(len(X), 10000, replace=False)
            X_sample = X[indices]
            labels_sample = labels[indices]
        else:
            X_sample = X
            labels_sample = labels
        
        # Perform dimensionality reduction
        if method == 'pca':
            reducer = PCA(n_components=2, random_state=42)
            X_reduced = reducer.fit_transform(X_sample)
        elif method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            X_reduced = reducer.fit_transform(X_sample)
        elif method == 'umap' and UMAP_AVAILABLE:
            reducer = umap.UMAP(n_components=2, random_state=42)
            X_reduced = reducer.fit_transform(X_sample)
        else:
            logger.warning(f"Method {method} not available, using PCA")
            reducer = PCA(n_components=2, random_state=42)
            X_reduced = reducer.fit_transform(X_sample)
        
        # Create DataFrame for plotting
        plot_df = pd.DataFrame({
            'x': X_reduced[:, 0],
            'y': X_reduced[:, 1],
            'cluster': labels_sample
        })
        
        if attack_labels:
            plot_df['attack_type'] = plot_df['cluster'].map(
                lambda c: attack_labels.get(c, f'Cluster {c}')
            )
            color_col = 'attack_type'
        else:
            color_col = 'cluster'
        
        fig = px.scatter(
            plot_df,
            x='x', y='y',
            color=color_col,
            title=f"Cluster Visualization ({method.upper()})",
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        
        fig.update_layout(
            height=600,
            xaxis_title=f"{method.upper()} Component 1",
            yaxis_title=f"{method.upper()} Component 2"
        )
        
        return fig
    
    def plot_clusters_3d(
        self, 
        X: np.ndarray,
        labels: np.ndarray,
        attack_labels: Dict[int, str] = None
    ) -> go.Figure:
        """
        Plot 3D cluster visualization using PCA.
        
        Args:
            X: Feature matrix
            labels: Cluster labels
            attack_labels: Mapping of cluster IDs to attack names
            
        Returns:
            Plotly figure
        """
        logger.info("Performing 3D PCA dimensionality reduction...")
        
        # Limit samples
        if len(X) > 20000:
            indices = np.random.choice(len(X), 20000, replace=False)
            X_sample = X[indices]
            labels_sample = labels[indices]
        else:
            X_sample = X
            labels_sample = labels
        
        # PCA to 3D
        pca = PCA(n_components=3, random_state=42)
        X_3d = pca.fit_transform(X_sample)
        
        # Create DataFrame
        plot_df = pd.DataFrame({
            'x': X_3d[:, 0],
            'y': X_3d[:, 1],
            'z': X_3d[:, 2],
            'cluster': labels_sample
        })
        
        if attack_labels:
            plot_df['attack_type'] = plot_df['cluster'].map(
                lambda c: attack_labels.get(c, f'Cluster {c}')
            )
            color_col = 'attack_type'
        else:
            color_col = 'cluster'
        
        fig = px.scatter_3d(
            plot_df,
            x='x', y='y', z='z',
            color=color_col,
            title="3D Cluster Visualization (PCA)"
        )
        
        fig.update_layout(height=700)
        
        return fig
    
    def plot_cluster_distribution(
        self, 
        labels: np.ndarray,
        attack_labels: Dict[int, str] = None
    ) -> go.Figure:
        """
        Plot cluster size distribution.
        
        Args:
            labels: Cluster labels
            attack_labels: Mapping of cluster IDs to attack names
            
        Returns:
            Plotly figure
        """
        unique, counts = np.unique(labels, return_counts=True)
        
        if attack_labels:
            names = [attack_labels.get(c, f'Cluster {c}') for c in unique]
        else:
            names = [f'Cluster {c}' for c in unique]
        
        # Sort by count
        sorted_indices = np.argsort(counts)[::-1]
        names = [names[i] for i in sorted_indices]
        counts = counts[sorted_indices]
        
        colors = [self.attack_colors.get(name, '#3498db') for name in names]
        
        fig = go.Figure(data=[
            go.Bar(
                x=names,
                y=counts,
                marker_color=colors
            )
        ])
        
        fig.update_layout(
            title="Cluster/Attack Type Distribution",
            xaxis_title="Cluster/Attack Type",
            yaxis_title="Flow Count",
            height=500,
            xaxis_tickangle=-45
        )
        
        return fig
    
    # =========================================================================
    # MODEL PERFORMANCE VISUALIZATIONS
    # =========================================================================
    
    def plot_confusion_matrix(
        self, 
        cm: np.ndarray,
        labels: List[str] = None
    ) -> go.Figure:
        """
        Plot confusion matrix heatmap.
        
        Args:
            cm: Confusion matrix array
            labels: Class labels
            
        Returns:
            Plotly figure
        """
        if labels is None:
            labels = [f'Class {i}' for i in range(len(cm))]
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale='Blues',
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 12}
        ))
        
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            height=500,
            width=600
        )
        
        return fig
    
    def plot_training_history(
        self, 
        history: Dict[str, List[float]]
    ) -> go.Figure:
        """
        Plot training history (loss and metrics over epochs).
        
        Args:
            history: Training history dictionary
            
        Returns:
            Plotly figure
        """
        fig = make_subplots(rows=1, cols=2, subplot_titles=('Loss', 'Accuracy'))
        
        epochs = list(range(1, len(history.get('loss', [])) + 1))
        
        # Loss plot
        if 'loss' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['loss'], name='Train Loss', mode='lines'),
                row=1, col=1
            )
        if 'val_loss' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['val_loss'], name='Val Loss', mode='lines'),
                row=1, col=1
            )
        
        # Accuracy plot
        if 'accuracy' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['accuracy'], name='Train Acc', mode='lines'),
                row=1, col=2
            )
        if 'val_accuracy' in history:
            fig.add_trace(
                go.Scatter(x=epochs, y=history['val_accuracy'], name='Val Acc', mode='lines'),
                row=1, col=2
            )
        
        fig.update_layout(
            title="Training History",
            height=400
        )
        
        return fig
    
    def plot_reconstruction_errors(
        self, 
        errors: np.ndarray,
        threshold: float,
        labels: np.ndarray = None
    ) -> go.Figure:
        """
        Plot autoencoder reconstruction error distribution.
        
        Args:
            errors: Reconstruction errors
            threshold: Anomaly threshold
            labels: True labels (optional)
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=errors,
            nbinsx=100,
            name='Reconstruction Error'
        ))
        
        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Threshold: {threshold:.4f}"
        )
        
        fig.update_layout(
            title="Autoencoder Reconstruction Error Distribution",
            xaxis_title="Reconstruction Error (MSE)",
            yaxis_title="Count",
            height=400
        )
        
        return fig
    
    def plot_anomaly_scores(
        self, 
        scores: np.ndarray,
        predictions: np.ndarray
    ) -> go.Figure:
        """
        Plot anomaly scores with prediction overlay.
        
        Args:
            scores: Anomaly scores
            predictions: Anomaly predictions (-1=anomaly, 1=normal)
            
        Returns:
            Plotly figure
        """
        df = pd.DataFrame({
            'index': range(len(scores)),
            'score': scores,
            'prediction': ['Anomaly' if p == -1 else 'Normal' for p in predictions]
        })
        
        fig = px.scatter(
            df,
            x='index',
            y='score',
            color='prediction',
            color_discrete_map={'Anomaly': 'red', 'Normal': 'green'},
            title="Anomaly Scores"
        )
        
        fig.update_layout(
            height=400,
            xaxis_title="Sample Index",
            yaxis_title="Anomaly Score"
        )
        
        return fig
    
    def plot_model_comparison(
        self, 
        metrics: Dict[str, Dict[str, float]]
    ) -> go.Figure:
        """
        Plot model comparison radar chart.
        
        Args:
            metrics: Dictionary of model metrics
            
        Returns:
            Plotly figure
        """
        # Extract common metrics
        metric_names = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
        
        fig = go.Figure()
        
        for model_name, model_metrics in metrics.items():
            values = [model_metrics.get(m, 0) for m in metric_names]
            values.append(values[0])  # Close the polygon
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=metric_names + [metric_names[0]],
                fill='toself',
                name=model_name
            ))
        
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Model Comparison",
            height=500
        )
        
        return fig
    
    # =========================================================================
    # COMPREHENSIVE REPORTS
    # =========================================================================
    
    def generate_eda_report(
        self, 
        df: pd.DataFrame,
        output_file: str = "eda_report.html"
    ) -> Path:
        """
        Generate comprehensive EDA report.
        
        Args:
            df: DataFrame with flow data
            output_file: Output filename
            
        Returns:
            Path to saved report
        """
        logger.info("Generating EDA report...")
        
        # Create report content
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>NIDS - Exploratory Data Analysis Report</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; background-color: #1a1a2e; color: #eee; }
                h1, h2 { color: #3498db; }
                .section { margin: 30px 0; padding: 20px; background-color: #16213e; border-radius: 10px; }
                .stats-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin: 20px 0; }
                .stat-box { background: #0f3460; padding: 20px; border-radius: 8px; text-align: center; }
                .stat-value { font-size: 24px; font-weight: bold; color: #3498db; }
                .stat-label { font-size: 14px; color: #aaa; }
                .chart-container { margin: 20px 0; }
            </style>
        </head>
        <body>
            <h1>🔍 Network Traffic Analysis - EDA Report</h1>
            <p>Generated: """ + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S") + """</p>
            
            <div class="section">
                <h2>📊 Dataset Overview</h2>
                <div class="stats-grid">
                    <div class="stat-box">
                        <div class="stat-value">""" + f"{len(df):,}" + """</div>
                        <div class="stat-label">Total Flows</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">""" + f"{len(df.columns)}" + """</div>
                        <div class="stat-label">Features</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">""" + f"{df.memory_usage(deep=True).sum() / 1e6:.1f} MB" + """</div>
                        <div class="stat-label">Memory Usage</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">""" + f"{df.isnull().sum().sum():,}" + """</div>
                        <div class="stat-label">Missing Values</div>
                    </div>
                </div>
            </div>
        """
        
        # Add visualizations
        figures = []
        
        # Protocol distribution
        fig = self.plot_protocol_distribution(df)
        figures.append(('Protocol Distribution', fig))
        
        # Feature distributions
        fig = self.plot_feature_distributions(df)
        figures.append(('Feature Distributions', fig))
        
        # Port analysis
        fig = self.plot_port_analysis(df)
        figures.append(('Port Analysis', fig))
        
        # Traffic timeline
        fig = self.plot_traffic_timeline(df)
        figures.append(('Traffic Timeline', fig))
        
        # Correlation matrix
        fig = self.plot_correlation_matrix(df)
        figures.append(('Feature Correlations', fig))
        
        for title, fig in figures:
            html_content += f"""
            <div class="section">
                <h2>{title}</h2>
                <div class="chart-container">
                    {fig.to_html(full_html=False, include_plotlyjs=False)}
                </div>
            </div>
            """
        
        html_content += """
        </body>
        </html>
        """
        
        output_path = self.output_dir / output_file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"EDA report saved to {output_path}")
        return output_path
    
    def generate_training_report(
        self, 
        training_history: Dict,
        output_file: str = "training_summary.html"
    ) -> Path:
        """
        Generate training summary report.
        
        Args:
            training_history: Training results dictionary
            output_file: Output filename
            
        Returns:
            Path to saved report
        """
        logger.info("Generating training report...")
        
        html_content = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>NIDS - Training Summary Report</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; background-color: #1a1a2e; color: #eee; }
                h1, h2, h3 { color: #3498db; }
                .section { margin: 30px 0; padding: 20px; background-color: #16213e; border-radius: 10px; }
                .metrics-table { width: 100%; border-collapse: collapse; margin: 20px 0; }
                .metrics-table th, .metrics-table td { padding: 12px; text-align: left; border-bottom: 1px solid #0f3460; }
                .metrics-table th { background-color: #0f3460; }
                .metric-good { color: #2ecc71; }
                .metric-warning { color: #f39c12; }
                .metric-bad { color: #e74c3c; }
                .chart-container { margin: 20px 0; }
            </style>
        </head>
        <body>
            <h1>🎯 Model Training Summary Report</h1>
            <p>Generated: """ + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S") + """</p>
        """
        
        # Model metrics table
        html_content += """
            <div class="section">
                <h2>📈 Model Performance Metrics</h2>
                <table class="metrics-table">
                    <tr>
                        <th>Model</th>
                        <th>Type</th>
                        <th>Key Metric</th>
                        <th>Value</th>
                    </tr>
        """
        
        for model_name, data in training_history.items():
            metrics = data.get('metrics', {})
            model_type = 'Clustering' if model_name in ['kmeans', 'dbscan', 'gmm', 'isolation_forest'] else 'Deep Learning'
            
            # Get primary metric
            if 'silhouette_score' in metrics:
                key_metric, value = 'Silhouette Score', metrics['silhouette_score']
            elif 'accuracy' in metrics:
                key_metric, value = 'Accuracy', metrics['accuracy']
            elif 'anomaly_ratio' in metrics:
                key_metric, value = 'Anomaly Ratio', metrics['anomaly_ratio']
            else:
                key_metric, value = 'N/A', 0
            
            html_content += f"""
                    <tr>
                        <td><strong>{model_name}</strong></td>
                        <td>{model_type}</td>
                        <td>{key_metric}</td>
                        <td>{f"{value:.4f}" if isinstance(value, float) else value}</td>
                    </tr>
            """
        
        html_content += """
                </table>
            </div>
        """
        
        # Add training history plots for deep learning models
        for model_name, data in training_history.items():
            if 'history' in data and data['history']:
                history = data['history']
                fig = self.plot_training_history(history)
                
                html_content += f"""
            <div class="section">
                <h2>{model_name.upper()} Training History</h2>
                <div class="chart-container">
                    {fig.to_html(full_html=False, include_plotlyjs=False)}
                </div>
            </div>
                """
        
        html_content += """
        </body>
        </html>
        """
        
        output_path = self.output_dir / output_file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Training report saved to {output_path}")
        return output_path


if __name__ == "__main__":
    # Example usage
    import numpy as np
    
    visualizer = Visualizer("config.yaml")
    
    # Generate sample data
    np.random.seed(42)
    X = np.random.randn(1000, 50)
    labels = np.random.randint(0, 5, 1000)
    
    # Create cluster visualization
    fig = visualizer.plot_clusters_2d(X, labels, method='pca')
    visualizer.save_html(fig, "test_clusters.html")
    
    print("Visualization test complete!")

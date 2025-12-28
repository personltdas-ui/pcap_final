"""
Feature Engineering Module
==========================
Comprehensive feature engineering for network flow data including
statistical transformations, encoding, and advanced feature computation.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, RobustScaler
from tqdm import tqdm
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature engineering class for network flow data.
    
    Features:
    - Statistical feature computation
    - Entropy calculation
    - Time-based features
    - Protocol encoding
    - IP/Port feature engineering
    - Feature scaling and normalization
    """
    
    # Numerical columns for scaling
    NUMERICAL_COLS = [
        'bidirectional_duration_ms', 'bidirectional_packets', 'bidirectional_bytes',
        'src2dst_packets', 'src2dst_bytes', 'src2dst_duration_ms',
        'dst2src_packets', 'dst2src_bytes', 'dst2src_duration_ms',
        'bidirectional_min_ps', 'bidirectional_mean_ps', 'bidirectional_stddev_ps', 'bidirectional_max_ps',
        'src2dst_min_ps', 'src2dst_mean_ps', 'src2dst_stddev_ps', 'src2dst_max_ps',
        'dst2src_min_ps', 'dst2src_mean_ps', 'dst2src_stddev_ps', 'dst2src_max_ps',
        'bidirectional_min_piat_ms', 'bidirectional_mean_piat_ms', 'bidirectional_stddev_piat_ms', 'bidirectional_max_piat_ms',
    ]
    
    # TCP Flag columns
    FLAG_COLS = [
        'bidirectional_syn_packets', 'bidirectional_ack_packets',
        'bidirectional_fin_packets', 'bidirectional_rst_packets',
        'bidirectional_psh_packets', 'bidirectional_urg_packets',
        'bidirectional_cwr_packets', 'bidirectional_ece_packets',
        'src2dst_syn_packets', 'src2dst_ack_packets',
        'src2dst_fin_packets', 'src2dst_rst_packets',
        'dst2src_syn_packets', 'dst2src_ack_packets',
        'dst2src_fin_packets', 'dst2src_rst_packets',
    ]
    
    # Well-known ports for categorization
    WELL_KNOWN_PORTS = {
        20: 'ftp-data', 21: 'ftp', 22: 'ssh', 23: 'telnet', 25: 'smtp',
        53: 'dns', 67: 'dhcp', 68: 'dhcp', 80: 'http', 110: 'pop3',
        123: 'ntp', 143: 'imap', 161: 'snmp', 443: 'https', 445: 'smb',
        993: 'imaps', 995: 'pop3s', 1433: 'mssql', 1521: 'oracle',
        3306: 'mysql', 3389: 'rdp', 5432: 'postgresql', 5900: 'vnc',
        6379: 'redis', 6667: 'irc', 8080: 'http-alt', 8443: 'https-alt',
        27017: 'mongodb',
    }
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the feature engineer.
        
        Args:
            config_path: Path to the configuration file
        """
        self.config = self._load_config(config_path)
        self.scalers: Dict[str, object] = {}
        self.encoders: Dict[str, LabelEncoder] = {}
        self.feature_names: List[str] = []
        self.attack_categories = self._load_attack_categories()
        
        # Create models directory if not exists
        self.scalers_dir = Path(self.config['data'].get('model_inputs_dir', 'models/scalers'))
        self.scalers_dir.mkdir(parents=True, exist_ok=True)
        
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _load_attack_categories(self) -> Dict:
        """Load attack categories from config."""
        categories = {}
        for attack in self.config.get('attack_categories', []):
            categories[attack['id']] = {
                'name': attack['name'],
                'category': attack['category'],
                'indicators': attack.get('indicators', [])
            }
        return categories
    
    def engineer_features(
        self, 
        df: pd.DataFrame,
        include_advanced: bool = True
    ) -> pd.DataFrame:
        """
        Apply all feature engineering transforms.
        
        Args:
            df: Input DataFrame with raw flow data
            include_advanced: Whether to include advanced features
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Starting feature engineering...")
        df = df.copy()
        
        # Basic preprocessing
        df = self._handle_missing_values(df)
        df = self._encode_categorical(df)
        
        # Compute derived features
        df = self._compute_rate_features(df)
        df = self._compute_ratio_features(df)
        df = self._compute_flag_features(df)
        
        if include_advanced:
            df = self._compute_port_features(df)
            df = self._compute_timing_features(df)
            df = self._compute_entropy_features(df)
        
        # Select final features
        df = self._select_model_features(df)
        
        logger.info(f"Feature engineering complete. Shape: {df.shape}")
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset."""
        # Fill numerical columns with 0
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        # Fill categorical columns with 'unknown'
        cat_cols = df.select_dtypes(include=['object']).columns
        df[cat_cols] = df[cat_cols].fillna('unknown')
        
        # Replace infinities
        df = df.replace([np.inf, -np.inf], 0)
        
        return df
    
    def _encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables."""
        
        # Protocol encoding (one-hot style)
        if 'protocol' in df.columns:
            df['is_tcp'] = (df['protocol'] == 6).astype(int)
            df['is_udp'] = (df['protocol'] == 17).astype(int)
            df['is_icmp'] = (df['protocol'] == 1).astype(int)
            df['is_other_protocol'] = (~df['protocol'].isin([1, 6, 17])).astype(int)
        
        # Application name encoding
        if 'application_name' in df.columns:
            encoder = LabelEncoder()
            df['application_encoded'] = encoder.fit_transform(df['application_name'].astype(str))
            self.encoders['application_name'] = encoder
        
        # Application category encoding
        if 'application_category_name' in df.columns:
            encoder = LabelEncoder()
            df['app_category_encoded'] = encoder.fit_transform(
                df['application_category_name'].astype(str)
            )
            self.encoders['application_category_name'] = encoder
        
        return df
    
    def _compute_rate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rate-based features."""
        
        # Avoid division by zero
        duration_sec = df['bidirectional_duration_ms'].clip(lower=1) / 1000
        
        # Bytes per second
        df['bytes_per_second'] = df['bidirectional_bytes'] / duration_sec
        df['src2dst_bytes_per_second'] = df.get('src2dst_bytes', 0) / duration_sec
        df['dst2src_bytes_per_second'] = df.get('dst2src_bytes', 0) / duration_sec
        
        # Packets per second
        df['packets_per_second'] = df['bidirectional_packets'] / duration_sec
        df['src2dst_packets_per_second'] = df.get('src2dst_packets', 0) / duration_sec
        df['dst2src_packets_per_second'] = df.get('dst2src_packets', 0) / duration_sec
        
        return df
    
    def _compute_ratio_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute ratio-based features."""
        
        # Bytes ratio (src2dst / total)
        total_bytes = df['bidirectional_bytes'].clip(lower=1)
        df['src2dst_bytes_ratio'] = df.get('src2dst_bytes', 0) / total_bytes
        df['dst2src_bytes_ratio'] = df.get('dst2src_bytes', 0) / total_bytes
        
        # Packets ratio
        total_packets = df['bidirectional_packets'].clip(lower=1)
        df['src2dst_packets_ratio'] = df.get('src2dst_packets', 0) / total_packets
        df['dst2src_packets_ratio'] = df.get('dst2src_packets', 0) / total_packets
        
        # Average packet size
        df['avg_packet_size'] = df['bidirectional_bytes'] / total_packets
        
        # Request/Response ratio (bytes)
        dst2src_bytes = df.get('dst2src_bytes', pd.Series([0]*len(df))).clip(lower=1)
        df['bytes_imbalance'] = df.get('src2dst_bytes', 0) / dst2src_bytes
        
        return df
    
    def _compute_flag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute TCP flag-based features."""
        
        total_packets = df['bidirectional_packets'].clip(lower=1)
        
        # Flag ratios
        if 'bidirectional_syn_packets' in df.columns:
            df['syn_ratio'] = df['bidirectional_syn_packets'] / total_packets
        
        if 'bidirectional_ack_packets' in df.columns:
            df['ack_ratio'] = df['bidirectional_ack_packets'] / total_packets
        
        if 'bidirectional_fin_packets' in df.columns:
            df['fin_ratio'] = df['bidirectional_fin_packets'] / total_packets
        
        if 'bidirectional_rst_packets' in df.columns:
            df['rst_ratio'] = df['bidirectional_rst_packets'] / total_packets
        
        if 'bidirectional_psh_packets' in df.columns:
            df['psh_ratio'] = df['bidirectional_psh_packets'] / total_packets
        
        # SYN-ACK ratio (indicator of connection establishment patterns)
        if 'bidirectional_syn_packets' in df.columns and 'bidirectional_ack_packets' in df.columns:
            ack_packets = df['bidirectional_ack_packets'].clip(lower=1)
            df['syn_ack_ratio'] = df['bidirectional_syn_packets'] / ack_packets
        
        # Pure SYN (SYN without ACK) - potential SYN scan indicator
        if 'bidirectional_syn_packets' in df.columns and 'bidirectional_ack_packets' in df.columns:
            df['pure_syn_indicator'] = (
                (df['bidirectional_syn_packets'] > 0) & 
                (df['bidirectional_ack_packets'] == 0)
            ).astype(int)
        
        return df
    
    def _compute_port_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute port-based features."""
        
        # Source port features
        if 'src_port' in df.columns:
            df['src_port_is_privileged'] = (df['src_port'] < 1024).astype(int)
            df['src_port_is_ephemeral'] = (df['src_port'] >= 49152).astype(int)
            df['src_port_is_well_known'] = df['src_port'].isin(self.WELL_KNOWN_PORTS.keys()).astype(int)
        
        # Destination port features
        if 'dst_port' in df.columns:
            df['dst_port_is_privileged'] = (df['dst_port'] < 1024).astype(int)
            df['dst_port_is_ephemeral'] = (df['dst_port'] >= 49152).astype(int)
            df['dst_port_is_well_known'] = df['dst_port'].isin(self.WELL_KNOWN_PORTS.keys()).astype(int)
            
            # Common service port indicators
            df['is_http'] = df['dst_port'].isin([80, 8080, 8000]).astype(int)
            df['is_https'] = df['dst_port'].isin([443, 8443]).astype(int)
            df['is_dns'] = (df['dst_port'] == 53).astype(int)
            df['is_ssh'] = (df['dst_port'] == 22).astype(int)
            df['is_ftp'] = df['dst_port'].isin([20, 21]).astype(int)
            df['is_smb'] = (df['dst_port'] == 445).astype(int)
            df['is_dhcp'] = df['dst_port'].isin([67, 68]).astype(int)
            df['is_ntp'] = (df['dst_port'] == 123).astype(int)
        
        return df
    
    def _compute_timing_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute time-based features."""
        
        # Flow start time features
        if 'bidirectional_first_seen_ms' in df.columns:
            # Convert to datetime
            start_time = pd.to_datetime(df['bidirectional_first_seen_ms'], unit='ms', errors='coerce')
            
            # Hour of day (cyclical encoding)
            hour = start_time.dt.hour
            df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
            df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
            
            # Day of week (cyclical encoding)
            day = start_time.dt.dayofweek
            df['day_sin'] = np.sin(2 * np.pi * day / 7)
            df['day_cos'] = np.cos(2 * np.pi * day / 7)
            
            # Is weekend
            df['is_weekend'] = start_time.dt.dayofweek.isin([5, 6]).astype(int)
            
            # Is business hours (9 AM - 5 PM)
            df['is_business_hours'] = ((hour >= 9) & (hour <= 17)).astype(int)
        
        # Inter-arrival time features
        if 'bidirectional_mean_piat_ms' in df.columns:
            df['piat_variance'] = df['bidirectional_stddev_piat_ms'] ** 2
            
            # Coefficient of variation for packet inter-arrival time
            mean_piat = df['bidirectional_mean_piat_ms'].clip(lower=0.001)
            df['piat_cv'] = df['bidirectional_stddev_piat_ms'] / mean_piat
        
        return df
    
    def _compute_entropy_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute entropy-based features."""
        
        # Port entropy (diversity of ports used)
        # For individual flows, we use port value as proxy
        if 'src_port' in df.columns:
            # Normalized port value (as entropy proxy)
            df['src_port_normalized'] = df['src_port'] / 65535
        
        if 'dst_port' in df.columns:
            df['dst_port_normalized'] = df['dst_port'] / 65535
        
        # Packet size entropy proxy (based on variance)
        if 'bidirectional_stddev_ps' in df.columns and 'bidirectional_mean_ps' in df.columns:
            mean_ps = df['bidirectional_mean_ps'].clip(lower=1)
            df['packet_size_cv'] = df['bidirectional_stddev_ps'] / mean_ps
        
        # Bytes per packet variation (can indicate encrypted vs plaintext)
        if 'bidirectional_min_ps' in df.columns and 'bidirectional_max_ps' in df.columns:
            min_ps = df['bidirectional_min_ps'].clip(lower=1)
            df['packet_size_range_ratio'] = df['bidirectional_max_ps'] / min_ps
        
        return df
    
    def _select_model_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select and order features for model input."""
        
        # Define feature groups
        identifier_cols = ['id', 'src_ip', 'dst_ip', 'source_file']
        
        # All numeric features for modeling
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove identifiers and timestamps from features
        exclude_cols = [
            'id', 'expiration_id', 
            'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms',
            'src2dst_first_seen_ms', 'src2dst_last_seen_ms',
            'dst2src_first_seen_ms', 'dst2src_last_seen_ms',
        ]
        
        feature_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        # Store feature names
        self.feature_names = feature_cols
        
        # Keep identifiers and features
        keep_cols = [col for col in identifier_cols if col in df.columns] + feature_cols
        
        return df[keep_cols]
    
    def scale_features(
        self, 
        df: pd.DataFrame,
        method: str = 'robust',
        fit: bool = True
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Scale numerical features.
        
        Args:
            df: DataFrame with features
            method: Scaling method ('standard', 'minmax', 'robust')
            fit: Whether to fit the scaler or use existing
            
        Returns:
            Tuple of (DataFrame with identifiers, scaled feature array)
        """
        # Separate identifiers and features
        identifier_cols = ['id', 'src_ip', 'dst_ip', 'source_file']
        id_cols = [col for col in identifier_cols if col in df.columns]
        feature_cols = [col for col in df.columns if col not in identifier_cols]
        
        identifiers_df = df[id_cols] if id_cols else pd.DataFrame()
        features = df[feature_cols].values
        
        # Select scaler
        if method == 'standard':
            scaler_class = StandardScaler
        elif method == 'minmax':
            scaler_class = MinMaxScaler
        else:
            scaler_class = RobustScaler
        
        if fit:
            scaler = scaler_class()
            scaled_features = scaler.fit_transform(features)
            self.scalers[method] = scaler
            
            # Save scaler
            scaler_path = self.scalers_dir / f'scaler_{method}.joblib'
            joblib.dump(scaler, scaler_path)
            logger.info(f"Saved scaler to {scaler_path}")
        else:
            if method not in self.scalers:
                # Try to load from file
                scaler_path = self.scalers_dir / f'scaler_{method}.joblib'
                if scaler_path.exists():
                    self.scalers[method] = joblib.load(scaler_path)
                else:
                    raise ValueError(f"No fitted scaler found for method: {method}")
            
            scaled_features = self.scalers[method].transform(features)
        
        # Create scaled DataFrame
        scaled_df = pd.DataFrame(scaled_features, columns=feature_cols, index=df.index)
        
        if not identifiers_df.empty:
            scaled_df = pd.concat([identifiers_df.reset_index(drop=True), 
                                   scaled_df.reset_index(drop=True)], axis=1)
        
        self.feature_names = feature_cols
        
        return scaled_df, scaled_features
    
    def get_feature_matrix(
        self, 
        df: pd.DataFrame,
        exclude_identifiers: bool = True
    ) -> np.ndarray:
        """
        Get numpy array of features for model training.
        
        Args:
            df: DataFrame with features
            exclude_identifiers: Whether to exclude identifier columns
            
        Returns:
            Numpy array of features
        """
        identifier_cols = ['id', 'src_ip', 'dst_ip', 'source_file']
        
        if exclude_identifiers:
            feature_cols = [col for col in df.columns if col not in identifier_cols]
        else:
            feature_cols = df.columns.tolist()
        
        return df[feature_cols].values
    
    def save_engineered_features(
        self, 
        df: pd.DataFrame, 
        filename: str = "engineered_features.parquet"
    ) -> Path:
        """Save engineered features to parquet."""
        output_path = Path(self.config['data']['model_inputs_dir']) / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved engineered features to {output_path}")
        
        return output_path
    
    def get_attack_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute attack indicator features based on known patterns.
        
        Args:
            df: DataFrame with flow features
            
        Returns:
            DataFrame with attack indicator columns
        """
        indicators = pd.DataFrame(index=df.index)
        
        # TCP SYN Flood indicators
        indicators['syn_flood_indicator'] = (
            (df.get('syn_ratio', 0) > 0.8) & 
            (df.get('ack_ratio', 0) < 0.1) &
            (df.get('packets_per_second', 0) > 100)
        ).astype(float)
        
        # UDP Flood indicators
        indicators['udp_flood_indicator'] = (
            (df.get('is_udp', 0) == 1) & 
            (df.get('packets_per_second', 0) > 1000)
        ).astype(float)
        
        # Port scan indicators
        indicators['port_scan_indicator'] = (
            (df.get('bidirectional_packets', 0) <= 4) &
            (df.get('syn_ratio', 0) > 0.5) &
            (df.get('bidirectional_bytes', 0) < 500)
        ).astype(float)
        
        # Brute force indicators (short repeated sessions)
        indicators['brute_force_indicator'] = (
            (df.get('is_ssh', 0) == 1) | (df.get('is_ftp', 0) == 1) &
            (df.get('bidirectional_duration_ms', 0) < 5000) &
            (df.get('rst_ratio', 0) > 0.3)
        ).astype(float)
        
        # Beaconing indicator (regular intervals)
        indicators['beaconing_indicator'] = (
            (df.get('piat_cv', float('inf')) < 0.1) &  # Low variance in timing
            (df.get('bidirectional_packets', 0) > 10) &
            (df.get('bytes_imbalance', 1) < 0.2)  # Small outbound, large inbound
        ).astype(float)
        
        # DNS tunneling indicator
        indicators['dns_tunnel_indicator'] = (
            (df.get('is_dns', 0) == 1) & 
            (df.get('bidirectional_bytes', 0) > 1000) &  # Unusually large DNS
            (df.get('bidirectional_packets', 0) > 20)
        ).astype(float)
        
        # Data exfiltration indicator
        indicators['exfiltration_indicator'] = (
            (df.get('src2dst_bytes_ratio', 0) > 0.9) &  # Most traffic outbound
            (df.get('bidirectional_bytes', 0) > 100000) &
            (~df.get('is_http', 0).astype(bool)) &
            (~df.get('is_https', 0).astype(bool))
        ).astype(float)
        
        # Slowloris indicator
        indicators['slowloris_indicator'] = (
            ((df.get('is_http', 0) == 1) | (df.get('is_https', 0) == 1)) &
            (df.get('bidirectional_duration_ms', 0) > 60000) &  # Long duration
            (df.get('bytes_per_second', 0) < 100)  # Very slow
        ).astype(float)
        
        return indicators


if __name__ == "__main__":
    # Example usage
    from data_processing import DataLoader
    
    # Load processed data
    loader = DataLoader("config.yaml")
    df = loader.load_processed_data()
    
    # Engineer features
    engineer = FeatureEngineer("config.yaml")
    engineered_df = engineer.engineer_features(df)
    
    # Scale features
    scaled_df, feature_matrix = engineer.scale_features(engineered_df)
    
    # Save
    engineer.save_engineered_features(scaled_df)
    
    print(f"Feature matrix shape: {feature_matrix.shape}")
    print(f"Feature names: {engineer.feature_names[:10]}...")

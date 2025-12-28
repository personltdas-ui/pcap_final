"""
NFStream-based PCAP Processing Module
=====================================
Handles large-scale PCAP file processing using NFStream with
memory-efficient batching and comprehensive feature extraction.
"""

import os
import gc
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Generator
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

try:
    from nfstream import NFStreamer
except ImportError:
    raise ImportError("NFStream is required. Install with: pip install nfstream")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ProcessingStats:
    """Statistics for PCAP processing."""
    total_files: int = 0
    processed_files: int = 0
    total_flows: int = 0
    total_bytes_processed: int = 0
    processing_time_seconds: float = 0.0
    errors: List[str] = field(default_factory=list)


class NFStreamProcessor:
    """
    NFStream-based PCAP processor for large-scale network traffic analysis.
    
    Features:
    - Efficient batch processing for memory management
    - Comprehensive flow feature extraction
    - Progress tracking with tqdm
    - Parquet output for fast I/O
    """
    
    # Comprehensive NFStream features to extract
    NFSTREAM_FEATURES = [
        # Identifiers
        'id', 'expiration_id',
        # IP and Port information
        'src_ip', 'src_mac', 'src_oui', 'src_port',
        'dst_ip', 'dst_mac', 'dst_oui', 'dst_port',
        # Protocol information
        'protocol', 'ip_version', 'vlan_id', 'tunnel_id',
        # Bidirectional statistics
        'bidirectional_first_seen_ms', 'bidirectional_last_seen_ms',
        'bidirectional_duration_ms', 'bidirectional_packets',
        'bidirectional_bytes',
        # Source to Destination
        'src2dst_first_seen_ms', 'src2dst_last_seen_ms',
        'src2dst_duration_ms', 'src2dst_packets', 'src2dst_bytes',
        # Destination to Source
        'dst2src_first_seen_ms', 'dst2src_last_seen_ms',
        'dst2src_duration_ms', 'dst2src_packets', 'dst2src_bytes',
        # Application layer
        'application_name', 'application_category_name',
        'application_is_guessed', 'application_confidence',
        # Requested/Content info
        'requested_server_name', 'client_fingerprint', 'server_fingerprint',
        'user_agent', 'content_type',
    ]
    
    # Statistical features (when statistical_analysis=True)
    STATISTICAL_FEATURES = [
        # Packet size statistics
        'bidirectional_min_ps', 'bidirectional_mean_ps',
        'bidirectional_stddev_ps', 'bidirectional_max_ps',
        'src2dst_min_ps', 'src2dst_mean_ps',
        'src2dst_stddev_ps', 'src2dst_max_ps',
        'dst2src_min_ps', 'dst2src_mean_ps',
        'dst2src_stddev_ps', 'dst2src_max_ps',
        # Packet inter-arrival time statistics
        'bidirectional_min_piat_ms', 'bidirectional_mean_piat_ms',
        'bidirectional_stddev_piat_ms', 'bidirectional_max_piat_ms',
        'src2dst_min_piat_ms', 'src2dst_mean_piat_ms',
        'src2dst_stddev_piat_ms', 'src2dst_max_piat_ms',
        'dst2src_min_piat_ms', 'dst2src_mean_piat_ms',
        'dst2src_stddev_piat_ms', 'dst2src_max_piat_ms',
        # TCP flags
        'bidirectional_syn_packets', 'bidirectional_cwr_packets',
        'bidirectional_ece_packets', 'bidirectional_urg_packets',
        'bidirectional_ack_packets', 'bidirectional_psh_packets',
        'bidirectional_rst_packets', 'bidirectional_fin_packets',
        'src2dst_syn_packets', 'src2dst_cwr_packets',
        'src2dst_ece_packets', 'src2dst_urg_packets',
        'src2dst_ack_packets', 'src2dst_psh_packets',
        'src2dst_rst_packets', 'src2dst_fin_packets',
        'dst2src_syn_packets', 'dst2src_cwr_packets',
        'dst2src_ece_packets', 'dst2src_urg_packets',
        'dst2src_ack_packets', 'dst2src_psh_packets',
        'dst2src_rst_packets', 'dst2src_fin_packets',
    ]
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the NFStream processor.
        
        Args:
            config_path: Path to the configuration YAML file
        """
        self.config = self._load_config(config_path)
        self.stats = ProcessingStats()
        
        # Setup directories
        self.raw_dir = Path(self.config['data']['raw_dir'])
        self.processed_dir = Path(self.config['data']['processed_dir'])
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Processing settings
        proc_config = self.config.get('processing', {})
        self.batch_size = proc_config.get('batch_size', 10000)
        self.statistical_analysis = proc_config.get('statistical_analysis', True)
        self.n_dissections = proc_config.get('n_dissections', 20)
        self.accounting_mode = proc_config.get('accounting_mode', 3)
        
        logger.info(f"NFStreamProcessor initialized with batch_size={self.batch_size}")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def get_pcap_files(self) -> List[Path]:
        """Get all PCAP files from the raw directory."""
        pcap_extensions = ['.pcap', '.pcapng', '.cap']
        files = []
        
        for ext in pcap_extensions:
            files.extend(self.raw_dir.glob(f'*{ext}'))
            files.extend(self.raw_dir.glob(f'**/*{ext}'))
        
        # Sort by file size (process smaller files first)
        files = sorted(set(files), key=lambda x: x.stat().st_size)
        
        logger.info(f"Found {len(files)} PCAP files to process")
        return files
    
    def _extract_flows_from_pcap(self, pcap_path: Path) -> Generator[Dict, None, None]:
        """
        Extract flows from a single PCAP file using NFStream.
        
        Args:
            pcap_path: Path to the PCAP file
            
        Yields:
            Dictionary containing flow features
        """
        try:
            streamer = NFStreamer(
                source=str(pcap_path),
                statistical_analysis=self.statistical_analysis,
                n_dissections=self.n_dissections,
                accounting_mode=self.accounting_mode,
            )
            
            for flow in streamer:
                flow_dict = {}
                
                # Extract basic features
                for feature in self.NFSTREAM_FEATURES:
                    if hasattr(flow, feature):
                        flow_dict[feature] = getattr(flow, feature)
                
                # Extract statistical features if enabled
                if self.statistical_analysis:
                    for feature in self.STATISTICAL_FEATURES:
                        if hasattr(flow, feature):
                            flow_dict[feature] = getattr(flow, feature)
                
                # Add source file information
                flow_dict['source_file'] = pcap_path.name
                
                yield flow_dict
                
        except Exception as e:
            logger.error(f"Error processing {pcap_path}: {str(e)}")
            self.stats.errors.append(f"{pcap_path.name}: {str(e)}")
    
    def process_single_pcap(
        self, 
        pcap_path: Path,
        save_intermediate: bool = True
    ) -> pd.DataFrame:
        """
        Process a single PCAP file and return DataFrame.
        
        Args:
            pcap_path: Path to the PCAP file
            save_intermediate: Whether to save intermediate parquet file
            
        Returns:
            DataFrame containing all extracted flows
        """
        logger.info(f"Processing: {pcap_path.name}")
        file_size = pcap_path.stat().st_size / (1024**3)  # Size in GB
        logger.info(f"File size: {file_size:.2f} GB")
        
        flows = []
        batch_count = 0
        
        # Use tqdm for progress
        with tqdm(desc=f"Extracting flows from {pcap_path.name}", unit=" flows") as pbar:
            for flow_dict in self._extract_flows_from_pcap(pcap_path):
                flows.append(flow_dict)
                pbar.update(1)
                
                # Batch save to manage memory
                if len(flows) >= self.batch_size:
                    batch_count += 1
                    if save_intermediate:
                        self._save_batch(flows, pcap_path.stem, batch_count)
                    flows = []
                    gc.collect()
        
        # Save remaining flows
        if flows:
            batch_count += 1
            if save_intermediate:
                self._save_batch(flows, pcap_path.stem, batch_count)
        
        # Load and combine all batches
        if save_intermediate and batch_count > 0:
            df = self._load_all_batches(pcap_path.stem, batch_count)
        else:
            df = pd.DataFrame(flows)
        
        self.stats.processed_files += 1
        self.stats.total_flows += len(df)
        self.stats.total_bytes_processed += pcap_path.stat().st_size
        
        logger.info(f"Extracted {len(df)} flows from {pcap_path.name}")
        return df
    
    def _save_batch(self, flows: List[Dict], file_stem: str, batch_num: int) -> None:
        """Save a batch of flows to parquet."""
        df = pd.DataFrame(flows)
        batch_path = self.processed_dir / f"{file_stem}_batch_{batch_num:04d}.parquet"
        df.to_parquet(batch_path, index=False, compression='snappy')
        logger.debug(f"Saved batch {batch_num} to {batch_path}")
    
    def _load_all_batches(self, file_stem: str, total_batches: int) -> pd.DataFrame:
        """Load and combine all batch files."""
        dfs = []
        for i in range(1, total_batches + 1):
            batch_path = self.processed_dir / f"{file_stem}_batch_{i:04d}.parquet"
            if batch_path.exists():
                dfs.append(pd.read_parquet(batch_path))
        
        if dfs:
            combined = pd.concat(dfs, ignore_index=True)
            
            # Save combined file
            combined_path = self.processed_dir / f"{file_stem}_combined.parquet"
            combined.to_parquet(combined_path, index=False, compression='snappy')
            
            # Clean up batch files
            for i in range(1, total_batches + 1):
                batch_path = self.processed_dir / f"{file_stem}_batch_{i:04d}.parquet"
                if batch_path.exists():
                    batch_path.unlink()
            
            return combined
        
        return pd.DataFrame()
    
    def process_all(self, merge_final: bool = True) -> pd.DataFrame:
        """
        Process all PCAP files in the raw directory.
        
        Args:
            merge_final: Whether to merge all processed files into one
            
        Returns:
            Combined DataFrame of all processed flows
        """
        start_time = datetime.now()
        pcap_files = self.get_pcap_files()
        self.stats.total_files = len(pcap_files)
        
        if not pcap_files:
            logger.warning("No PCAP files found in raw directory")
            return pd.DataFrame()
        
        all_dfs = []
        
        for pcap_path in tqdm(pcap_files, desc="Processing PCAP files"):
            try:
                df = self.process_single_pcap(pcap_path)
                if len(df) > 0:
                    all_dfs.append(df)
            except Exception as e:
                logger.error(f"Failed to process {pcap_path}: {str(e)}")
                self.stats.errors.append(f"{pcap_path.name}: {str(e)}")
                continue
            
            # Force garbage collection
            gc.collect()
        
        self.stats.processing_time_seconds = (datetime.now() - start_time).total_seconds()
        
        if merge_final and all_dfs:
            logger.info("Merging all processed data...")
            final_df = pd.concat(all_dfs, ignore_index=True)
            
            # Save final merged file
            final_path = self.processed_dir / "all_flows_combined.parquet"
            final_df.to_parquet(final_path, index=False, compression='snappy')
            logger.info(f"Saved combined data to {final_path}")
            
            self._print_stats()
            return final_df
        
        self._print_stats()
        return pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    
    def _print_stats(self) -> None:
        """Print processing statistics."""
        logger.info("\n" + "="*50)
        logger.info("PCAP PROCESSING COMPLETE")
        logger.info("="*50)
        logger.info(f"Total files: {self.stats.total_files}")
        logger.info(f"Processed files: {self.stats.processed_files}")
        logger.info(f"Total flows extracted: {self.stats.total_flows:,}")
        logger.info(f"Total data processed: {self.stats.total_bytes_processed / (1024**3):.2f} GB")
        logger.info(f"Processing time: {self.stats.processing_time_seconds:.2f} seconds")
        
        if self.stats.errors:
            logger.warning(f"Errors encountered: {len(self.stats.errors)}")
            for error in self.stats.errors[:5]:
                logger.warning(f"  - {error}")


class DataLoader:
    """
    Utility class for loading processed data.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the data loader."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.processed_dir = Path(self.config['data']['processed_dir'])
    
    def load_processed_data(self, filename: str = "all_flows_combined.parquet") -> pd.DataFrame:
        """
        Load processed data from parquet file.
        
        Args:
            filename: Name of the parquet file to load
            
        Returns:
            DataFrame containing the processed flows
        """
        file_path = self.processed_dir / filename
        
        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        logger.info(f"Loading data from {file_path}")
        df = pd.read_parquet(file_path)
        logger.info(f"Loaded {len(df):,} flows with {len(df.columns)} features")
        
        return df
    
    def load_all_processed_files(self) -> pd.DataFrame:
        """Load and combine all parquet files in the processed directory."""
        parquet_files = list(self.processed_dir.glob("*.parquet"))
        
        if not parquet_files:
            raise FileNotFoundError("No parquet files found in processed directory")
        
        dfs = []
        for f in tqdm(parquet_files, desc="Loading parquet files"):
            dfs.append(pd.read_parquet(f))
        
        combined = pd.concat(dfs, ignore_index=True)
        logger.info(f"Loaded {len(combined):,} total flows from {len(parquet_files)} files")
        
        return combined
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        Generate summary statistics for the loaded data.
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary containing summary statistics
        """
        summary = {
            'total_flows': len(df),
            'total_features': len(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024**2),
            'numeric_features': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_features': len(df.select_dtypes(include=['object']).columns),
            'missing_values': df.isnull().sum().sum(),
            'duplicate_rows': df.duplicated().sum(),
        }
        
        # Protocol distribution
        if 'protocol' in df.columns:
            summary['protocol_distribution'] = df['protocol'].value_counts().to_dict()
        
        # Time range
        if 'bidirectional_first_seen_ms' in df.columns:
            summary['time_range'] = {
                'start': pd.to_datetime(df['bidirectional_first_seen_ms'].min(), unit='ms'),
                'end': pd.to_datetime(df['bidirectional_last_seen_ms'].max(), unit='ms'),
            }
        
        return summary


if __name__ == "__main__":
    # Example usage
    processor = NFStreamProcessor("config.yaml")
    df = processor.process_all()
    
    if len(df) > 0:
        loader = DataLoader("config.yaml")
        summary = loader.get_data_summary(df)
        print("\nData Summary:")
        for key, value in summary.items():
            print(f"  {key}: {value}")

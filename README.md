# Network Intrusion Detection System (NIDS)

A complete, production-ready Machine Learning pipeline for network traffic analysis and intrusion detection using unsupervised and deep learning approaches.

## 🎯 Features

- **NFStream-based PCAP Processing**: Efficient extraction of network flow features from large PCAP files (50GB+)
- **Unsupervised Learning**: K-Means, DBSCAN, GMM, and Isolation Forest for anomaly detection
- **Deep Learning Models**: Autoencoder, LSTM, and 1D-CNN for pattern detection
- **50 Attack Categories**: Comprehensive classification including DDoS, port scanning, brute force, and more
- **Interactive Dashboards**: Professional HTML dashboards with Plotly visualizations
- **Inference Pipeline**: Analyze new PCAP files with trained models

## 📁 Project Structure

```
pcap_final/
├── data/
│   ├── raw/                    # Place PCAP files here
│   ├── processed/              # Processed Parquet files
│   └── model_inputs/           # Prepared training data
├── models/
│   ├── clustering/             # K-Means, DBSCAN, GMM, Isolation Forest
│   ├── deep_learning/          # Autoencoder, LSTM, CNN
│   └── model_registry.json     # Model metadata
├── src/
│   ├── data_processing.py      # NFStream PCAP processor
│   ├── feature_engineering.py  # Feature extraction
│   ├── models.py               # ML/DL model definitions
│   ├── training.py             # Training pipeline
│   ├── inference.py            # Prediction pipeline
│   └── visualization.py        # Visualization utilities
├── dashboards/
│   ├── overview.html           # Main traffic overview
│   ├── detailed_analysis.html  # Flow-level inspection
│   └── model_performance.html  # Model comparison
├── reports/                    # Generated reports
├── config.yaml                 # Configuration
├── requirements.txt            # Dependencies
└── run_analysis.py             # Main entry point
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Place PCAP Files

Copy your PCAP files to `data/raw/`:
```bash
cp /path/to/your/*.pcap data/raw/
```

### 3. Run Complete Pipeline

```bash
python run_analysis.py --mode full --input data/raw/
```

## 📖 Usage

### Process PCAP Files Only
```bash
python run_analysis.py --mode process --input data/raw/
```

### Train Models on Processed Data
```bash
python run_analysis.py --mode train
```

### Analyze New PCAP File
```bash
python run_analysis.py --mode analyze --input capture.pcap
```

### Full Pipeline
```bash
python run_analysis.py --mode full --input data/raw/
```

## 🔧 Configuration

Edit `config.yaml` to customize:

```yaml
# Data paths
data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"

# Processing settings
processing:
  batch_size: 10000
  statistical_analysis: true

# Model hyperparameters
models:
  clustering:
    kmeans:
      n_clusters_range: [5, 30]
  deep_learning:
    autoencoder:
      encoding_dims: [128, 64, 32, 16]
      epochs: 100
```

## 🎯 Attack Categories

The system detects 50 attack types across categories:

| Category | Attacks |
|----------|---------|
| DDoS/DoS | TCP SYN Flood, UDP Flood, ICMP Flood, HTTP GET/POST Flood, Slowloris, Amplification attacks |
| Spoofing/MITM | ARP Spoofing, DNS Spoofing, IP Spoofing, TCP Hijacking |
| Reconnaissance | TCP SYN Scan, TCP Connect Scan, UDP Scan, SMB Enumeration |
| Brute Force | SSH, FTP, Telnet, SMB Brute Force |
| Malware | C2 Traffic, Botnet, Beaconing |
| Exfiltration | DNS Tunneling, HTTP Exfiltration |
| Protocol Attacks | TCP Reset, DHCP Starvation/Spoofing |
| Wireless | Deauth, Evil Twin, WPA Handshake Capture |

## 📊 Dashboards

Open the HTML dashboards in your browser:

- **Overview**: `dashboards/overview.html` - Traffic summary and attack distribution
- **Detailed Analysis**: `dashboards/detailed_analysis.html` - Flow-level inspection
- **Model Performance**: `dashboards/model_performance.html` - Model comparison

## 🧠 Models

### Clustering (Unsupervised)
- **K-Means**: Automatic k selection via silhouette analysis
- **DBSCAN**: Density-based clustering for noise detection
- **GMM**: Gaussian Mixture Models with BIC/AIC selection
- **Isolation Forest**: Outlier detection

### Deep Learning
- **Autoencoder**: Anomaly detection via reconstruction error
- **LSTM**: Sequential pattern detection
- **1D-CNN**: Traffic classification

## 📈 Performance

- **Processing Speed**: ~5 minutes per GB of PCAP data
- **Memory Efficient**: Batch processing for 50GB+ datasets
- **GPU Acceleration**: TensorFlow with CUDA support

## 🔬 API Usage

```python
from src.data_processing import NFStreamProcessor
from src.training import ModelTrainer
from src.inference import InferencePipeline

# Process PCAP
processor = NFStreamProcessor('config.yaml')
df = processor.process_all()

# Train models
trainer = ModelTrainer('config.yaml')
results = trainer.train_all(X, feature_names=feature_names)

# Analyze new file
pipeline = InferencePipeline('config.yaml')
pipeline.load_models()
results = pipeline.analyze_pcap('new_capture.pcap')
```

## 📋 Requirements

- Python 3.8+
- NFStream 6.5+
- TensorFlow 2.15+
- Scikit-learn 1.3+
- Plotly 5.18+
- pandas, numpy, pyarrow

## 📄 License

MIT License

## 🤝 Contributing

Contributions welcome! Please read the contributing guidelines.

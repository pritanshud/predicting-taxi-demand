# NYC Taxi Demand Forecasting (2025)

## Overview
Deep learning models to predict hourly taxi demand in New York City using PyTorch. Features both citywide LSTM forecasting and zone-specific XGBoost predictions using TLC Yellow Taxi data.

## Results Summary
- **Best Model (LSTM):** 8.55% MAPE, 467.20 RMSE
- **Runner-up (GRU):** 9.32% MAPE, 455.44 RMSE 
- **Per-Zone XGBoost:** 11.21% MAPE (top 5 zones)

## Model Performance Details

| Model      | RMSE     | MAE      | MAPE    |
|------------|----------|----------|---------|
| GRU        | 455.44   | 345.81   | 9.32%   |
| LSTM       | 467.20   | 347.39   | 8.55%   |
| DNN        | 10443.72 | 2614.35  | 96.17%  |
| Simple FFN | 51244.59 | 16941.38 | 496.74% |

## Prerequisites

```bash
pandas>=1.5.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
torch>=2.0.0
scikit-learn>=1.1.0
xgboost>=1.7.0
jupyter>=1.0.0
pyarrow>=8.0.0
```

## Project Structure

```
new-york-taxi-demand/
├── data/
│   ├── raw/                      # Raw TLC Parquet files
│   ├── demand_ts_2025_clean.csv  # Cleaned hourly demand
│   ├── demand_features_2025.csv  # Features for citywide
│   └── demand_features_2025_by_zone.csv  # Zone features
├── notebooks/
│   ├── eda.ipynb                 # Data exploration
│   ├── features.ipynb            # Citywide feature engineering
│   ├── features_zone.ipynb       # Zone-level features
│   ├── modeling.ipynb            # Citywide model training
│   └── modeling_per_zone.ipynb   # Zone-specific models
├── models/
│   ├── citywide/                 # Saved PyTorch models
│   └── zones/                    # Saved XGBoost models
└── figures/                      # Generated plots
```

## Installation & Setup

```bash
# Clone repository
git clone https://github.com/yourusername/new-york-taxi-demand.git
cd new-york-taxi-demand

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Mac/Linux

# Install dependencies
  Install above required dependencies.

## Data Preparation

1. **Download TLC Data**
   - Visit: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
   - Download Yellow Taxi data (Jan-Sept 2025)
   - Place .parquet files in `data/raw/`

2. **Run Notebooks in Order**
   ```bash
   jupyter notebook
   ```
   1. `eda.ipynb` - Initial data exploration
   2. `features.ipynb` - Citywide feature engineering
   3. `features_zone.ipynb` - Zone-level features
   4. `modeling.ipynb` - Train citywide models
   5. `modeling_per_zone.ipynb` - Train zone models

## Model Architecture

### Citywide Models
- **LSTM**: 2-layer (600 units), dropout=0.25
- **GRU**: 2-layer (600 units), dropout=0.25
- **Features**: Demand, hour, weekend flag, holiday flag, lags (1h, 24h, 168h)

### Zone-Specific Models
- **XGBoost**: 200 trees, max_depth=6
- **Features**: All citywide features + zone-specific lags and rolling stats

## Key Findings

1. **Model Selection**
   - LSTM/GRU best for citywide (smooth patterns)
   - XGBoost better for zones (handles sparsity)
   - Simple feedforward networks perform poorly

2. **Feature Importance**
   - Recent lags (1h) most predictive
   - Daily/weekly seasonality crucial
   - Rolling statistics improve stability

3. **Training Insights**
   - Early stopping essential (35 epochs patience)
   - Small batch size (16) works best
   - Learning rate scheduling unnecessary

## Future Work

1. **Feature Enhancement**
   - Weather integration
   - Special event data
   - Cross-zone interactions

2. **Model Improvements**
   - Transformer architecture
   - Ensemble methods
   - Multi-task learning

3. **Production Deployment**
   - FastAPI service
   - Real-time inference
   - Model monitoring

## Acknowledgments

- NYC TLC for providing the dataset
- PyTorch team for the framework
- XGBoost community
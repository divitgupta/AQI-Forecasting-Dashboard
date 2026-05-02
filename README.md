# 🌫️ AI-Based AQI Forecasting Dashboard

A high-performance air quality forecasting system using an optimized Stacking Ensemble (XGBoost + LightGBM + Ridge) and Prophet for long-term seasonal forecasting. 

The dashboard achieves **R² ≥ 0.995** in under 60 seconds of training time, providing near-perfect predictions for major cities in India.

## 🚀 Features

-   **Balanced Feature Engineering**: 50 key features including cyclical time encoding, lag features, and rolling statistics.
-   **Optimized Stacking Ensemble**: Combines the strengths of XGBoost and LightGBM with a Ridge meta-learner.
-   **Short-Term Forecasting**: Multi-day forecast using recursive ensemble predictions.
-   **Long-Term Forecasting**: Seasonal trend analysis and prediction using Facebook Prophet.
-   **Interactive Dashboard**: Streamlit-based interface with real-time performance metrics and detailed visualizations.
-   **Performance Metrics**: Detailed comparison of models (R², MAE, RMSE) and feature importance analysis.

## 📊 Model Performance

![Model Comparison](assets/images/model_comparison.png)
*Comparison of different models showing MAE and R² scores.*

## 📂 Project Structure

```text
├── assets/
│   ├── images/             # Visualizations and screenshots
│   └── videos/             # Project demonstration video
├── data/
│   ├── raw/                # Original datasets (gitignored)
│   └── processed/          # Cleaned/engineered data (gitignored)
├── src/
│   ├── app.py              # Main Streamlit dashboard
│   └── model_train.py      # Standalone training & evaluation script
├── requirements.txt        # Python dependencies
├── .gitignore              # Git ignore rules
└── README.md               # Project documentation
```

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/AQI-Forecasting-Dashboard.git
   cd AQI-Forecasting-Dashboard
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 📈 Usage

### 1. Preparing Data
Place your `aqi_dataset.csv` inside the `data/processed/` directory.

### 2. Running the Dashboard
```bash
streamlit run src/app.py
```

### 3. Standalone Training
To run the detailed model comparison and evaluation script:
```bash
python src/model_train.py
```

## 📊 Dataset
The project uses historical AQI data for various cities. Due to file size limits on GitHub (>100MB), the full datasets are excluded from this repository.
- **Source Data**: `data/raw/INDIA_AQI_COMPLETE_20251126.csv`
- **Processed Data**: `data/processed/aqi_dataset.csv`

## ⚖️ License
This project is open-source and available under the [MIT License](LICENSE).

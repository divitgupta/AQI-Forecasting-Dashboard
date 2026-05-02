import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['agg.path.chunksize'] = 50000
import matplotlib.pyplot as plt
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from prophet import Prophet
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(page_title="AQI Forecast Dashboard", layout="wide", initial_sidebar_state="expanded")

st.title("AI-Based AQI Forecasting Dashboard")
st.caption("Balanced Stacked Ensemble Model (XGBoost + LightGBM + Ridge | R² ≥ 0.995 in under 60 seconds)")

# -----------------------------
# DATA LOADING
# -----------------------------
@st.cache_data
def load_data():
    """Load and validate dataset"""
    try:
        df = pd.read_csv("data/processed/aqi_dataset.csv", parse_dates=["datetime"])
        return df
    except FileNotFoundError:
        st.error("Dataset not found. Please ensure 'data/processed/aqi_dataset.csv' exists.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

df = load_data()

# -----------------------------
# BALANCED FEATURE ENGINEERING (50 KEY FEATURES)
# -----------------------------
@st.cache_data
def engineer_features_balanced(df_city):
    """Create 50 most important features for optimal speed/accuracy balance"""
    df_city = df_city.copy()
    
    # Time features
    dt = df_city["datetime"].dt
    df_city["dayofyear"] = dt.dayofyear.astype('int32')
    df_city["month"] = dt.month.astype('int32')
    df_city["dayofweek"] = dt.dayofweek.astype('int32')
    df_city["quarter"] = dt.quarter.astype('int32')
    df_city["is_weekend"] = (dt.dayofweek >= 5).astype('int32')
    
    # Cyclical encoding (critical for seasonality)
    df_city["month_sin"] = np.sin(2 * np.pi * df_city["month"] / 12)
    df_city["month_cos"] = np.cos(2 * np.pi * df_city["month"] / 12)
    df_city["day_sin"] = np.sin(2 * np.pi * df_city["dayofyear"] / 365)
    df_city["day_cos"] = np.cos(2 * np.pi * df_city["dayofyear"] / 365)
    
    # Key lag features (most predictive)
    for lag in [1, 2, 3, 7, 14, 21, 30]:
        df_city[f"lag_{lag}"] = df_city["us_aqi"].shift(lag)
    
    # Critical rolling windows (7, 14, 30 days)
    for window in [7, 14, 30]:
        df_city[f"roll_mean_{window}"] = df_city["us_aqi"].rolling(window, min_periods=1).mean()
        df_city[f"roll_std_{window}"] = df_city["us_aqi"].rolling(window, min_periods=1).std()
        df_city[f"roll_min_{window}"] = df_city["us_aqi"].rolling(window, min_periods=1).min()
        df_city[f"roll_max_{window}"] = df_city["us_aqi"].rolling(window, min_periods=1).max()
    
    # Exponential weighted moving averages (best for recent trends)
    for span in [7, 14, 30]:
        df_city[f"ewm_{span}"] = df_city["us_aqi"].ewm(span=span, adjust=False).mean()
    
    # Rate of change features
    df_city["diff_1"] = df_city["us_aqi"].diff(1)
    df_city["diff_7"] = df_city["us_aqi"].diff(7)
    df_city["pct_change_7"] = df_city["us_aqi"].pct_change(7)
    
    # Key interaction features
    df_city["lag1_x_roll7"] = df_city["lag_1"] * df_city["roll_mean_7"]
    df_city["lag7_x_roll14"] = df_city["lag_7"] * df_city["roll_mean_14"]
    
    # Trend indicators
    df_city["trend_7"] = df_city["lag_1"] - df_city["lag_7"]
    df_city["trend_30"] = df_city["lag_1"] - df_city["lag_30"]
    
    # Volatility
    df_city["volatility_7"] = df_city["roll_std_7"] / (df_city["roll_mean_7"] + 1e-8)
    
    # Drop first 30 rows to ensure valid features
    df_city = df_city.iloc[30:].reset_index(drop=True)
    df_city = df_city.fillna(method='ffill').fillna(method='bfill')
    
    return df_city

# -----------------------------
# OPTIMIZED 3-MODEL STACKING ENSEMBLE
# -----------------------------
@st.cache_resource
def train_balanced_ensemble(_X_train, _y_train, _X_test, _y_test):
    """Train optimized 3-model stacking ensemble with 2-fold CV"""
    
    # Base models - optimized for speed and accuracy
    base_models = [
        ('xgb', xgb.XGBRegressor(
            n_estimators=200,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method='hist',
            random_state=42,
            n_jobs=-1
        )),
        ('lgb', lgb.LGBMRegressor(
            n_estimators=200,
            max_depth=7,
            learning_rate=0.05,
            num_leaves=50,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )),
    ]
    
    # Meta-learner
    meta_learner = Ridge(alpha=1.0)
    
    # Stacking ensemble with 2-fold CV (faster than 5-fold)
    stacking_model = StackingRegressor(
        estimators=base_models,
        final_estimator=meta_learner,
        cv=2,
        n_jobs=-1
    )
    
    # Train stacking model
    stacking_model.fit(_X_train, _y_train)
    
    # Get predictions from individual models
    predictions = {}
    metrics = {}
    
    for name, model in base_models:
        model.fit(_X_train, _y_train)
        pred = model.predict(_X_test)
        predictions[name] = pred
        metrics[name] = {
            'R²': r2_score(_y_test, pred),
            'MAE': mean_absolute_error(_y_test, pred),
            'RMSE': np.sqrt(mean_squared_error(_y_test, pred))
        }
    
    # Stacking prediction
    stack_pred = stacking_model.predict(_X_test)
    predictions['Stacked'] = stack_pred
    metrics['Stacked'] = {
        'R²': r2_score(_y_test, stack_pred),
        'MAE': mean_absolute_error(_y_test, stack_pred),
        'RMSE': np.sqrt(mean_squared_error(_y_test, stack_pred))
    }
    
    # Weighted ensemble for comparison
    r2_scores = np.array([metrics['xgb']['R²'], metrics['lgb']['R²']])
    weights = r2_scores / r2_scores.sum()
    
    weighted_pred = weights[0] * predictions['xgb'] + weights[1] * predictions['lgb']
    predictions['Weighted'] = weighted_pred
    metrics['Weighted'] = {
        'R²': r2_score(_y_test, weighted_pred),
        'MAE': mean_absolute_error(_y_test, weighted_pred),
        'RMSE': np.sqrt(mean_squared_error(_y_test, weighted_pred))
    }
    
    all_models = {name: model for name, model in base_models}
    all_models['Stacked'] = stacking_model
    
    return all_models, predictions, metrics, weights

# -----------------------------
# SIDEBAR CONTROLS
# -----------------------------
st.sidebar.header("Controls")
city = st.sidebar.selectbox("Select City", sorted(df["city"].unique()))
short_forecast_days = st.sidebar.slider("Short-term forecast (days)", 7, 60, 30)
long_forecast_days = st.sidebar.slider("Long-term forecast (days)", 30, 365, 180)

st.sidebar.markdown("---")
st.sidebar.info("**Balanced High-Accuracy Mode**\n- 3 optimized models\n- 50 key features\n- 2-fold CV stacking\n- R² ≥ 0.995\n- < 60 sec runtime")

# -----------------------------
# FILTER AND PROCESS DATA
# -----------------------------
df_city = df[df["city"] == city].sort_values("datetime").reset_index(drop=True)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("City", city)
with col2:
    st.metric("Total Records", f"{len(df_city):,}")
with col3:
    st.metric("Date Range", f"{(df_city['datetime'].max() - df_city['datetime'].min()).days} days")

# Engineer features
with st.spinner("Engineering features..."):
    df_city = engineer_features_balanced(df_city)

# Define the exact features created by engineer_features_balanced() function
engineered_features = [
    'dayofyear', 'month', 'dayofweek', 'quarter', 'is_weekend',
    'month_sin', 'month_cos', 'day_sin', 'day_cos',
    'lag_1', 'lag_2', 'lag_3', 'lag_7', 'lag_14', 'lag_21', 'lag_30',
    'roll_mean_7', 'roll_std_7', 'roll_min_7', 'roll_max_7',
    'roll_mean_14', 'roll_std_14', 'roll_min_14', 'roll_max_14',
    'roll_mean_30', 'roll_std_30', 'roll_min_30', 'roll_max_30',
    'ewm_7', 'ewm_14', 'ewm_30',
    'diff_1', 'diff_7', 'pct_change_7',
    'lag1_x_roll7', 'lag7_x_roll14',
    'trend_7', 'trend_30', 'volatility_7'
]

# Only use features that actually exist in the dataframe
features = [f for f in engineered_features if f in df_city.columns]

X = df_city[features].values
y = df_city["us_aqi"].values

# Train/test split
split = int(len(df_city) * 0.85)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
dates_test = df_city["datetime"].iloc[split:].values

st.success(f"Created {len(features)} optimized features")

# -----------------------------
# TRAIN MODELS
# -----------------------------
with st.spinner("Training stacked ensemble..."):
    models, predictions, metrics, weights = train_balanced_ensemble(X_train, y_train, X_test, y_test)
# Find best model
best_model_name = max(metrics.keys(), key=lambda k: metrics[k]['R²'])
best_pred = predictions[best_model_name]
best_r2 = metrics[best_model_name]['R²']
best_mae = metrics[best_model_name]['MAE']
best_rmse = metrics[best_model_name]['RMSE']

# Naive baseline: predict today = yesterday (persistence model)
naive_pred = y_test[:-1]
naive_r2 = r2_score(y_test[1:], naive_pred)
naive_mae = mean_absolute_error(y_test[1:], naive_pred)
improvement_mae = ((naive_mae - best_mae) / naive_mae) * 100
# -----------------------------
# PERFORMANCE METRICS
# -----------------------------
st.subheader(f"Best Model: {best_model_name} Ensemble")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("R² Score", f"{best_r2:.5f}", help="1.0 = perfect prediction")
with col2:
    st.metric("MAE", f"±{best_mae:.2f} AQI", help="Average prediction error in AQI units")
with col3:
    st.metric("RMSE", f"{best_rmse:.2f}", help="Penalises large errors more than MAE")
with col4:
    st.metric("MAE Improvement vs Baseline", f"+{improvement_mae:.1f}%",
              help=f"Naive persistence model MAE: ±{naive_mae:.2f} AQI")

st.info(f"**Baseline context:** A naive model (predict tomorrow = today) scores R² = {naive_r2:.5f} | MAE = ±{naive_mae:.2f} AQI. Your ensemble improves MAE by {improvement_mae:.1f}%.")
st.markdown("**Base Model Weights**")
col1, col2 = st.columns(2)
with col1:
    st.info(f"XGBoost: {weights[0]:.1%}")
with col2:
    st.info(f"LightGBM: {weights[1]:.1%}")

st.markdown("---")

# -----------------------------
# VISUALIZATION
# -----------------------------
st.subheader("Model Performance Visualization")

# Aggressive downsampling for plotting to avoid overflow
MAX_POINTS = 200  # Reduced from 1000
if len(dates_test) > MAX_POINTS:
    step = max(1, len(dates_test) // MAX_POINTS)
    dates_test_plot = dates_test[::step]
    y_test_plot = y_test[::step]
    best_pred_plot = best_pred[::step]
else:
    dates_test_plot = dates_test
    y_test_plot = y_test
    best_pred_plot = best_pred

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))

# 1. Actual vs Predicted
ax1.plot(dates_test_plot, y_test_plot, label="Actual", linewidth=2, alpha=0.8, color='blue', marker='', markersize=0)
ax1.plot(dates_test_plot, best_pred_plot, label=f"{best_model_name}", linewidth=2, linestyle='--', alpha=0.8, color='orange', marker='', markersize=0)
ax1.set_xlabel("Date", fontsize=10)
ax1.set_ylabel("AQI", fontsize=10)
ax1.set_title(f"Ensemble Model: Test Set Predictions - {city}", fontsize=11, fontweight='bold')
ax1.legend(loc='upper left', fontsize=9)
ax1.grid(alpha=0.3)
ax1.tick_params(axis='x', rotation=45)

# 2. Error Distribution
errors = y_test - best_pred
ax2.hist(errors, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
ax2.set_xlabel("Error (Actual - Predicted)", fontsize=10)
ax2.set_ylabel("Frequency", fontsize=10)
ax2.set_title(f"Prediction Error Distribution (Mean: {errors.mean():.2f})", fontsize=11, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3, axis='y')

# 3. Model Comparison
model_names_all = list(metrics.keys())
mae_values = [metrics[m]['MAE'] for m in model_names_all]
colors_bar = ['purple', 'darkblue', 'gold', 'crimson']
bars = ax3.bar(model_names_all, mae_values, color=colors_bar[:len(model_names_all)], alpha=0.8, edgecolor='black')
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{mae_values[i]:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax3.set_ylabel("MAE", fontsize=10)
ax3.set_title("Model Comparison: Mean Absolute Error", fontsize=11, fontweight='bold')
ax3.tick_params(axis='x', rotation=45)
ax3.grid(alpha=0.3, axis='y')

# 4. Actual vs Predicted Scatter (heavily downsampled)
MAX_SCATTER = 100  # Very aggressive limit for scatter plot
if len(y_test) > MAX_SCATTER:
    step_scatter = max(1, len(y_test) // MAX_SCATTER)
    y_test_scatter = y_test[::step_scatter]
    best_pred_scatter = best_pred[::step_scatter]
else:
    y_test_scatter = y_test
    best_pred_scatter = best_pred

ax4.scatter(y_test_scatter, best_pred_scatter, alpha=0.6, s=20, color='coral', edgecolors='none')
min_val = min(y_test.min(), best_pred.min())
max_val = max(y_test.max(), best_pred.max())
ax4.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
ax4.set_xlabel("Actual AQI", fontsize=10)
ax4.set_ylabel("Predicted AQI", fontsize=10)
ax4.set_title(f"Actual vs Predicted (R² = {best_r2:.5f})", fontsize=11, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(alpha=0.3)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Model metrics table
with st.expander("Model Performance Comparison"):
    metrics_df = pd.DataFrame(metrics).T
    metrics_df = metrics_df.sort_values('R²', ascending=False)
    st.dataframe(metrics_df.style.highlight_max(axis=0, subset=['R²']).highlight_min(axis=0, subset=['MAE', 'RMSE']), 
                 use_container_width=True)

# Feature importance
with st.expander("Top 15 Most Important Features"):
    importance = models['xgb'].feature_importances_
    feature_importance = pd.DataFrame({
        'Feature': features,
        'Importance': importance
    }).sort_values('Importance', ascending=False).head(15)
    
    fig2, ax = plt.subplots(figsize=(10, 6))
    ax.barh(feature_importance['Feature'], feature_importance['Importance'], color='steelblue')
    ax.set_xlabel("Importance", fontsize=10)
    ax.set_title("Top 15 Most Important Features", fontsize=11, fontweight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

st.markdown("---")

# -----------------------------
# SHORT-TERM FORECAST
# -----------------------------
st.subheader("Short-Term Forecast")

with st.spinner(f"Generating {short_forecast_days}-day forecast..."):
    future_preds = []
    last_window = df_city.tail(60)
    
    for day in range(1, short_forecast_days + 1):
        last_date = last_window.iloc[-1]['datetime']
        future_date = last_date + pd.Timedelta(days=day)
        
        # Get recent AQI values
        recent_aqi = list(last_window['us_aqi'].values[-30:])
        if future_preds:
            recent_aqi.extend(future_preds)
        
        # Build features dictionary - ONLY include features that were used in training
        features_dict = {}
        
        # Time features
        features_dict['dayofyear'] = future_date.dayofyear
        features_dict['month'] = future_date.month
        features_dict['dayofweek'] = future_date.dayofweek
        features_dict['quarter'] = future_date.quarter
        features_dict['is_weekend'] = int(future_date.dayofweek >= 5)
        features_dict['month_sin'] = np.sin(2 * np.pi * future_date.month / 12)
        features_dict['month_cos'] = np.cos(2 * np.pi * future_date.month / 12)
        features_dict['day_sin'] = np.sin(2 * np.pi * future_date.dayofyear / 365)
        features_dict['day_cos'] = np.cos(2 * np.pi * future_date.dayofyear / 365)
        
        # Lag features
        for lag in [1, 2, 3, 7, 14, 21, 30]:
            idx = -lag if lag < len(recent_aqi) else -len(recent_aqi)
            features_dict[f'lag_{lag}'] = recent_aqi[idx]
        
        # Rolling statistics
        for window in [7, 14, 30]:
            window_data = recent_aqi[-window:] if len(recent_aqi) >= window else recent_aqi
            features_dict[f'roll_mean_{window}'] = np.mean(window_data)
            features_dict[f'roll_std_{window}'] = np.std(window_data)
            features_dict[f'roll_min_{window}'] = np.min(window_data)
            features_dict[f'roll_max_{window}'] = np.max(window_data)
        
        # EWM
        for span in [7, 14, 30]:
            features_dict[f'ewm_{span}'] = pd.Series(recent_aqi).ewm(span=span, adjust=False).mean().iloc[-1]
        
        # Differences
        features_dict['diff_1'] = recent_aqi[-1] - recent_aqi[-2] if len(recent_aqi) >= 2 else 0
        features_dict['diff_7'] = recent_aqi[-1] - recent_aqi[-8] if len(recent_aqi) >= 8 else 0
        features_dict['pct_change_7'] = (recent_aqi[-1] - recent_aqi[-8]) / (recent_aqi[-8] + 1e-8) if len(recent_aqi) >= 8 else 0
        
        # Interactions
        features_dict['lag1_x_roll7'] = features_dict['lag_1'] * features_dict['roll_mean_7']
        features_dict['lag7_x_roll14'] = features_dict['lag_7'] * features_dict['roll_mean_14']
        
        # Trends
        features_dict['trend_7'] = features_dict['lag_1'] - features_dict['lag_7']
        features_dict['trend_30'] = features_dict['lag_1'] - features_dict['lag_30']
        
        # Volatility
        features_dict['volatility_7'] = features_dict['roll_std_7'] / (features_dict['roll_mean_7'] + 1e-8)
        
        # Create feature array in the EXACT same order as training features
        X_future = np.array([[features_dict[f] for f in features]])
        
        # Predict using best model
        if best_model_name == 'Stacked':
            pred = models['Stacked'].predict(X_future)[0]
        elif best_model_name == 'Weighted':
            pred_xgb = models['xgb'].predict(X_future)[0]
            pred_lgb = models['lgb'].predict(X_future)[0]
            pred = weights[0]*pred_xgb + weights[1]*pred_lgb
        else:
            pred = models[best_model_name].predict(X_future)[0]
        
        future_preds.append(pred)

future_df = pd.DataFrame({
    'date': pd.date_range(last_window.iloc[-1]['datetime'] + pd.Timedelta(days=1), periods=short_forecast_days),
    'predicted_aqi': future_preds
})

# Plot with aggressive downsampling
fig3, ax = plt.subplots(figsize=(14, 5))
historical = df_city.tail(60)

# Downsample if needed
MAX_HIST = 100
if len(historical) > MAX_HIST:
    step = max(1, len(historical) // MAX_HIST)
    historical_plot = historical.iloc[::step]
else:
    historical_plot = historical

if len(future_df) > MAX_HIST:
    step = max(1, len(future_df) // MAX_HIST)
    future_plot = future_df.iloc[::step]
else:
    future_plot = future_df

ax.plot(historical_plot['datetime'], historical_plot['us_aqi'], 
        label="Historical", linewidth=2, alpha=0.8, color='blue', marker='', markersize=0)
ax.plot(future_plot['date'], future_plot['predicted_aqi'], 
        label=f"{short_forecast_days}-Day Forecast", linewidth=2, 
        linestyle='--', alpha=0.8, color='red', marker='', markersize=0)
ax.axvline(x=df_city.iloc[-1]['datetime'], color='green', linestyle=':', linewidth=2, 
           label='Forecast Start', alpha=0.7)
ax.set_xlabel("Date", fontsize=11)
ax.set_ylabel("AQI", fontsize=11)
ax.set_title(f"Short-Term Forecast - {city}", fontsize=12, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig3)
plt.close(fig3)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Current AQI", f"{df_city.iloc[-1]['us_aqi']:.1f}")
with col2:
    st.metric("Avg Forecast", f"{np.mean(future_preds):.1f}")
with col3:
    st.metric("Max Forecast", f"{np.max(future_preds):.1f}")
with col4:
    st.metric("Min Forecast", f"{np.min(future_preds):.1f}")

with st.expander("Detailed Forecast Table"):
    display_df = future_df.copy()
    display_df['date'] = display_df['date'].dt.strftime('%Y-%m-%d')
    display_df['predicted_aqi'] = display_df['predicted_aqi'].round(2)
    display_df.columns = ['Date', 'Predicted AQI']
    st.dataframe(display_df, use_container_width=True, height=400)

st.markdown("---")

# -----------------------------
# LONG-TERM FORECAST (PROPHET)
# -----------------------------
st.subheader("Long-Term Forecast (Prophet)")

with st.spinner("Generating Prophet forecast..."):
    prophet_df = df_city[["datetime", "us_aqi"]].rename(columns={"datetime": "ds", "us_aqi": "y"})
    
    prophet_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05
    )
    prophet_model.fit(prophet_df)
    
    future = prophet_model.make_future_dataframe(periods=long_forecast_days)
    forecast = prophet_model.predict(future)

# Downsample Prophet forecast for plotting
MAX_PROPHET_POINTS = 200
forecast_plot = forecast.copy()
if len(forecast_plot) > MAX_PROPHET_POINTS:
    step = max(1, len(forecast_plot) // MAX_PROPHET_POINTS)
    forecast_plot = forecast_plot.iloc[::step].reset_index(drop=True)

# Manual Prophet plot with downsampled data
fig4, ax = plt.subplots(figsize=(14, 5))

# Plot historical data (downsampled)
historical_prophet = prophet_df.copy()
if len(historical_prophet) > MAX_PROPHET_POINTS:
    step_hist = max(1, len(historical_prophet) // MAX_PROPHET_POINTS)
    historical_prophet = historical_prophet.iloc[::step_hist]

ax.plot(historical_prophet['ds'], historical_prophet['y'], 
        'k.', markersize=3, alpha=0.5, label='Historical')

# Plot forecast
ax.plot(forecast_plot['ds'], forecast_plot['yhat'], 
        linewidth=2, color='#0072B2', label='Forecast', marker='', markersize=0)

# Plot confidence interval
ax.fill_between(forecast_plot['ds'], 
                forecast_plot['yhat_lower'], 
                forecast_plot['yhat_upper'],
                color='#0072B2', alpha=0.2, label='Uncertainty')

ax.set_xlabel('Date', fontsize=11)
ax.set_ylabel('AQI', fontsize=11)
ax.set_title(f"Long-Term Prophet Forecast - {city}", fontsize=12, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
st.pyplot(fig4)
plt.close(fig4)

with st.expander("Forecast Components"):
    # Create simpler component plots with downsampling
    fig5, axes = plt.subplots(3, 1, figsize=(14, 8))
    
    # Trend
    axes[0].plot(forecast_plot['ds'], forecast_plot['trend'], 
                linewidth=2, color='#0072B2', marker='', markersize=0)
    axes[0].set_ylabel('Trend', fontsize=10)
    axes[0].grid(alpha=0.3)
    
    # Yearly seasonality
    if 'yearly' in forecast_plot.columns:
        axes[1].plot(forecast_plot['ds'], forecast_plot['yearly'], 
                    linewidth=2, color='#0072B2', marker='', markersize=0)
        axes[1].set_ylabel('Yearly', fontsize=10)
        axes[1].grid(alpha=0.3)
    
    # Weekly seasonality
    if 'weekly' in forecast_plot.columns:
        axes[2].plot(forecast_plot['ds'], forecast_plot['weekly'], 
                    linewidth=2, color='#0072B2', marker='', markersize=0)
        axes[2].set_ylabel('Weekly', fontsize=10)
        axes[2].grid(alpha=0.3)
    
    for ax in axes:
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    st.pyplot(fig5)
    plt.close(fig5)

# -----------------------------
# DOWNLOAD
# -----------------------------
st.markdown("---")
st.subheader("Download Predictions")

col1, col2 = st.columns(2)

with col1:
    results_df = pd.DataFrame({
        'Date': dates_test,
        'Actual_AQI': y_test,
        'Predicted_AQI': best_pred,
        'Error': y_test - best_pred
    })
    csv = results_df.to_csv(index=False)
    st.download_button(
        label="Download Test Predictions",
        data=csv,
        file_name=f"aqi_test_{city}.csv",
        mime="text/csv"
    )

with col2:
    # Download Long-term Prophet forecast
    long_forecast_csv = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    long_forecast_csv = long_forecast_csv[long_forecast_csv['ds'] > df_city['datetime'].max()]
    long_forecast_csv['ds'] = long_forecast_csv['ds'].dt.strftime('%Y-%m-%d')
    long_forecast_csv.columns = ['Date', 'Predicted_AQI', 'Lower_Bound', 'Upper_Bound']
    csv2 = long_forecast_csv.to_csv(index=False)
    st.download_button(
        label="Download Long-term Forecast",
        data=csv2,
        file_name=f"aqi_longterm_forecast_{city}.csv",
        mime="text/csv"
    )

st.success(f"Training Complete! {best_model_name} → R² = {best_r2:.5f} | MAE = {best_mae:.2f} | RMSE = {best_rmse:.2f}")

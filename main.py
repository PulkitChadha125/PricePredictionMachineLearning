"""
Price Prediction Indicator using Machine Learning
This script loads NIFTY 50 minute data, calculates technical indicators,
trains ML models, and makes predictions.
"""

import pandas as pd
import numpy as np
import pandas_ta as ta
from scipy.stats import linregress
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import joblib
import matplotlib.pyplot as plt
from matplotlib import pyplot

# Configuration
CSV_FILE = "NIFTY 50_minute_data.csv"
MODEL_FILENAME = "mymodel1.sav"
BACKROLLING_N = 6
PIPDIFF = 500 * 1e-5  # for TP (Take Profit)
SLTP_RATIO = 2  # pipdiff/Ratio gives SL (Stop Loss)
BARS_UPFRONT = 16  # bars to look ahead for target calculation

# Adjust pipdiff for NIFTY (values are much larger than forex pairs)
# NIFTY values are typically 8000-20000, so we scale accordingly
# Original pipdiff was for forex (~1.0-1.5 range), NIFTY needs larger threshold
NIFTY_SCALE_FACTOR = 100  # Adjust based on NIFTY price levels
PIPDIFF_NIFTY = PIPDIFF * NIFTY_SCALE_FACTOR


def get_slope(array):
    """Calculate slope of an array using linear regression."""
    y = np.array(array)
    x = np.arange(len(y))
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    return slope


def mytarget(barsupfront, df1):
    """
    Create target categories based on price movement.
    Returns: 0 = no clear trend, 1 = downtrend, 2 = uptrend
    """
    length = len(df1)
    high = list(df1['high'])
    low = list(df1['low'])
    close = list(df1['close'])
    open_price = list(df1['open'])
    trendcat = [None] * length
    
    for line in range(0, length - barsupfront - 2):
        valueOpenLow = 0
        valueOpenHigh = 0
        for i in range(1, barsupfront + 2):
            value1 = open_price[line + 1] - low[line + i]
            value2 = open_price[line + 1] - high[line + i]
            valueOpenLow = max(value1, valueOpenLow)
            valueOpenHigh = min(value2, valueOpenHigh)

            if ((valueOpenLow >= PIPDIFF_NIFTY) and (-valueOpenHigh <= (PIPDIFF_NIFTY / SLTP_RATIO))):
                trendcat[line] = 1  # downtrend
                break
            elif ((valueOpenLow <= (PIPDIFF_NIFTY / SLTP_RATIO)) and (-valueOpenHigh >= PIPDIFF_NIFTY)):
                trendcat[line] = 2  # uptrend
                break
            else:
                trendcat[line] = 0  # no clear trend
            
    return trendcat


def main():
    print("=" * 60)
    print("Price Prediction Indicator - Machine Learning")
    print("=" * 60)
    
    # Step 1: Load and prepare data
    print("\n[1/7] Loading data from CSV...")
    try:
        df = pd.read_csv(CSV_FILE)
        print(f"Loaded {len(df)} rows from {CSV_FILE}")
        print(f"Columns: {list(df.columns)}")
    except FileNotFoundError:
        print(f"Error: Could not find {CSV_FILE}")
        print("Please ensure the CSV file is in the same directory as main.py")
        return
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return
    
    # Step 2: Clean data - remove zero volumes (only if not all are zero)
    print("\n[2/7] Cleaning data (removing zero volumes)...")
    zero_volume_count = (df['volume'] == 0).sum()
    total_rows = len(df)
    
    if zero_volume_count == total_rows:
        print(f"Warning: All {total_rows} rows have zero volume. Skipping volume-based filtering.")
        print("Continuing with all data...")
    else:
        indexZeros = df[df['volume'] == 0].index
        df.drop(indexZeros, inplace=True)
        print(f"Removed {len(indexZeros)} rows with zero volume")
        print(f"Remaining rows: {len(df)}")
    
    if len(df) == 0:
        print("Error: No data remaining after cleaning. Cannot proceed.")
        return
    
    # Check for NaN values
    nan_counts = df.isna().sum()
    if nan_counts.sum() > 0:
        print(f"Warning: Found NaN values:\n{nan_counts[nan_counts > 0]}")
    
    # Step 3: Calculate technical indicators
    print("\n[3/7] Calculating technical indicators...")
    
    # Helper function to extract Series from pandas-ta result (handles both Series and DataFrame)
    def extract_indicator(result):
        """Extract Series from pandas-ta result, handling both Series and DataFrame returns."""
        if isinstance(result, pd.Series):
            return result
        elif isinstance(result, pd.DataFrame):
            # If DataFrame, return the first column (pandas-ta usually returns single-column DataFrames)
            return result.iloc[:, 0]
        else:
            return pd.Series(result, index=df.index)
    
    # Calculate indicators - pandas-ta may return DataFrame or Series
    df['ATR'] = extract_indicator(df.ta.atr(length=20))
    df['RSI'] = extract_indicator(df.ta.rsi())
    df['Average'] = extract_indicator(df.ta.midprice(length=1))
    df['MA40'] = extract_indicator(df.ta.sma(length=40))
    df['MA80'] = extract_indicator(df.ta.sma(length=80))
    df['MA160'] = extract_indicator(df.ta.sma(length=160))
    
    # Calculate slopes
    print("Calculating slopes...")
    df['slopeMA40'] = df['MA40'].rolling(window=BACKROLLING_N).apply(get_slope, raw=True)
    df['slopeMA80'] = df['MA80'].rolling(window=BACKROLLING_N).apply(get_slope, raw=True)
    df['slopeMA160'] = df['MA160'].rolling(window=BACKROLLING_N).apply(get_slope, raw=True)
    df['AverageSlope'] = df['Average'].rolling(window=BACKROLLING_N).apply(get_slope, raw=True)
    df['RSISlope'] = df['RSI'].rolling(window=BACKROLLING_N).apply(get_slope, raw=True)
    
    print("Technical indicators calculated successfully")
    
    # Step 4: Create target categories
    print("\n[4/7] Creating target categories...")
    df['mytarget'] = mytarget(BARS_UPFRONT, df)
    
    # Display target distribution
    target_counts = df['mytarget'].value_counts()
    print(f"Target distribution:\n{target_counts}")
    print(f"Target percentages:\n{target_counts * 100 / target_counts.sum()}")
    
    # Step 5: Prepare features and target
    print("\n[5/7] Preparing features and target for ML...")
    attributes = ['ATR', 'RSI', 'Average', 'MA40', 'MA80', 'MA160', 
                  'slopeMA40', 'slopeMA80', 'slopeMA160', 'AverageSlope', 'RSISlope']
    
    df_model = df[['volume', 'ATR', 'RSI', 'Average', 'MA40', 'MA80', 'MA160', 
                   'slopeMA40', 'slopeMA80', 'slopeMA160', 'AverageSlope', 'RSISlope', 'mytarget']]
    df_model = df_model.dropna()
    
    X = df_model[attributes]
    y = df_model["mytarget"]
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Valid samples after removing NaN: {len(df_model)}")
    
    # Step 6: Train models
    print("\n[6/7] Training Machine Learning models...")
    
    # Sequential sampling (better for time series)
    train_index = int(0.8 * len(X))
    X_train, X_test = X[:train_index], X[train_index:]
    y_train, y_test = y[:train_index], y[train_index:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train XGBoost model
    print("\nTraining XGBoost classifier...")
    model = XGBClassifier()
    model.fit(X_train, y_train)
    
    # Evaluate model
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)
    acc_train = accuracy_score(y_train, pred_train)
    acc_test = accuracy_score(y_test, pred_test)
    
    print("\n" + "=" * 60)
    print("Model Evaluation Results:")
    print("=" * 60)
    print(f"Train Accuracy: {acc_train:.4%}")
    print(f"Test Accuracy: {acc_test:.4%}")
    
    # Compare with random baseline
    pred_random = np.random.choice([0, 1, 2], len(y_test))
    acc_random = accuracy_score(y_test, pred_random)
    print(f"Random Baseline Accuracy: {acc_random:.4%}")
    
    # Step 7: Save model
    print("\n[7/7] Saving model...")
    try:
        joblib.dump(model, MODEL_FILENAME)
        print(f"Model saved to {MODEL_FILENAME}")
    except Exception as e:
        print(f"Error saving model: {e}")
        return
    
    # Display feature importance
    print("\n" + "=" * 60)
    print("Feature Importance (Top 5):")
    print("=" * 60)
    feature_importance = model.feature_importances_
    feature_names = attributes
    importance_dict = dict(zip(feature_names, feature_importance))
    sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    
    for i, (feature, importance) in enumerate(sorted_importance[:5], 1):
        print(f"{i}. {feature}: {importance:.4f}")
    
    print("\n" + "=" * 60)
    print("Process completed successfully!")
    print("=" * 60)
    print(f"\nModel file: {MODEL_FILENAME}")
    print("You can now use this model for predictions.")
    
    # Optional: Show some predictions
    print("\nSample predictions on test set (first 10):")
    print("-" * 60)
    sample_preds = pred_test[:10]
    sample_actual = y_test.iloc[:10].values
    for i, (actual, pred) in enumerate(zip(sample_actual, sample_preds)):
        status = "✓" if actual == pred else "✗"
        trend_map = {0: "No trend", 1: "Downtrend", 2: "Uptrend"}
        print(f"Sample {i+1}: Actual={trend_map[actual]}, Predicted={trend_map[pred]} {status}")


if __name__ == "__main__":
    main()


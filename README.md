# Price Prediction Indicator using Machine Learning

A machine learning-based price prediction system for NIFTY 50 that uses technical indicators and XGBoost classification to predict market trends (uptrend, downtrend, or no clear trend).

## 📋 Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Detailed Calculation Steps](#detailed-calculation-steps)
- [Configuration Parameters](#configuration-parameters)
- [Output Files](#output-files)
- [Understanding the Results](#understanding-the-results)
- [Troubleshooting](#troubleshooting)

## 🎯 Overview

This project implements a machine learning pipeline that:
1. Loads historical NIFTY 50 minute-level price data
2. Calculates multiple technical indicators
3. Creates target categories based on future price movements
4. Trains an XGBoost classifier to predict market trends
5. Saves the trained model for future predictions

The model predicts three categories:
- **0**: No clear trend
- **1**: Downtrend (bearish)
- **2**: Uptrend (bullish)

## 🔧 Prerequisites

Before using this project, ensure you have:

1. **Python 3.8 or higher** installed on your system
   - Check version: `python --version`
   - Download from: [python.org](https://www.python.org/downloads/)

2. **Windows Operating System** (for `run.bat` script)
   - For Linux/Mac, use equivalent shell scripts

3. **NIFTY 50 minute data CSV file**
   - File name: `NIFTY 50_minute_data.csv`
   - Required columns: `date`, `open`, `high`, `low`, `close`, `volume`
   - Place the file in the project root directory

4. **Sufficient disk space** (~500 MB for virtual environment and dependencies)

5. **Internet connection** (for downloading packages during installation)

## 📦 Requirements

The project uses the following Python packages (automatically installed via `requirements.txt`):

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | >=2.0.0 | Data manipulation and analysis |
| numpy | >=1.24.0 | Numerical computations |
| pandas-ta | >=0.3.14b0 | Technical analysis indicators |
| scipy | >=1.10.0 | Statistical functions (linear regression) |
| matplotlib | >=3.7.0 | Data visualization |
| scikit-learn | >=1.3.0 | Machine learning utilities |
| xgboost | >=2.0.0 | Gradient boosting classifier |
| joblib | >=1.3.0 | Model serialization |

## 🚀 Installation

### Quick Start (Windows)

1. **Clone or download** this project to your local machine

2. **Place your CSV file** (`NIFTY 50_minute_data.csv`) in the project root directory

3. **Run the setup script**:
   ```bash
   run.bat
   ```

   This script will:
   - Create a virtual environment (`.venv`) if it doesn't exist
   - Activate the virtual environment
   - Install all required packages
   - Run the main script

### Manual Installation

If you prefer manual setup:

1. **Create virtual environment**:
   ```bash
   python -m venv .venv
   ```

2. **Activate virtual environment**:
   - Windows: `.venv\Scripts\activate`
   - Linux/Mac: `source .venv/bin/activate`

3. **Install requirements**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the script**:
   ```bash
   python main.py
   ```

## 💻 Usage

### Running the Project

**Option 1: Using the batch script (Recommended)**
```bash
run.bat
```

**Option 2: Manual execution**
```bash
# Activate virtual environment first
.venv\Scripts\activate  # Windows
# or
source .venv/bin/activate  # Linux/Mac

# Run the script
python main.py
```

### What Happens During Execution

The script performs 7 main steps:

1. **Data Loading**: Reads the CSV file
2. **Data Cleaning**: Removes invalid entries
3. **Indicator Calculation**: Computes technical indicators
4. **Target Creation**: Generates trend categories
5. **Feature Preparation**: Prepares data for ML
6. **Model Training**: Trains XGBoost classifier
7. **Model Saving**: Saves trained model to disk

## 📁 Project Structure

```
PricePredictionIndicatorML/
│
├── .venv/                  # Virtual environment (created automatically)
├── NIFTY 50_minute_data.csv # Input data file (required)
├── main.py                  # Main script
├── requirements.txt         # Python dependencies
├── run.bat                  # Windows setup and run script
├── README.md               # This file
└── mymodel1.sav            # Trained model (created after execution)
```

## 🔬 Detailed Calculation Steps

### Step 1: Data Loading

**What it does:**
- Reads the CSV file `NIFTY 50_minute_data.csv` using pandas
- Loads all rows containing: date, open, high, low, close, volume

**Code:**
```python
df = pd.read_csv(CSV_FILE)
```

**Output:** DataFrame with price data

---

### Step 2: Data Cleaning

**What it does:**
- Identifies rows with zero volume
- **Smart handling**: If ALL rows have zero volume (common in some datasets), it keeps all data
- Otherwise, removes rows with zero volume to ensure data quality
- Checks for NaN (missing) values

**Why it matters:**
- Zero volume rows may indicate data quality issues
- However, some datasets legitimately have zero volumes, so the script handles both cases

**Code:**
```python
zero_volume_count = (df['volume'] == 0).sum()
if zero_volume_count == total_rows:
    # Skip removal if all are zero
else:
    # Remove zero volume rows
    df.drop(indexZeros, inplace=True)
```

---

### Step 3: Technical Indicator Calculation

This step calculates 6 primary indicators and 5 slope indicators.

#### 3.1 Primary Indicators

**ATR (Average True Range) - Length: 20**
- **Purpose**: Measures market volatility
- **Calculation**: Average of True Range over 20 periods
- **Formula**: `ATR = Average(TR) where TR = max(high-low, |high-close_prev|, |low-close_prev|)`
- **Interpretation**: Higher ATR = higher volatility

**RSI (Relative Strength Index) - Default length: 14**
- **Purpose**: Identifies overbought/oversold conditions
- **Range**: 0-100
- **Interpretation**: 
  - RSI > 70: Overbought (potential sell signal)
  - RSI < 30: Oversold (potential buy signal)

**Average (Midprice) - Length: 1**
- **Purpose**: Average of high and low prices
- **Formula**: `Average = (High + Low) / 2`
- **Use**: Represents the midpoint of each candle

**Moving Averages (SMA - Simple Moving Average)**
- **MA40**: 40-period moving average
- **MA80**: 80-period moving average  
- **MA160**: 160-period moving average
- **Purpose**: Identify trend direction
- **Formula**: `SMA(n) = Sum(Close prices for n periods) / n`
- **Interpretation**: 
  - Price above MA = Uptrend
  - Price below MA = Downtrend
  - Shorter MA crossing longer MA = Trend change signal

#### 3.2 Slope Indicators

**What it does:**
- Calculates the slope (rate of change) of each indicator using linear regression
- Uses a rolling window of 6 periods (`BACKROLLING_N = 6`)

**Slopes calculated:**
- `slopeMA40`: Rate of change of 40-period MA
- `slopeMA80`: Rate of change of 80-period MA
- `slopeMA160`: Rate of change of 160-period MA
- `AverageSlope`: Rate of change of midprice
- `RSISlope`: Rate of change of RSI

**Calculation Method:**
```python
def get_slope(array):
    y = np.array(array)  # Indicator values
    x = np.arange(len(y))  # Time indices
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    return slope
```

**Why slopes matter:**
- Positive slope = Indicator increasing (bullish momentum)
- Negative slope = Indicator decreasing (bearish momentum)
- Magnitude = Strength of trend

---

### Step 4: Target Category Creation

**What it does:**
- Creates labels for machine learning based on future price movements
- Looks ahead 16 bars (`BARS_UPFRONT = 16`) to determine trend

**Algorithm (`mytarget` function):**

For each data point:
1. **Look ahead** 16 bars into the future
2. **Calculate**:
   - `valueOpenLow`: Maximum difference between next open and subsequent lows
   - `valueOpenHigh`: Minimum difference between next open and subsequent highs
3. **Classify**:
   - **Downtrend (1)**: If price drops by `PIPDIFF_NIFTY` before rising by `PIPDIFF_NIFTY/SLTP_RATIO`
   - **Uptrend (2)**: If price rises by `PIPDIFF_NIFTY` before dropping by `PIPDIFF_NIFTY/SLTP_RATIO`
   - **No trend (0)**: Otherwise

**Parameters:**
- `PIPDIFF_NIFTY = 500 * 1e-5 * 100 = 0.5` (scaled for NIFTY)
- `SLTP_RATIO = 2` (Take Profit / Stop Loss ratio)

**Example:**
- If next open is 10000, and price drops to 9950 (50 points = 0.5%) before rising to 10025, it's classified as **Downtrend (1)**

---

### Step 5: Feature Preparation

**What it does:**
- Selects 11 features for machine learning:
  1. ATR
  2. RSI
  3. Average (midprice)
  4. MA40
  5. MA80
  6. MA160
  7. slopeMA40
  8. slopeMA80
  9. slopeMA160
  10. AverageSlope
  11. RSISlope

- Removes rows with NaN values (required for ML)
- Separates features (X) and target (y)

**Code:**
```python
attributes = ['ATR', 'RSI', 'Average', 'MA40', 'MA80', 'MA160', 
              'slopeMA40', 'slopeMA80', 'slopeMA160', 'AverageSlope', 'RSISlope']
X = df_model[attributes]  # Features
y = df_model["mytarget"]  # Target labels
```

---

### Step 6: Model Training

**What it does:**
- Splits data into training (80%) and testing (20%) sets
- **Uses sequential splitting** (not random) - important for time series data
- Trains XGBoost classifier

**XGBoost (Extreme Gradient Boosting):**
- **Type**: Ensemble learning algorithm
- **Method**: Combines multiple decision trees
- **Advantages**: 
  - Handles non-linear relationships
  - Feature importance built-in
  - Good performance on structured data

**Training Process:**
```python
model = XGBClassifier()
model.fit(X_train, y_train)
```

**Evaluation Metrics:**
- **Train Accuracy**: Performance on training data
- **Test Accuracy**: Performance on unseen test data
- **Random Baseline**: Accuracy of random guessing (for comparison)

**Expected Performance:**
- Test accuracy typically: 35-40%
- This is better than random (33.33% for 3 classes) and indicates the model learns patterns

---

### Step 7: Model Saving

**What it does:**
- Saves the trained model to `mymodel1.sav` using joblib
- Model can be loaded later for predictions without retraining

**Loading the model (for future use):**
```python
import joblib
loaded_model = joblib.load('mymodel1.sav')
predictions = loaded_model.predict(new_data)
```

---

## ⚙️ Configuration Parameters

You can modify these parameters in `main.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CSV_FILE` | `"NIFTY 50_minute_data.csv"` | Input CSV filename |
| `MODEL_FILENAME` | `"mymodel1.sav"` | Output model filename |
| `BACKROLLING_N` | `6` | Window size for slope calculation |
| `PIPDIFF` | `500 * 1e-5` | Base threshold for trend detection |
| `SLTP_RATIO` | `2` | Take Profit / Stop Loss ratio |
| `BARS_UPFRONT` | `16` | Bars to look ahead for target |
| `NIFTY_SCALE_FACTOR` | `100` | Scaling factor for NIFTY prices |

**Adjusting for different markets:**
- For forex: Set `NIFTY_SCALE_FACTOR = 1`
- For stocks: Adjust `NIFTY_SCALE_FACTOR` based on typical price levels

---

## 📊 Output Files

### 1. `mymodel1.sav`
- **Type**: Trained XGBoost model (binary file)
- **Size**: ~1-5 MB (depends on data size)
- **Usage**: Load with `joblib.load()` for predictions

### 2. Console Output
The script prints:
- Data loading statistics
- Cleaning results
- Target distribution
- Model accuracy metrics
- Feature importance rankings
- Sample predictions

---

## 📈 Understanding the Results

### Model Accuracy

**What is good accuracy?**
- **Random baseline**: ~33.33% (for 3 classes)
- **Your model**: Typically 35-40%
- **Interpretation**: Model performs better than random guessing

**Why not higher?**
- Financial markets are inherently unpredictable
- 35-40% accuracy on trend prediction is reasonable
- Model learns patterns but cannot predict all market movements

### Feature Importance

The script shows the top 5 most important features. Higher importance means:
- The feature contributes more to predictions
- Useful for understanding what drives the model's decisions

### Target Distribution

Shows how many samples belong to each category:
- **0 (No trend)**: Usually ~35-40%
- **1 (Downtrend)**: Usually ~30-35%
- **2 (Uptrend)**: Usually ~30-35%

Balanced distribution is ideal for training.

---

## 🔍 Troubleshooting

### Issue: "Could not find CSV file"
**Solution**: Ensure `NIFTY 50_minute_data.csv` is in the same directory as `main.py`

### Issue: "No data remaining after cleaning"
**Solution**: Check your CSV file has valid data. The script handles zero volumes, but other issues might exist.

### Issue: "ValueError: Cannot set a DataFrame..."
**Solution**: This is fixed in the current version. Ensure you're using the latest `main.py`.

### Issue: Low accuracy (<30%)
**Possible causes:**
- Insufficient data (need at least 1000+ rows)
- Market conditions changed significantly
- Parameters need adjustment

**Solutions:**
- Use more historical data
- Adjust `PIPDIFF_NIFTY` and `BARS_UPFRONT`
- Try different technical indicators

### Issue: Virtual environment not activating
**Solution**: 
- Ensure Python is installed correctly
- Try: `python -m venv .venv` manually
- Check Python version: `python --version` (need 3.8+)

### Issue: Package installation fails
**Solution**:
- Update pip: `python -m pip install --upgrade pip`
- Install packages individually to identify problematic ones
- Check internet connection

---

## 📝 Notes

1. **Data Quality**: Ensure your CSV has proper date formatting and numeric values
2. **Computational Time**: Training may take several minutes for large datasets (900K+ rows)
3. **Memory Usage**: Large datasets may require 2-4 GB RAM
4. **Model Reusability**: The saved model can be used for predictions without retraining

---

## 🔮 Future Enhancements

Potential improvements:
- Add more technical indicators (MACD, Bollinger Bands, etc.)
- Implement hyperparameter tuning
- Add model evaluation plots
- Create prediction API
- Support for multiple timeframes
- Real-time prediction capability

---

## 📄 License

This project is provided as-is for educational and research purposes.

---

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

---

## 📧 Support

For questions or issues:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review the code comments in `main.py`
3. Ensure all prerequisites are met

---

**Happy Trading! 📈**


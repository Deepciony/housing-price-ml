"""
Simplified AI Pipeline for Google Colab
"""
import pandas as pd
import numpy as np
import os
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import PowerTransformer, StandardScaler, PolynomialFeatures
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, Ridge
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks, regularizers
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    print("TensorFlow not found.")

# Enable Scrollable Data Tables in Colab
try:
    from google.colab import data_table
    data_table.enable_dataframe_formatter()
    print("✅ Enabled Interactive Scrollable Tables (Google Colab)")
except ImportError:
    print("⚠️ Not running in Google Colab. Interactive tables disabled.")

def load_and_preprocess_data(csv_path='boston_clean.csv'):
    print("\n[Stage 1] Preparing Data...")
    if os.path.exists('boston.csv'):
        df = pd.read_csv('boston.csv')
    else:
        url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
        df = pd.read_csv(url)
        df.to_csv('boston.csv', index=False)
    
    df.rename(columns={'medv': 'MEDV'}, inplace=True)
    
    # --- BEFORE CLEANING SUMMARY ---
    print("\n" + "="*40)
    print("   📊 DATA SUMMARY (Before Cleaning)")
    print("="*40)
    print(f"Total Rows: {df.shape[0]}")
    print(f"Total Columns: {df.shape[1]}")
    print(f"Missing Values: {df.isnull().sum().sum()}")
    print("\n⬇️ Full Data (Scrollable in Colab):")
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df.head().to_string())
    print("-" * 40)

    # Cleaning
    initial_rows = len(df)
    df.dropna(inplace=True)
    
    iso = IsolationForest(contamination=0.05, random_state=42)
    mask = iso.fit_predict(df) != -1
    df = df[mask].reset_index(drop=True)
    
    # --- AFTER CLEANING SUMMARY ---
    print("\n" + "="*40)
    print("   ✨ DATA SUMMARY (After Cleaning)")
    print("="*40)
    print(f"Rows Remaining: {df.shape[0]}")
    print(f"Rows Removed (Outliers/Missing): {initial_rows - len(df)}")
    print("\n⬇️ Full Cleaned Data (Scrollable in Colab):")
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df.head().to_string())
    print("-" * 40)
    
    kmeans = KMeans(n_clusters=7, random_state=42, n_init=10)
    cluster_cols = [c for c in df.columns if c != 'MEDV']
    df['Cluster'] = kmeans.fit_predict(df[cluster_cols])
    df = pd.concat([df, pd.get_dummies(df['Cluster'], prefix='Cluster')], axis=1).drop('Cluster', axis=1)
    
    if 'rm' in df.columns and 'lstat' in df.columns:
        df['rm_lstat'] = df['rm'] * (1 / (1 + df['lstat']))
    if 'dis' in df.columns and 'nox' in df.columns:
        df['dis_nox'] = df['dis'] / (1 + df['nox'])
    if 'tax' in df.columns and 'ptratio' in df.columns:
        df['tax_per_pupil'] = df['tax'] / (1 + df['ptratio'])

    pt = PowerTransformer(method='yeo-johnson')
    skewed = ['crim', 'zn', 'b', 'lstat', 'age']
    for col in skewed:
        if col in df.columns:
            df[f'{col}_trans'] = pt.fit_transform(df[[col]])
            
    X = df.drop('MEDV', axis=1)
    y = df['MEDV']
    return train_test_split(X, y, test_size=0.2, random_state=42)

def train_linear_model(X_train, X_test, y_train, y_test):
    print("\n[Stage 2] Training Linear Regression...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    model = RidgeCV(alphas=np.logspace(-4, 4, 100), cv=5)
    model.fit(X_train_s, y_train)
    
    y_pred = model.predict(X_test_s)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"   ✓ Ridge Regression - R²: {r2:.4f}, RMSE: {rmse:.4f}")
    return r2, rmse, y_pred

def train_polynomial_model(X_train, X_test, y_train, y_test, degree=2):
    print(f"\n[Stage 3] Training Polynomial Regression (Degree {degree})...")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
        ('ridge', Ridge())
    ])
    
    param_grid = {'ridge__alpha': np.logspace(-2, 3, 20)}
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
    grid.fit(X_train, y_train)
    
    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"   ✓ Polynomial (Deg {degree}) - R²: {r2:.4f}, RMSE: {rmse:.4f}")
    return r2, rmse, y_pred

def train_neural_network(X_train, X_test, y_train, y_test):
    if not KERAS_AVAILABLE: return 0, 0, np.zeros(len(y_test))
    print("\n[Stage 4] Training Neural Network...")
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    inputs = keras.Input(shape=(X_train_s.shape[1],))
    x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.001))(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1)(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='huber', metrics=['mae'])
    
    model.fit(X_train_s, y_train, epochs=150, batch_size=32, validation_split=0.2,
              callbacks=[callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)], verbose=0)
    
    y_pred = model.predict(X_test_s, verbose=0).flatten()
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"   ✓ Neural Network - R²: {r2:.4f}, RMSE: {rmse:.4f}")
    return r2, rmse, y_pred

def plot_line_comparison(y_test, predictions_dict):
    """Plot Line Chart for ALL Models"""
    plt.figure(figsize=(14, 6))
    
    # Sort data for distinct visualization
    sorted_indices = np.argsort(y_test.values)
    y_sorted = y_test.values[sorted_indices]
    
    plt.plot(y_sorted, label='Actual Values', color='black', linewidth=3, linestyle='-', alpha=0.8)
    
    markers = ['--', '-.', ':']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    for i, (name, y_pred) in enumerate(predictions_dict.items()):
        y_pred_sorted = y_pred[sorted_indices]
        plt.plot(y_pred_sorted, label=name, color=colors[i%len(colors)], 
                 linestyle=markers[i%len(markers)], alpha=0.9, linewidth=2)
        
    plt.title('Prediction vs Actual (Line Chart)', fontsize=16)
    plt.xlabel('Test Samples (Sorted)', fontsize=12)
    plt.ylabel('House Price (MEDV)', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_scatter(y_test, predictions_dict):
    """Plot Scatter: Actual vs Predicted"""
    plt.figure(figsize=(15, 5))
    
    num_models = len(predictions_dict)
    
    for i, (name, y_pred) in enumerate(predictions_dict.items()):
        plt.subplot(1, num_models, i+1)
        
        # Scatter points
        plt.scatter(y_test, y_pred, alpha=0.6, s=20, edgecolors='w', linewidth=0.5, color='#1f77b4')
        
        # Perfect fit line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Fit')
        
        # Details
        r2 = r2_score(y_test, y_pred)
        plt.title(f'{name}\nR²: {r2:.3f}', fontsize=12)
        plt.xlabel('Actual Price')
        if i == 0: plt.ylabel('Predicted Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.suptitle('Prediction Accuracy (Scatter Plot)', fontsize=16)
    plt.tight_layout()
    plt.show()

def explain_results(results):
    """Explain EVERY model"""
    print("\n" + "="*60)
    print("   📢 DETAILED AI ANALYSIS")
    print("="*60)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['r2'], reverse=True)
    best_score = sorted_results[0][1]['r2']
    
    for rank, (name, data) in enumerate(sorted_results, 1):
        score = data['r2']
        rmse = data['rmse']
        
        print(f"\n{rank}. {name}")
        print(f"   Score: {score:.2%} | Error (RMSE): {rmse:.4f}")
        
        if "Polynomial" in name:
            if rank == 1:
                print("   ✅ REASON: The data contains CURVES (non-linear patterns). This model bent the line to fit them.")
            else:
                print("   ❌ REASON: It overfitted (tried too hard to fit noise) or the data was actually linear.")
        elif "Neural" in name:
            if rank == 1:
                print("   ✅ REASON: Found deep/complex relationships that standard math equations missed.")
            else:
                print("   ❌ REASON: Not enough training data for Deep Learning to outperform simpler models.")
        elif "Linear" in name:
            if rank == 1:
                print("   ✅ REASON: The data is simple and straight. Simpler models generalize better.")
            else:
                print("   ❌ REASON: The data is curved. A straight line cannot fit a curve.")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_preprocess_data()
    
    results = {}
    preds = {}
    
    # Train
    r2_l, rmse_l, pred_l = train_linear_model(X_train, X_test, y_train, y_test)
    results['Linear Regression'] = {'r2': r2_l, 'rmse': rmse_l}
    preds['Linear Regression'] = pred_l
    
    r2_p, rmse_p, pred_p = train_polynomial_model(X_train, X_test, y_train, y_test, degree=2)
    results['Polynomial Regression'] = {'r2': r2_p, 'rmse': rmse_p}
    preds['Polynomial Regression'] = pred_p
    
    if KERAS_AVAILABLE:
        r2_n, rmse_n, pred_n = train_neural_network(X_train, X_test, y_train, y_test)
        results['Neural Network'] = {'r2': r2_n, 'rmse': rmse_n}
        preds['Neural Network'] = pred_n
    
    explain_results(results)
    plot_line_comparison(y_test, preds)
    plot_scatter(y_test, preds)

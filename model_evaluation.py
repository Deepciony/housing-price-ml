"""
Comprehensive Model Evaluation & Comparison
ประเมินและเปรียบเทียบทั้ง 3 โมเดลแบบละเอียด พร้อม Visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# Import models
from model_neural_network import AdvancedNeuralNetwork, KERAS_AVAILABLE
from model_linear_regression import AdvancedLinearRegression
from model_polynomial_regression import AdvancedPolynomialRegression

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

class ComprehensiveModelEvaluation:
    """ประเมินและเปรียบเทียบโมเดลทั้งหมดแบบละเอียด"""
    
    def __init__(self, data_path='boston_clean.csv'):
        self.data_path = data_path
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        
    def load_data(self):
        """โหลดข้อมูล"""
        print("="*70)
        print("   COMPREHENSIVE MODEL EVALUATION")
        print("="*70)
        print("\n[Step 1] Loading Data...")
        
        self.df = pd.read_csv(self.data_path)
        X = self.df.drop('MEDV', axis=1)
        y = self.df['MEDV']
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"✓ Data loaded: {self.df.shape}")
        print(f"  Train: {self.X_train.shape}, Test: {self.X_test.shape}")
        return self
    
    def train_all_models(self):
        """เทรนทุกโมเดล"""
        print("\n[Step 2] Training All Models...")
        
        # 1. Linear Regression
        print("\n  [1/3] Training Linear Regression Models...")
        mlr = AdvancedLinearRegression(self.data_path)
        mlr.load_data()
        mlr.train_all_models()
        mlr.evaluate_comprehensive()
        
        # Get best model based on R2 test score
        if mlr.results:
            best_linear_name = max(mlr.results.items(), key=lambda x: x[1]['r2_test'])[0]
        else:
            # Fallback: evaluate all models and pick best
            best_r2 = -999
            best_linear_name = 'Ridge'
            for name, model in mlr.models.items():
                y_pred = model.predict(mlr.X_test_scaled)
                r2 = r2_score(mlr.y_test, y_pred)
                if r2 > best_r2:
                    best_r2 = r2
                    best_linear_name = name
        
        self.models['Linear'] = mlr.models[best_linear_name]
        self.models['Linear_scaler'] = mlr.scaler
        self.models['Linear_name'] = best_linear_name
        
        # 2. Polynomial Regression
        print("\n  [2/3] Training Polynomial Regression Models...")
        poly = AdvancedPolynomialRegression(self.data_path)
        poly.load_data()
        poly.train_polynomial_models()
        poly.train_interaction_only()
        
        self.models['Polynomial'] = poly.best_model
        best_poly_degree = poly.results_df.iloc[0]['degree']
        self.models['Polynomial_degree'] = best_poly_degree
        
        # 3. Neural Network
        if KERAS_AVAILABLE:
            print("\n  [3/3] Training Neural Network...")
            nn = AdvancedNeuralNetwork(self.data_path)
            nn.load_data()
            nn.build_advanced_model()
            nn.train_with_callbacks()
            
            self.models['NeuralNet'] = nn.model
            self.models['NeuralNet_scaler'] = nn.scaler
        else:
            print("\n  [3/3] Skipping Neural Network (TensorFlow not available)")
        
        print("\n✓ All models trained")
        return self
    
    def make_predictions(self):
        """ทำนายด้วยทุกโมเดล"""
        print("\n[Step 3] Making Predictions...")
        
        # Linear
        X_test_linear = self.models['Linear_scaler'].transform(self.X_test)
        self.predictions['Linear'] = self.models['Linear'].predict(X_test_linear)
        
        # Polynomial
        self.predictions['Polynomial'] = self.models['Polynomial'].predict(self.X_test)
        
        # Neural Network
        if 'NeuralNet' in self.models:
            X_test_nn = self.models['NeuralNet_scaler'].transform(self.X_test)
            self.predictions['NeuralNet'] = self.models['NeuralNet'].predict(X_test_nn, verbose=0).flatten()
        
        print("✓ Predictions complete")
        return self
    
    def calculate_metrics(self):
        """คำนวณ metrics ทุกตัววัด"""
        print("\n[Step 4] Calculating Comprehensive Metrics...")
        
        for model_name, y_pred in self.predictions.items():
            # Basic metrics
            r2 = r2_score(self.y_test, y_pred)
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            mape = mean_absolute_percentage_error(self.y_test, y_pred) * 100
            
            # Additional metrics
            # Adjusted R²
            n = len(self.y_test)
            p = self.X_test.shape[1]
            adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
            
            # Max Error
            max_error = np.max(np.abs(self.y_test - y_pred))
            
            # Residual statistics
            residuals = self.y_test - y_pred
            residual_std = np.std(residuals)
            
            # Prediction intervals (95%)
            prediction_interval_95 = 1.96 * residual_std
            
            # R² by price range
            low_price = self.y_test <= self.y_test.median()
            high_price = self.y_test > self.y_test.median()
            r2_low = r2_score(self.y_test[low_price], y_pred[low_price])
            r2_high = r2_score(self.y_test[high_price], y_pred[high_price])
            
            self.metrics[model_name] = {
                'R² Score': r2,
                'Adjusted R²': adj_r2,
                'RMSE': rmse,
                'MAE': mae,
                'MAPE (%)': mape,
                'Max Error': max_error,
                'Residual Std': residual_std,
                'Pred Interval 95%': prediction_interval_95,
                'R² (Low Prices)': r2_low,
                'R² (High Prices)': r2_high
            }
        
        print("✓ Metrics calculated")
        return self
    
    def create_comparison_table(self):
        """สร้างตารางเปรียบเทียบ"""
        print("\n" + "="*70)
        print("   DETAILED METRICS COMPARISON")
        print("="*70)
        
        df_metrics = pd.DataFrame(self.metrics).T
        
        print("\n📊 Complete Metrics Table:")
        print(df_metrics.round(4).to_string())
        
        # Ranking
        print("\n🏆 Model Rankings:")
        print("-" * 70)
        
        metrics_to_rank = ['R² Score', 'RMSE', 'MAE', 'MAPE (%)']
        rankings = {}
        
        for metric in metrics_to_rank:
            if metric in ['RMSE', 'MAE', 'MAPE (%)']:
                # Lower is better
                sorted_models = df_metrics[metric].sort_values()
            else:
                # Higher is better
                sorted_models = df_metrics[metric].sort_values(ascending=False)
            
            rankings[metric] = list(sorted_models.index)
        
        for metric, ranked_models in rankings.items():
            print(f"\n{metric}:")
            for i, model in enumerate(ranked_models, 1):
                value = df_metrics.loc[model, metric]
                emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
                print(f"  {emoji} {i}. {model:15s}: {value:.4f}")
        
        return df_metrics
    
    def create_visualizations(self):
        """สร้าง visualizations แบบละเอียด"""
        print("\n[Step 5] Creating Visualizations...")
        
        fig = plt.figure(figsize=(18, 12))
        
        # 1. Actual vs Predicted (3 subplots)
        for i, (model_name, y_pred) in enumerate(self.predictions.items(), 1):
            ax = plt.subplot(3, 3, i)
            
            # Scatter plot
            plt.scatter(self.y_test, y_pred, alpha=0.5, s=50)
            
            # Perfect prediction line
            min_val = min(self.y_test.min(), y_pred.min())
            max_val = max(self.y_test.max(), y_pred.max())
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
            
            plt.xlabel('Actual Price', fontsize=10)
            plt.ylabel('Predicted Price', fontsize=10)
            plt.title(f'{model_name}\nR² = {self.metrics[model_name]["R² Score"]:.4f}', fontsize=11, fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 2. Residual Plots
        for i, (model_name, y_pred) in enumerate(self.predictions.items(), 1):
            ax = plt.subplot(3, 3, i + 3)
            
            residuals = self.y_test - y_pred
            plt.scatter(y_pred, residuals, alpha=0.5, s=50)
            plt.axhline(y=0, color='r', linestyle='--', lw=2)
            
            plt.xlabel('Predicted Price', fontsize=10)
            plt.ylabel('Residuals', fontsize=10)
            plt.title(f'{model_name} - Residual Plot\nStd = {self.metrics[model_name]["Residual Std"]:.3f}', fontsize=11, fontweight='bold')
            plt.grid(True, alpha=0.3)
        
        # 3. Error Distribution
        for i, (model_name, y_pred) in enumerate(self.predictions.items(), 1):
            ax = plt.subplot(3, 3, i + 6)
            
            errors = self.y_test - y_pred
            plt.hist(errors, bins=30, alpha=0.7, edgecolor='black')
            plt.axvline(x=0, color='r', linestyle='--', lw=2)
            
            plt.xlabel('Prediction Error', fontsize=10)
            plt.ylabel('Frequency', fontsize=10)
            plt.title(f'{model_name} - Error Distribution\nMAE = {self.metrics[model_name]["MAE"]:.3f}', fontsize=11, fontweight='bold')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_evaluation_plots.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: model_evaluation_plots.png")
        
        # 4. Comparison Bar Chart
        fig2, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        df_metrics_plot = pd.DataFrame(self.metrics).T
        
        # R² Score
        axes[0, 0].bar(df_metrics_plot.index, df_metrics_plot['R² Score'], color=['#3498db', '#e74c3c', '#2ecc71'])
        axes[0, 0].set_ylabel('R² Score', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('R² Score Comparison (Higher is Better)', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        for i, v in enumerate(df_metrics_plot['R² Score']):
            axes[0, 0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
        
        # RMSE
        axes[0, 1].bar(df_metrics_plot.index, df_metrics_plot['RMSE'], color=['#3498db', '#e74c3c', '#2ecc71'])
        axes[0, 1].set_ylabel('RMSE', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('RMSE Comparison (Lower is Better)', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        for i, v in enumerate(df_metrics_plot['RMSE']):
            axes[0, 1].text(i, v + 0.1, f'{v:.3f}', ha='center', fontweight='bold')
        
        # MAE
        axes[1, 0].bar(df_metrics_plot.index, df_metrics_plot['MAE'], color=['#3498db', '#e74c3c', '#2ecc71'])
        axes[1, 0].set_ylabel('MAE', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('MAE Comparison (Lower is Better)', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        for i, v in enumerate(df_metrics_plot['MAE']):
            axes[1, 0].text(i, v + 0.1, f'{v:.3f}', ha='center', fontweight='bold')
        
        # MAPE
        axes[1, 1].bar(df_metrics_plot.index, df_metrics_plot['MAPE (%)'], color=['#3498db', '#e74c3c', '#2ecc71'])
        axes[1, 1].set_ylabel('MAPE (%)', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('MAPE Comparison (Lower is Better)', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        for i, v in enumerate(df_metrics_plot['MAPE (%)']):
            axes[1, 1].text(i, v + 0.3, f'{v:.2f}%', ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('model_comparison_bars.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: model_comparison_bars.png")
        
        plt.close('all')
        return self
    
    def print_final_summary(self):
        """สรุปผลสุดท้าย"""
        print("\n" + "="*70)
        print("   FINAL EVALUATION SUMMARY")
        print("="*70)
        
        # Best overall
        best_model = max(self.metrics.items(), key=lambda x: x[1]['R² Score'])
        
        print(f"\n🏆 BEST OVERALL MODEL: {best_model[0]}")
        print(f"   R² Score: {best_model[1]['R² Score']:.5f}")
        print(f"   RMSE: {best_model[1]['RMSE']:.5f}")
        print(f"   MAE: {best_model[1]['MAE']:.5f}")
        print(f"   MAPE: {best_model[1]['MAPE (%)']:.2f}%")
        
        # Best for different scenarios
        print("\n📋 BEST MODEL FOR EACH SCENARIO:")
        print("-" * 70)
        
        # Low prices
        best_low = max(self.metrics.items(), key=lambda x: x[1]['R² (Low Prices)'])
        print(f"  Low Prices (<${self.y_test.median():.1f}k): {best_low[0]}")
        print(f"    R² = {best_low[1]['R² (Low Prices)']:.4f}")
        
        # High prices
        best_high = max(self.metrics.items(), key=lambda x: x[1]['R² (High Prices)'])
        print(f"  High Prices (>=${self.y_test.median():.1f}k): {best_high[0]}")
        print(f"    R² = {best_high[1]['R² (High Prices)']:.4f}")
        
        # Production readiness
        print("\n✅ PRODUCTION READINESS:")
        for model_name, metrics in self.metrics.items():
            r2 = metrics['R² Score']
            if r2 > 0.90:
                status = "🟢 Excellent - Production Ready"
            elif r2 > 0.85:
                status = "🟡 Very Good - Recommended"
            elif r2 > 0.80:
                status = "🟠 Good - Acceptable"
            else:
                status = "🔴 Needs Improvement"
            
            print(f"  {model_name:15s}: {status}")
        
        print("\n" + "="*70)
        print("   EVALUATION COMPLETED")
        print("="*70)
        
    def run_full_evaluation(self):
        """รันการประเมินผลทั้งหมด"""
        self.load_data()
        self.train_all_models()
        self.make_predictions()
        self.calculate_metrics()
        df_metrics = self.create_comparison_table()
        self.create_visualizations()
        self.print_final_summary()
        
        return df_metrics

if __name__ == "__main__":
    evaluator = ComprehensiveModelEvaluation()
    results = evaluator.run_full_evaluation()
    
    print(f"\n✅ Evaluation complete!")
    print(f"📊 Check generated images:")
    print(f"   - model_evaluation_plots.png")
    print(f"   - model_comparison_bars.png")

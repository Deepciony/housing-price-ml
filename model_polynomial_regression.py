"""
Advanced Polynomial Regression
การถดถอยพหุนาม พร้อม Grid Search และ Cross-Validation
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import time

class AdvancedPolynomialRegression:
    """Advanced Polynomial Regression with Automated Degree Selection"""
    
    def __init__(self, data_path='boston_clean.csv', callback=None):
        self.data_path = data_path
        self.models = {}
        self.best_model = None
        self.results_df = pd.DataFrame()
        self.callback = callback
        self.execution_log = []

    def log(self, message):
        """Log progress to callback and internal list"""
        timestamp = time.strftime("%H:%M:%S")
        full_msg = f"[{timestamp}] {message}"
        self.execution_log.append(full_msg)
        if self.callback:
            self.callback(message)
        print(full_msg)
        
    def load_data(self):
        """โหลดข้อมูลที่เตรียมไว้"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Clean data not found: {self.data_path}")
        
        self.df = pd.read_csv(self.data_path)
        self.log(f"✓ Loaded enhanced data: {self.df.shape}")
        
        X = self.df.drop('MEDV', axis=1)
        y = self.df['MEDV']
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        return self
    
    def run(self, params=None):
        """รันทั้งหมด (Auto or Manual)"""
        start_time = time.time()
        print("="*70)
        print("   ADVANCED POLYNOMIAL REGRESSION")
        print("="*70)
        
        self.load_data()
        self.results_df = pd.DataFrame() # Reset

        if params:
            # === MANUAL MODE ===
            self.log(f"🛠️ Manual Tuning Mode: {params}")
            degree = int(params.get('degree', 2))
            include_bias = params.get('include_bias', False)
            interaction_only = params.get('interaction_only', False)
            alpha = params.get('alpha', 1.0)
            
            model_type = params.get('model_type', 'Ridge')
            
            self.log(f"🔹 Training Degree {degree} with {model_type} (Interaction: {interaction_only}, Bias: {include_bias}, Alpha: {alpha})...")
            
            # Select Regressor
            if model_type == 'Lasso':
                regressor = Lasso(alpha=alpha, max_iter=10000)
                step_name = 'lasso'
            else:
                regressor = Ridge(alpha=alpha)
                step_name = 'ridge'

            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=degree, include_bias=include_bias, interaction_only=interaction_only)),
                (step_name, regressor)
            ])
            
            # If Alpha is fixed by user, just fit. 
            # If we want to support auto-alpha even in manual mode, we need logic.
            # But here user provides specific alpha.
            pipeline.fit(self.X_train, self.y_train)
            
            self.best_model = pipeline
            self.models[f'Manual_{model_type}_Deg{degree}'] = pipeline
            
            # Evaluate
            y_pred = pipeline.predict(self.X_test)
            r2 = r2_score(self.y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            mae = mean_absolute_error(self.y_test, y_pred)
            
            n_features = pipeline.named_steps['poly'].n_output_features_
            best_alpha = pipeline.named_steps[step_name].alpha
            
            # CV
            cv_score = cross_val_score(pipeline, self.X_train, self.y_train, cv=5, scoring='r2').mean()
            
            self.results_df = pd.DataFrame([{
                'degree': degree,
                'n_features': n_features,
                'alpha': best_alpha,
                'cv_score': cv_score,
                'r2': r2,
                'rmse': rmse,
                'mae': mae
            }])
            
            self.log(f"✅ Finished. R²={r2:.4f}, CV={cv_score:.4f}")
            
            # Manual Config
            self.results_df['config'] = [params]

        else:
            # === AUTO-TUNE MODE ===
            self.train_polynomial_models()
            self.train_interaction_only()
            
            if not self.results_df.empty:
                self.results_df = self.results_df.sort_values('r2', ascending=False)
                best_degree = self.results_df.iloc[0]['degree']
                # Check if it's interaction only (string) or int
                if str(best_degree) == 'Interaction':
                    self.best_model = self.models['Interaction_Only']
                else:
                    self.best_model = self.models[f'Degree_{int(best_degree)}']
        
        # Comprehensive Eval runs on self.best_model
        results = self.evaluate_comprehensive()
        
        end_time = time.time()
        self.execution_time = end_time - start_time
        self.log(f"✨ Workflow Completed in {self.execution_time:.2f} seconds")
        
        return results, self.execution_log, self.execution_time

    def train_polynomial_models(self):
        """เทรนโมเดล Polynomial หลาย degrees พร้อม Regularization"""
        self.log("🚀 Starting Polynomial Search (Degrees 1-3)...")
        
        degrees = [1, 2, 3]  # Test degrees 1, 2, 3
        results = []
        
        for degree in degrees:
            self.log(f"🔹 Testing Polynomial Degree {degree}...")
            
            # Pipeline: Scale → Polynomial → Ridge
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                ('ridge', Ridge())
            ])
            
            # Grid Search for optimal alpha
            param_grid = {
                'ridge__alpha': np.logspace(-2, 3, 50)
            }
            
            grid_search = GridSearchCV(
                pipeline,
                param_grid,
                cv=5,
                scoring='r2',
                n_jobs=-1
            )
            
            grid_search.fit(self.X_train, self.y_train)
            
            best_pipeline = grid_search.best_estimator_
            self.models[f'Degree_{degree}'] = best_pipeline
            
            # Get feature count
            n_features = best_pipeline.named_steps['poly'].n_output_features_
            best_alpha = best_pipeline.named_steps['ridge'].alpha
            
            self.log(f"   ✓ Degree {degree} Finished. Best Alpha: {best_alpha:.2f}, CV Score: {grid_search.best_score_:.4f}")
            
            # Evaluate on test set
            y_pred = best_pipeline.predict(self.X_test)
            r2 = r2_score(self.y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            mae = mean_absolute_error(self.y_test, y_pred)
            
            results.append({
                'degree': degree,
                'n_features': n_features,
                'alpha': best_alpha,
                'cv_score': grid_search.best_score_,
                'r2': r2,
                'rmse': rmse,
                'mae': mae,
                'config': {'degree': degree, 'alpha': best_alpha, 'interaction_only': False, 'include_bias': False}
            })
        
        self.results_df = pd.DataFrame(results).sort_values('r2', ascending=False)
        return self
    
    def train_interaction_only(self):
        """เทรนโมเดลที่ใช้ Interaction Features เท่านั้น"""
        self.log("🔹 Testing Interaction-Only Models (No squared terms)...")
        
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('poly', PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)),
            ('ridge', Ridge())
        ])
        
        # Grid Search
        param_grid = {'ridge__alpha': np.logspace(-2, 3, 50)}
        grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1)
        grid_search.fit(self.X_train, self.y_train)
        
        best_pipeline = grid_search.best_estimator_
        self.models['Interaction_Only'] = best_pipeline
        
        n_features = best_pipeline.named_steps['poly'].n_output_features_
        best_alpha = best_pipeline.named_steps['ridge'].alpha
        
        print(f"    Features created: {n_features} (interactions only)")
        print(f"    Best alpha: {best_alpha:.4f}")
        print(f"    Best CV score: {grid_search.best_score_:.5f}")
        
        y_pred = best_pipeline.predict(self.X_test)
        r2 = r2_score(self.y_test, y_pred)
        
        # Add to results
        new_row = pd.DataFrame([{
            'degree': 'Interaction',
            'n_features': n_features,
            'alpha': best_alpha,
            'cv_score': grid_search.best_score_,
            'r2': r2,
            'rmse': np.sqrt(mean_squared_error(self.y_test, y_pred)),
            'mae': mean_absolute_error(self.y_test, y_pred)
        }])
        self.results_df = pd.concat([self.results_df, new_row], ignore_index=True)
        self.results_df = self.results_df.sort_values('r2', ascending=False)
        
        return self
    
    def evaluate_comprehensive(self):
        """ประเมินผลแบบละเอียด"""
        print("\n" + "="*70)
        print("   ADVANCED POLYNOMIAL REGRESSION RESULTS")
        print("="*70)
        
        if self.results_df.empty:
            self.log("⚠️ No results to evaluate.")
            return self.results_df
            
        print("\nModel Comparison:")
        display_df = self.results_df.copy()
        display_df['degree'] = display_df['degree'].astype(str)
        
        if self.callback:
             self.callback("\n📊 Evaluation Summary:")
             for _, row in display_df.iterrows():
                 self.callback(f"   ► Degree {row['degree']}: R²={row['r2']:.4f}, CV={row['cv_score']:.4f}")
        else:
             print(display_df[['degree', 'n_features', 'r2', 'rmse', 'cv_score']].to_string(index=False))
        
        # Best model
        best = self.results_df.iloc[0]
        print(f"\n🏆 Best Configuration: Degree {best['degree']}")
        print(f"   R² Score: {best['r2']:.5f}")
        print(f"   RMSE: {best['rmse']:.5f}")
        print(f"   MAE: {best['mae']:.5f}")
        print(f"   CV Score: {best['cv_score']:.5f}")
        print(f"   Features: {int(best['n_features'])}")
        print(f"   Regularization (α): {best['alpha']:.4f}")
        
        # Cross-validation scores for best model
        # Using self.best_model which should be set
        if self.best_model:
            cv_scores = cross_val_score(
                self.best_model,
                self.X_train,
                self.y_train,
                cv=10,
                scoring='r2'
            )
            print(f"\n10-Fold CV: {cv_scores.mean():.5f} (±{cv_scores.std()*2:.5f})")
            
            # Sample predictions
            y_pred = self.best_model.predict(self.X_test)
            mape = np.mean(np.abs((self.y_test - y_pred) / self.y_test)) * 100
            print(f"MAPE: {mape:.2f}%")
            
            print("\nSample Predictions (Best Model):")
            comparison = pd.DataFrame({
                'Actual': self.y_test.values[:8],
                'Predicted': y_pred[:8],
                'Error': np.abs(self.y_test.values[:8] - y_pred[:8]),
                'Error %': np.abs((self.y_test.values[:8] - y_pred[:8]) / self.y_test.values[:8] * 100)
            })
            print(comparison.round(2).to_string(index=False))
        
        print("="*70)
        return self.results_df
    
    def get_chart_data(self):
        """Return data for plotting"""
        if self.best_model:
            y_pred = self.best_model.predict(self.X_test)
            return {
                "y_actual": self.y_test.tolist(),
                "y_pred": y_pred.tolist()
            }
        return {"y_actual": [], "y_pred": []} 

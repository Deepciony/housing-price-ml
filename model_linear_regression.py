"""
Advanced Multiple Linear Regression
การถดถอยเชิงเส้นพหุคูณ พร้อมการวิเคราะห์เชิงสถิติครบถ้วน
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, RidgeCV, LassoCV, ElasticNetCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy import stats
import time

class AdvancedLinearRegression:
    """Advanced Multiple Linear Regression with Statistical Analysis"""
    
    def __init__(self, data_path='boston_clean.csv', callback=None):
        self.data_path = data_path
        self.models = {}
        self.results = pd.DataFrame() 
        self.callback = callback
        self.execution_log = []
        self.best_config = {}  # Store parameters of the best models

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
        
        # Scaling (Critical for Regularized Models)
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return self
    
    def run(self, params=None):
        """รันโมเดล (Auto-Tune or Manual)"""
        start_time = time.time()
        print("="*70)
        print("   ADVANCED PREDICTIVE MODELING (LINEAR)")
        print("="*70)
        
        self.load_data()
        self.results = pd.DataFrame() # Reset results

        if params:
            # === MANUAL MODE ===
            self.log(f"🛠️ Manual Tuning Mode: {params}")
            solver = params.get('solver', 'Ridge')
            alpha = params.get('alpha', 1.0)
            
            # Ultra-Granular Params
            fit_intercept = params.get('fit_intercept', True)
            max_iter = int(params.get('max_iter', 1000))
            tol = params.get('tol', 0.001)
            l1_ratio = params.get('l1_ratio', 0.5) # ElasticNet only
            positive = params.get('positive', False)
            random_state = int(params.get('random_state', 42))
            selection = params.get('selection', 'cyclic') # Lasso/EN
            
            if solver == 'Ridge':
                # FIX: Get ridge_solver from params
                r_solver = params.get('ridge_solver', 'auto')

                # Ridge with positive constraint is not supported.
                if positive:
                    self.log("⚠️ Warning: Ridge does not support 'Positive Coefficients'. Ignoring this setting.")
                
                # Filter valid args for Ridge
                valid_args = {'alpha': alpha, 'fit_intercept': fit_intercept, 'max_iter': max_iter, 'tol': tol, 'solver': r_solver}
                if r_solver in ['sag', 'saga']:
                    valid_args['random_state'] = random_state
                
                model = Ridge(**valid_args)
                
            elif solver == 'Lasso':
                model = Lasso(alpha=alpha, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, positive=positive, random_state=random_state, selection=selection)
            elif solver == 'ElasticNet':
                model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, positive=positive, random_state=random_state, selection=selection)
            else:
                model = LinearRegression(fit_intercept=fit_intercept, positive=positive)
                
            model.fit(self.X_train_scaled, self.y_train)
            
            # Manual Evaluation
            y_pred = model.predict(self.X_test_scaled)
            r2 = r2_score(self.y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            mae = mean_absolute_error(self.y_test, y_pred)
            
            # CV for manual model
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5, scoring='r2')
            
            self.results = pd.DataFrame([{
                'Model': f"{solver} (Manual)",
                'Alpha': alpha,
                'R² Test': r2,
                'RMSE': rmse,
                'MAE': mae,
                'CV R² (Mean)': cv_scores.mean(),
                'CV Std': cv_scores.std()
            }])
            self.models['Manual'] = model
            self.log(f"✅ Trained {solver} | α={alpha} | Pos={positive} | R²={r2:.4f}")

        else:
            # === AUTO-TUNE MODE ===
            self.train_all_linear_models()
        
        end_time = time.time()
        self.execution_time = end_time - start_time
        
        # Ensure results is sorted if multiple (Auto Mode) or just returned (Manual)
        if not self.results.empty and 'CV Mean' in self.results.columns:
             self.results = self.results.sort_values(by='CV Mean', ascending=False)

        return self.results, self.execution_log, self.execution_time

    def train_all_linear_models(self):
        """เทรนทุกโมเดล Linear พร้อม Hyperparameter Tuning"""
        self.log("🚀 Starting Matrix Training...")
        
        # 1. OLS - Ordinary Least Squares
        self.log("🔹 [1/4] Training OLS (Standard Linear)...")
        ols = LinearRegression()
        ols.fit(self.X_train_scaled, self.y_train)
        self._evaluate_model(ols, "OLS Linear Regression")
        
        # 2. Ridge - L2 Regularization with CV
        self.log("🔹 [2/4] Training Ridge using 10-Fold CV...")
        ridge = RidgeCV(alphas=np.logspace(-4, 4, 100), cv=10, scoring='r2')
        ridge.fit(self.X_train_scaled, self.y_train)
        self._evaluate_model(ridge, f"Ridge (Alpha={ridge.alpha_:.2f})", alpha=ridge.alpha_)
        
        # 3. Lasso - L1 Regularization + Feature Selection
        self.log("🔹 [3/4] Training Lasso (Feature Selection Mode)...")
        lasso = LassoCV(alphas=np.logspace(-4, 1, 100), cv=10, random_state=42, max_iter=10000)
        lasso.fit(self.X_train_scaled, self.y_train)
        self._evaluate_model(lasso, f"Lasso (Alpha={lasso.alpha_:.4f})", alpha=lasso.alpha_)
        
        # 4. ElasticNet - L1 + L2 Hybrid
        self.log("🔹 [4/4] Training ElasticNet (Hybrid Penalty)...")
        elastic = ElasticNetCV(
            alphas=np.logspace(-4, 1, 50), l1_ratio=np.linspace(0.1, 0.9, 9),
            cv=10, random_state=42, max_iter=10000
        )
        elastic.fit(self.X_train_scaled, self.y_train)
        self._evaluate_model(elastic, f"ElasticNet (Alpha={elastic.alpha_:.4f})", alpha=elastic.alpha_)
        
        self.log("✅ All Linear Models Optimized")
        return self
    
    def _evaluate_model(self, model, name, alpha=None):
        """Helper to evaluate and store model (Used in Auto-Mode)"""
        y_pred = model.predict(self.X_test_scaled)
        
        r2 = r2_score(self.y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        mae = mean_absolute_error(self.y_test, y_pred)
        
        # Extract Config
        config = {'model': name}
        if hasattr(model, 'alpha_'): config['alpha'] = model.alpha_
        if hasattr(model, 'l1_ratio_'): config['l1_ratio'] = model.l1_ratio_
        if hasattr(model, 'intercept_'): config['intercept'] = model.intercept_
        if hasattr(model, 'n_iter_'): config['iterations'] = model.n_iter_
        
        self.best_config[name] = config
        
        self.results = pd.concat([self.results, pd.DataFrame([{
            'Model': name,
            'Alpha': alpha if alpha else (model.alpha_ if hasattr(model, 'alpha_') else 0),
            'R² Test': r2,
            'RMSE': rmse,
            'MAE': mae,
            'CV R² (Mean)': cross_val_score(model, self.X_train_scaled, self.y_train, cv=5, scoring='r2').mean(),
            'CV Std': 0
        }])], ignore_index=True)
        
        self.models[name] = model
        
        cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5, scoring='r2')
        
        res = {
            'Model': name,
            'Alpha': alpha,
            'R² Test': r2,
            'RMSE': rmse,
            'MAE': mae,
            'CV R² (Mean)': cv_scores.mean(),
            'CV Std': cv_scores.std()
        }
        
        if self.results.empty:
            self.results = pd.DataFrame([res])
        else:
            self.results = pd.concat([self.results, pd.DataFrame([res])], ignore_index=True)
            
        self.models[name] = model

    def get_chart_data(self):
        """Return data for plotting (Manual or Best Auto)"""
        if 'Manual' in self.models:
            model = self.models['Manual']
        elif not self.results.empty:
            best_name = self.results.iloc[0]['Model']
            model = self.models.get(best_name)
        else:
            return {"y_actual": [], "y_pred": []}
            
        if model:
            y_pred = model.predict(self.X_test_scaled)
            return {
                "y_actual": self.y_test.tolist(),
                "y_pred": y_pred.tolist()
            }
        return {"y_actual": [], "y_pred": []}

"""
Advanced Neural Network Model
Deep Learning แบบ State-of-the-Art สำหรับ Regression
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import time

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks, regularizers
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    print("⚠ TensorFlow not installed. Install: pip install tensorflow")

class AdvancedNeuralNetwork:
    """State-of-the-Art Neural Network with Advanced Architecture"""
    
    def __init__(self, data_path='boston_clean.csv', callback=None):
        self.data_path = data_path
        self.model = None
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
        
        # Scaling (Critical for Neural Networks)
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return self
    
    def build_custom_model(self, hidden_layers=[64, 32], lr=0.001, 
                           activation='relu', optimizer_name='Adam', 
                           loss_name='mse', dropout_rate=0.2, use_batch_norm=True,
                           kernel_initializer='glorot_uniform', l2_reg=0.001, momentum=0.0):
        """สร้างโมเดลตามที่ User กำหนด (Manual Mode)"""
        self.log(f"🧠 Building Custom: Layers={hidden_layers}, Act={activation}, Opt={optimizer_name}, Init={kernel_initializer}")
        
        n_features = self.X_train_scaled.shape[1]
        model = keras.Sequential()
        model.add(keras.Input(shape=(n_features,)))
        
        for units in hidden_layers:
            model.add(layers.Dense(units, activation=activation, kernel_regularizer=regularizers.l2(l2_reg), kernel_initializer=kernel_initializer))
            if use_batch_norm:
                model.add(layers.BatchNormalization())
            if dropout_rate > 0:
                model.add(layers.Dropout(dropout_rate))
            
        model.add(layers.Dense(1, activation='linear'))
        
        # Select Optimizer
        if optimizer_name == 'SGD':
            optimizer = keras.optimizers.SGD(learning_rate=lr, momentum=momentum)
        elif optimizer_name == 'RMSprop':
            optimizer = keras.optimizers.RMSprop(learning_rate=lr, momentum=momentum)
        else:
            optimizer = keras.optimizers.Adam(learning_rate=lr)
            
        model.compile(optimizer=optimizer, loss=loss_name, metrics=['mae'])
        
        self.model = model
        return self

    def build_advanced_model(self):
        """สร้าง Advanced Neural Network Architecture (Auto Mode)"""
        self.log("🧠 Building Deep Learning Architecture...")
        if not KERAS_AVAILABLE:
            raise ImportError("TensorFlow not available")
        
        n_features = self.X_train_scaled.shape[1]
        
        # Advanced Architecture with Residual Connections
        inputs = keras.Input(shape=(n_features,))
        
        # Block 1: Initial Processing
        x = layers.Dense(
            256, 
            kernel_regularizer=regularizers.l2(0.001),
            kernel_initializer='he_normal'
        )(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # Block 2: Deep Processing with Residual
        x1 = x
        x = layers.Dense(
            128, 
            kernel_regularizer=regularizers.l2(0.001),
            kernel_initializer='he_normal'
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Dropout(0.25)(x)
        
        # Residual connection
        if x1.shape[-1] != 128:
            x1 = layers.Dense(128)(x1)
        x = layers.Add()([x, x1])
        x = layers.Activation('relu')(x)
        
        # Block 3: Refinement
        x = layers.Dense(
            64, 
            activation='relu',
            kernel_regularizer=regularizers.l2(0.001)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(
            32, 
            activation='relu',
            kernel_regularizer=regularizers.l2(0.001)
        )(x)
        x = layers.Dropout(0.15)(x)
        
        # Output layer
        outputs = layers.Dense(1, activation='linear')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        # Advanced optimizer
        optimizer = keras.optimizers.Adam(
            learning_rate=0.001,
            beta_1=0.9,
            beta_2=0.999
        )
        
        model.compile(
            optimizer=optimizer,
            loss='huber',  # Robust to outliers
            metrics=['mae', 'mse']
        )
        
        self.model = model
        print("✓ Advanced architecture built")
        print(f"  Total parameters: {model.count_params():,}")
        return self
    
    def train_with_callbacks(self, epochs=300, validation_split=0.2, 
                             early_stop_patience=30, reduce_lr_patience=15, reduce_lr_factor=0.5,
                             batch_size=32, shuffle=True):
        """เทรนด้วย Advanced Callbacks"""
        self.log(f"🚀 Starting Training (Epochs={epochs}, ES={early_stop_patience}, ReduceLR={reduce_lr_patience})...")
        
        # Custom callback for logging
        # Custom callback for logging
        class StreamlitCallback(callbacks.Callback):
            def __init__(self, outer_self, total_epochs):
                self.outer = outer_self
                self.total_epochs = total_epochs
            
            def on_epoch_end(self, epoch, logs=None):
                progress = (epoch + 1) / self.total_epochs
                
                # Log status every 10% or last epoch
                if (epoch + 1) % max(1, self.total_epochs // 10) == 0 or (epoch + 1) == self.total_epochs:
                    loss = logs.get('loss', 0)
                    val_loss = logs.get('val_loss', 0)
                    self.outer.log(f"   ⏳ Epoch {epoch+1}/{self.total_epochs} ({int(progress*100)}%): Loss {loss:.4f} | Val Loss {val_loss:.4f}")
                
                # Force update progress if callback supports it (implicit via log parsing or direct call if we added it)
                # For now, we rely on the log message. To make it a real bar, app.py needs to parse "X%" or we pass a progress callback.
                # However, the user said "loading bar". app.py's log_step might be using st.spinner or st.progress.
                # Let's check app.py log_step.
                pass

        # Advanced callbacks
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=early_stop_patience,
            restore_best_weights=True,
            verbose=0,
            mode='min'
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=0,
            mode='min'
        )
        
        # Train with validation split
        history = self.model.fit(
            self.X_train_scaled, 
            self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop, reduce_lr, StreamlitCallback(self, epochs)],
            verbose=0,
            shuffle=shuffle
        )
        
        epochs_trained = len(history.history['loss'])
        self.log(f"✓ Training complete ({epochs_trained} epochs)")
        return self
    
    def evaluate_comprehensive(self):
        """ประเมินผลแบบละเอียด"""
        self.log("📊 Running Final Evaluation...")
        # Test set evaluation
        y_pred = self.model.predict(self.X_test_scaled, verbose=0).flatten()
        
        r2 = r2_score(self.y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        mae = mean_absolute_error(self.y_test, y_pred)
        
        # Calculate additional metrics
        mape = np.mean(np.abs((self.y_test - y_pred) / self.y_test)) * 100
        
        print("\n" + "="*70)
        print("   ADVANCED NEURAL NETWORK RESULTS")
        print("="*70)
        print(f"\nTest Set Performance:")
        print(f"  R² Score:  {r2:.5f}  {'🔥 Excellent' if r2 > 0.90 else '✓ Very Good' if r2 > 0.85 else '✓ Good'}")
        print(f"  RMSE:      {rmse:.5f}")
        print(f"  MAE:       {mae:.5f}")
        print(f"  MAPE:      {mape:.2f}%")
        
        # Cross-validation
        self.log("🔁 Running 5-Fold Cross-Validation...")
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(self.X_train_scaled), 1):
            X_fold_train = self.X_train_scaled[train_idx]
            y_fold_train = self.y_train.iloc[train_idx]
            X_fold_val = self.X_train_scaled[val_idx]
            y_fold_val = self.y_train.iloc[val_idx]
            
            # Build and train model for this fold
            # Note: For CV, we use a slightly simpler model architecture to save time, 
            # or we could duplicate the exact architecture logic.
            # Here we use a standard helper for robustness.
            fold_model = self._build_fold_model()
            fold_model.fit(
                X_fold_train, y_fold_train,
                epochs=50, # Reduced epochs for CV
                batch_size=32,
                verbose=0,
                validation_data=(X_fold_val, y_fold_val),
                callbacks=[callbacks.EarlyStopping(patience=10, restore_best_weights=True, verbose=0)]
            )
            
            y_fold_pred = fold_model.predict(X_fold_val, verbose=0).flatten()
            fold_r2 = r2_score(y_fold_val, y_fold_pred)
            cv_scores.append(fold_r2)
        
        print(f"  CV R² Score: {np.mean(cv_scores):.5f} (±{np.std(cv_scores)*2:.5f})")
        
        # Sample predictions
        print("\nSample Predictions:")
        comparison = pd.DataFrame({
            'Actual': self.y_test.values[:8],
            'Predicted': y_pred[:8],
            'Error': np.abs(self.y_test.values[:8] - y_pred[:8]),
            'Error %': np.abs((self.y_test.values[:8] - y_pred[:8]) / self.y_test.values[:8] * 100)
        })
        print(comparison.round(2).to_string(index=False))
        print("="*70)
        
        return {
            'R2': r2, 
            'RMSE': rmse, 
            'MAE': mae, 
            'MAPE': mape,
            'CV_R2_mean': np.mean(cv_scores),
            'CV_R2_std': np.std(cv_scores)
        }
    
    def _build_fold_model(self):
        """สร้างโมเดลสำหรับแต่ละ fold"""
        n_features = self.X_train_scaled.shape[1]
        model = keras.Sequential([
            keras.Input(shape=(n_features,)),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='linear')
        ])
        model.compile(optimizer='adam', loss='huber', metrics=['mae'])
        return model
    
    def run(self, params=None):
        """รันทั้งหมด (Auto or Manual)"""
        start_time = time.time()
        print("="*70)
        print("   ADVANCED NEURAL NETWORK MODEL")
        print("="*70)
        
        self.load_data()
        
        if params:
             # === MANUAL MODE ===
             self.log(f"🛠️ Manual Tuning: {params}")
             layers_config = params.get('layers', [64, 32])
             lr = params.get('lr', 0.001)
             epochs = params.get('epochs', 100)
             
             # Ultra-Granular Params
             activation = params.get('activation', 'relu')
             optimizer_name = params.get('optimizer', 'Adam')
             loss_name = params.get('loss', 'mse')
             dropout_rate = params.get('dropout_rate', 0.2)
             use_batch_norm = params.get('batch_norm', True)
             validation_split = params.get('validation_split', 0.2)
             
             # Max Params
             kernel_initializer = params.get('kernel_initializer', 'glorot_uniform')
             early_stop_patience = params.get('early_stop_patience', 30)
             reduce_lr_patience = params.get('reduce_lr_patience', 15)
             reduce_lr_patience = params.get('reduce_lr_patience', 15)
             reduce_lr_factor = params.get('reduce_lr_factor', 0.5)
             
             # New Params
             batch_size = params.get('batch_size', 32)
             l2_reg = params.get('l2', 0.001)
             momentum = params.get('momentum', 0.0)
             shuffle = params.get('shuffle', True)

             self.config = params

             self.config = params

             
             self.build_custom_model(
                 hidden_layers=layers_config, 
                 lr=lr,
                 activation=activation,
                 optimizer_name=optimizer_name,
                 loss_name=loss_name,
                 dropout_rate=dropout_rate,
                 use_batch_norm=use_batch_norm,
                 kernel_initializer=kernel_initializer,
                 l2_reg=l2_reg,
                 momentum=momentum
             )
             self.train_with_callbacks(
                 epochs=epochs, 
                 validation_split=validation_split,
                 early_stop_patience=early_stop_patience,
                 reduce_lr_patience=reduce_lr_patience,
                 reduce_lr_factor=reduce_lr_factor,
                 batch_size=batch_size,
                 shuffle=shuffle
             )
        
        else:
             # === AUTO MODE ===
             self.build_advanced_model()
             self.train_with_callbacks(epochs=300)
             
             self.config = {
                 'layers': [256, 128, 64, 32],
                 'lr': 0.001,
                 'epochs': 300,
                 'activation': 'relu',
                 'optimizer': 'Adam',
                 'loss': 'huber',
                 'dropout_rate': 0.3,
                 'batch_norm': True,
                 'validation_split': 0.2
             }

        results = self.evaluate_comprehensive()
        results['config'] = self.config
        
        end_time = time.time()
        self.execution_time = end_time - start_time
        self.log(f"✨ Neural Network Completed in {self.execution_time:.2f} seconds")
        
        return results, self.execution_log, self.execution_time

if __name__ == "__main__":
    if KERAS_AVAILABLE:
        nn = AdvancedNeuralNetwork()
        results, _, _ = nn.run()
    else:
        print("Please install TensorFlow: pip install tensorflow")

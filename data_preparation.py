"""
Advanced Data Preparation Module
โหลด, เคลียร์, และสร้าง Features ขั้นสูงสุด
"""

import pandas as pd
import numpy as np
import os
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import PowerTransformer

class AdvancedDataPreparation:
    """Advanced Data Preparation with Feature Engineering"""
    
    def __init__(self, raw_path='boston.csv', clean_path='boston_clean.csv', callback=None):
        self.raw_path = raw_path
        self.clean_path = clean_path
        self.callback = callback

    def log(self, message):
        """Send log to callback if available"""
        if self.callback:
            self.callback(message)
        print(message)
        
    def load_data(self):
        """โหลดข้อมูล"""
        self.log("\n[Step 1] Loading Data...")
        
        if os.path.exists(self.raw_path):
            self.df = pd.read_csv(self.raw_path)
            self.log(f"   ✓ Loaded existing file: {self.raw_path}")
        else:
            url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
            self.df = pd.read_csv(url)
            self.df.to_csv(self.raw_path, index=False)
            self.log(f"   ✓ Downloaded fresh dataset from URL")
        
        self.df.rename(columns={'medv': 'MEDV'}, inplace=True)
        self.log(f"   ✓ Initial Shape: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self
    
    def clean_data(self):
        """เคลียร์ข้อมูลขั้นสูง"""
        self.log("\n[Step 2] Advanced Cleaning...")
        
        # Remove missing values
        initial = len(self.df)
        self.df.dropna(inplace=True)
        dropped = initial - len(self.df)
        if dropped > 0:
            self.log(f"   ✓ Removed {dropped} missing values")
        
        # AI-powered Outlier Detection (Isolation Forest)
        self.log("   Running Isolation Forest (AI Anomaly Detection)...")
        iso = IsolationForest(
            contamination=0.05,  # 5% outliers
            random_state=42,
            n_estimators=100
        )
        mask = iso.fit_predict(self.df) != -1
        removed = np.sum(~mask)
        self.df = self.df[mask].reset_index(drop=True)
        
        self.log(f"   ✓ Removed {removed} anomalous samples (outliers)")
        self.log(f"   ✓ Clean shape: {self.df.shape}")
        return self
    
    def engineer_features(self):
        """Feature Engineering ขั้นสูง"""
        self.log("\n[Step 3] Advanced Feature Engineering...")
        
        # 1. Clustering Features (Neighborhood Segmentation)
        self.log("   → Creating K-Means clusters (Neighborhood Types)...")
        cluster_cols = [c for c in self.df.columns if c != 'MEDV']
        kmeans = KMeans(n_clusters=7, random_state=42, n_init=10)
        self.df['Cluster'] = kmeans.fit_predict(self.df[cluster_cols])
        
        # One-hot encode clusters
        cluster_dummies = pd.get_dummies(self.df['Cluster'], prefix='Cluster')
        self.df = pd.concat([self.df.drop('Cluster', axis=1), cluster_dummies], axis=1)
        self.log(f"   ✓ Added {len(cluster_dummies.columns)} cluster features (Neighborhood Segmentation)")
        
        # 2. Interaction Features (Key combinations)
        self.log("   → Identifying Interaction Features...")
        if 'rm' in self.df.columns and 'lstat' in self.df.columns:
            self.df['rm_lstat'] = self.df['rm'] * (1 / (1 + self.df['lstat']))
            self.log("   ✓ Created Feature: 'rm_lstat' (Room * 1/LSTAT)")
        
        if 'dis' in self.df.columns and 'nox' in self.df.columns:
            self.df['dis_nox'] = self.df['dis'] / (1 + self.df['nox'])
            self.log("   ✓ Created Feature: 'dis_nox' (Distance / Pollution)")
        
        # 3. Power Transformations for skewed features
        self.log("   → Applying Power Transformations (Correcting Skewness)...")
        skewed_features = ['crim', 'zn', 'b', 'lstat', 'age']
        existing_skewed = [f for f in skewed_features if f in self.df.columns]
        
        if existing_skewed:
            pt = PowerTransformer(method='yeo-johnson')
            for feat in existing_skewed:
                self.df[f'{feat}_transformed'] = pt.fit_transform(self.df[[feat]])
            self.log(f"   ✓ Transformed {len(existing_skewed)} skewed features using Yeo-Johnson")
        
        # 4. Ratio Features
        if 'tax' in self.df.columns and 'ptratio' in self.df.columns:
            self.df['tax_per_pupil'] = self.df['tax'] / (1 + self.df['ptratio'])
            self.log("   ✓ Created Feature: 'tax_per_pupil' (Tax / Pupil Ratio)")
        
        self.log(f"   ✓ Final Data: {self.df.shape[0]} samples, {self.df.shape[1]} features")
        return self
    
    def save_clean_data(self):
        """บันทึกข้อมูลที่ปรับปรุงแล้ว"""
        self.df.to_csv(self.clean_path, index=False)
        self.log(f"   ✓ Saved enhanced dataset to: {self.clean_path}")
        return self
    
    def prepare(self):
        """รันทุกขั้นตอน"""
        self.load_data()
        self.clean_data()
        self.engineer_features()
        self.save_clean_data()
        return self.df

if __name__ == "__main__":
    prep = AdvancedDataPreparation()
    df = prep.prepare()
    print(f"\n✅ Enhanced data ready with {df.shape[1]} features!")
    print(f"Feature names: {list(df.columns[:10])}... (showing first 18)")

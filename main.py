"""
Main Entry Point - Advanced AI Pipeline
รันทุกโมเดล: Neural Network + Linear Regression + Polynomial Regression
พร้อมการเปรียบเทียบแบบละเอียด
"""

from data_preparation import AdvancedDataPreparation
from model_neural_network import AdvancedNeuralNetwork, KERAS_AVAILABLE
from model_linear_regression import AdvancedLinearRegression
from model_polynomial_regression import AdvancedPolynomialRegression
import time

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f"   {text}")
    print("="*70)

def main():
    start_time = time.time()
    
    print_header("ADVANCED AI PIPELINE - COMPREHENSIVE MODEL COMPARISON")
    
    # Phase 1: Data Preparation
    print("\n🔧 PHASE 1: ADVANCED DATA PREPARATION")
    print("-" * 70)
    prep = AdvancedDataPreparation()
    prep.prepare()
    
    # Phase 2: Multiple Linear Regression
    print("\n📊 PHASE 2: ADVANCED LINEAR REGRESSION")
    print("-" * 70)
    mlr = AdvancedLinearRegression()
    # mlr.run() returns (df, logs, time)
    mlr_results, _, _ = mlr.run()
    
    # Phase 3: Polynomial Regression
    print("\n📈 PHASE 3: ADVANCED POLYNOMIAL REGRESSION")
    print("-" * 70)
    poly = AdvancedPolynomialRegression()
    # poly.run() returns (df, logs, time)
    poly_results, _, _ = poly.run()
    
    # Phase 4: Neural Network
    print("\n🧠 PHASE 4: ADVANCED NEURAL NETWORK")
    print("-" * 70)
    if KERAS_AVAILABLE:
        nn = AdvancedNeuralNetwork()
        # nn.run() returns (dict, logs, time)
        nn_results, _, _ = nn.run()
    else:
        print("⚠ TensorFlow not installed. Skipping Neural Network.")
        print("Install with: pip install tensorflow")
        nn_results = None
    
    # Final Comprehensive Summary
    elapsed_time = time.time() - start_time
    
    print_header("FINAL COMPREHENSIVE SUMMARY")
    
    print("\n📊 MODEL PERFORMANCE COMPARISON")
    print("-" * 70)
    
    # Linear Regression Best
    mlr_best = mlr_results.iloc[0]
    print(f"\n1. Multiple Linear Regression:")
    print(f"   Best Model:  {mlr_best['Model']}")
    print(f"   R² Score:    {mlr_best['R² Test']:.5f}")
    print(f"   RMSE:        {mlr_best['RMSE']:.5f}")
    print(f"   CV Score:    {mlr_best['CV R² (Mean)']:.5f} (±{mlr_best['CV Std']:.5f})")
    
    # Polynomial Best
    poly_best = poly_results.iloc[0]
    print(f"\n2. Polynomial Regression:")
    print(f"   Best Degree: {poly_best['degree']}")
    print(f"   R² Score:    {poly_best['r2']:.5f}")
    print(f"   RMSE:        {poly_best['rmse']:.5f}")
    print(f"   CV Score:    {poly_best['cv_score']:.5f}")
    print(f"   Features:    {int(poly_best['n_features'])}")
    
    # Neural Network
    if nn_results:
        print(f"\n3. Neural Network (Deep Learning):")
        print(f"   R² Score:    {nn_results['R2']:.5f}")
        print(f"   RMSE:        {nn_results['RMSE']:.5f}")
        print(f"   MAE:         {nn_results['MAE']:.5f}")
        print(f"   MAPE:        {nn_results['MAPE']:.2f}%")
        if 'CV_R2_mean' in nn_results:
            print(f"   CV Score:    {nn_results['CV_R2_mean']:.5f} (±{nn_results['CV_R2_std']:.5f})")
        
        # Overall champion
        all_scores = {
            f"MLR ({mlr_best['Model']})": mlr_best['R² Test'],
            f"Polynomial (Degree {poly_best['degree']})": poly_best['r2'],
            "Neural Network": nn_results['R2']
        }
        
        best_model_name = max(all_scores, key=all_scores.get)
        best_score = all_scores[best_model_name]
        
        print("\n" + "="*70)
        print(f"🏆 OVERALL CHAMPION: {best_model_name}")
        print(f"   R² Score: {best_score:.5f}")
        print("="*70)
        
        # Performance insights
        print("\n💡 INSIGHTS:")
        if best_score > 0.90:
            print("   ✓ Exceptional performance (>90% accuracy)")
            print("   ✓ Model is production-ready")
        elif best_score > 0.85:
            print("   ✓ Excellent performance (>85% accuracy)")
            print("   ✓ Very reliable predictions")
        else:
            print("   ✓ Good performance")
            print("   → Consider ensemble methods for improvement")
        
        # Complexity vs Performance
        print("\n📈 COMPLEXITY vs PERFORMANCE:")
        print(f"   Linear:      Simple, Fast       → R² = {mlr_best['R² Test']:.3f}")
        print(f"   Polynomial:  Moderate           → R² = {poly_best['r2']:.3f}")
        print(f"   Neural Net:  Complex, Powerful  → R² = {nn_results['R2']:.3f}")
    
    print(f"\n⏱ Total Execution Time: {elapsed_time:.1f} seconds")
    
    print("\n" + "="*70)
    print("   ALL MODELS COMPLETED SUCCESSFULLY")
    print("="*70)

if __name__ == "__main__":
    main()

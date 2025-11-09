"""
Monitor training progress and estimate remaining time
"""

import os
import json
import time
from datetime import datetime, timedelta

def monitor_training():
    """Monitor training progress"""
    
    print("🔍 Training Monitor - Checking progress...")
    
    # Check for results file
    result_files = [f for f in os.listdir('.') if f.startswith('cv_results_') and f.endswith('.json')]
    
    if result_files:
        latest_file = max(result_files, key=os.path.getctime)
        print(f"📊 Latest results file: {latest_file}")
        
        try:
            with open(latest_file, 'r') as f:
                data = json.load(f)
            
            print(f"   Folds completed: {len(data.get('fold_results', []))}")
            print(f"   Current QWK: {data.get('mean_qwk', 'N/A'):.4f}")
            print(f"   Current F1: {data.get('mean_f1', 'N/A'):.4f}")
            
        except Exception as e:
            print(f"   Error reading results: {e}")
    
    # Check for model files
    models_dir = "models"
    if os.path.exists(models_dir):
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
        print(f"📁 Model files saved: {len(model_files)}")
        
        if model_files:
            print("   Recent models:")
            for f in sorted(model_files)[-3:]:  # Show last 3
                mod_time = os.path.getmtime(os.path.join(models_dir, f))
                mod_time_str = datetime.fromtimestamp(mod_time).strftime('%H:%M:%S')
                print(f"     {f} - {mod_time_str}")
    
    print(f"⏰ Current time: {datetime.now().strftime('%H:%M:%S')}")

if __name__ == "__main__":
    monitor_training()

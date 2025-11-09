"""
Simple inference script for diabetic retinopathy classification models
"""

import torch
import torch.nn as nn
import numpy as np
import os
from src.model import DiabeticRetinopathyClassifier
from src.evaluate import MedicalEvaluator
from src.dataset import create_data_loaders
from src.gradcam_utils import GradCAMVisualizer
import json

def load_model(model_path, device):
    """Load trained model"""
    model = DiabeticRetinopathyClassifier(num_classes=5, dropout_rate=0.3, pretrained=True, use_attention=False)
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Check if it's a full checkpoint or just model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    return model

def run_inference(model, data_loader, device):
    """Run inference on dataset"""
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch in data_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    return np.array(all_predictions), np.array(all_labels), np.array(all_probabilities)

def demonstrate_gradcam(model, data_loader, device, num_samples=3):
    """Demonstrate Grad-CAM on sample images"""
    print(f"\nGenerating Grad-CAM visualizations for {num_samples} sample images...")
    
    visualizer = GradCAMVisualizer(model, device)
    sample_count = 0
    
    with torch.no_grad():
        for batch in data_loader:
            if sample_count >= num_samples:
                break
                
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            for i in range(min(images.shape[0], num_samples - sample_count)):
                image = images[i:i+1]
                label = labels[i].item()
                
                # Get prediction
                output = model(image)
                predicted = torch.argmax(output, dim=1).item()
                confidence = torch.softmax(output, dim=1)[0, predicted].item()
                
                class_names = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']
                
                print(f"\nSample {sample_count + 1}:")
                print(f"True Label: {class_names[label]}")
                print(f"Predicted: {class_names[predicted]} (Confidence: {confidence:.3f})")
                
                # Generate Grad-CAM visualization
                try:
                    visualizer.visualize_gradcam(image, save_path=f'gradcam_sample_{sample_count + 1}.png')
                    print(f"Grad-CAM saved as gradcam_sample_{sample_count + 1}.png")
                except Exception as e:
                    print(f"Error generating Grad-CAM: {str(e)}")
                
                sample_count += 1

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create test data loader
    _, _, test_loader = create_data_loaders(
        csv_file='dataset/train.csv',
        image_dir='dataset/gaussian_filtered_images',
        batch_size=8,
        num_workers=2
    )
    
    # Model paths
    model_paths = {
        'best_f1_fold_0': 'models/best_f1_fold_0.pth',
        'best_f1_fold_1': 'models/best_f1_fold_1.pth',
        'best_qwk_fold_0': 'models/best_qwk_fold_0.pth',
        'best_qwk_fold_1': 'models/best_qwk_fold_1.pth'
    }
    
    evaluator = MedicalEvaluator()
    results = {}
    
    for model_name, model_path in model_paths.items():
        if os.path.exists(model_path):
            print(f"\nEvaluating {model_name}...")
            
            # Load model
            model = load_model(model_path, device)
            
            # Run inference
            predictions, labels, probabilities = run_inference(model, test_loader, device)
            
            # Calculate metrics
            key_metrics = evaluator.get_key_metrics(labels, predictions, probabilities)
            results[model_name] = key_metrics
            
            print(f"QWK: {key_metrics['quadratic_weighted_kappa']:.4f}")
            print(f"Accuracy: {key_metrics['accuracy']:.4f}")
            print(f"F1-Weighted: {key_metrics['f1_weighted']:.4f}")
            print(f"Sensitivity: {key_metrics['sensitivity_per_class']:.4f}")
            print(f"Severe Case Sensitivity: {key_metrics['severe_case_sensitivity']:.4f}")
        else:
            print(f"Model not found: {model_path}")
    
    # Save results
    with open('inference_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to inference_results.json")
    
    # Find best model
    if results:
        best_qwk_model = max(results.items(), key=lambda x: x[1]['quadratic_weighted_kappa'])
        best_f1_model = max(results.items(), key=lambda x: x[1]['f1_weighted'])
        
        print(f"\nBest QWK Model: {best_qwk_model[0]} (QWK: {best_qwk_model[1]['quadratic_weighted_kappa']:.4f})")
        print(f"Best F1 Model: {best_f1_model[0]} (F1: {best_f1_model[1]['f1_weighted']:.4f})")
        
        # Demonstrate Grad-CAM with best model
        best_model_path = model_paths[best_qwk_model[0]]
        if os.path.exists(best_model_path):
            print(f"\nDemonstrating Grad-CAM with best model: {best_qwk_model[0]}")
            best_model = load_model(best_model_path, device)
            demonstrate_gradcam(best_model, test_loader, device, num_samples=3)

if __name__ == "__main__":
    main()

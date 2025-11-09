"""
Example usage of Grad-CAM for diabetic retinopathy classification
"""

import torch
import os
from src.model import DiabeticRetinopathyClassifier
from src.gradcam_utils import GradCAMVisualizer


def example_usage():
    """Example of how to use Grad-CAM with your trained models"""
    
    print("Grad-CAM Example Usage")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Check if models exist
    model_files = [
        'models/best_f1_fold_0.pth',
        'models/best_f1_fold_1.pth', 
        'models/best_qwk_fold_0.pth',
        'models/best_qwk_fold_1.pth'
    ]
    
    available_models = [f for f in model_files if os.path.exists(f)]
    
    if not available_models:
        print("No trained models found. Please train models first.")
        print("Available model files should be in the 'models/' directory.")
        return
    
    print(f"Found {len(available_models)} trained models:")
    for model in available_models:
        print(f"  - {model}")
    
    # Load the first available model
    model_path = available_models[0]
    print(f"\nLoading model: {model_path}")
    
    # Create and load model
    model = DiabeticRetinopathyClassifier(
        num_classes=5,
        dropout_rate=0.3,
        pretrained=True,
        use_attention=False
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    # Create visualizer
    visualizer = GradCAMVisualizer(model, device)
    
    print("\nGrad-CAM Usage Examples:")
    print("1. For single image:")
    print("   python gradcam_inference.py --model_path models/best_qwk_fold_0.pth --image_path path/to/image.png")
    
    print("\n2. For batch of images:")
    print("   python gradcam_inference.py --model_path models/best_qwk_fold_0.pth --image_dir dataset/gaussian_filtered_images/No_DR --num_samples 5")
    
    print("\n3. For specific class visualization:")
    print("   python gradcam_inference.py --model_path models/best_qwk_fold_0.pth --image_path path/to/image.png --class_idx 2")
    
    print("\n4. Run inference with Grad-CAM:")
    print("   python inference.py")
    
    print("\nClass indices:")
    class_names = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']
    for i, name in enumerate(class_names):
        print(f"   {i}: {name}")
    
    print(f"\n✓ Grad-CAM is ready to use with your trained models!")


if __name__ == "__main__":
    example_usage()

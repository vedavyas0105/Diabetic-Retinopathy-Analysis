"""
Grad-CAM inference script for diabetic retinopathy classification
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import argparse
from PIL import Image
import matplotlib.pyplot as plt

from src.model import DiabeticRetinopathyClassifier
from src.gradcam_utils import GradCAMVisualizer
from src.dataset import get_transforms


def load_model(model_path: str, device: str) -> DiabeticRetinopathyClassifier:
    """Load trained model for Grad-CAM inference"""
    model = DiabeticRetinopathyClassifier(
        num_classes=5, 
        dropout_rate=0.3, 
        pretrained=True, 
        use_attention=False
    )
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: str, transform) -> torch.Tensor:
    """Preprocess single image for inference"""
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image)
    return image_tensor.unsqueeze(0)


def run_gradcam_single_image(model_path: str, 
                            image_path: str, 
                            output_dir: str = 'gradcam_output',
                            class_idx: int = None) -> None:
    """Run Grad-CAM on a single image"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print(f"Loading model from {model_path}")
    model = load_model(model_path, device)
    
    # Get transforms
    _, val_transform = get_transforms()
    
    # Preprocess image
    print(f"Processing image: {image_path}")
    image_tensor = preprocess_image(image_path, val_transform)
    
    # Create visualizer
    visualizer = GradCAMVisualizer(model, device)
    
    # Get filename for output
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # Visualize Grad-CAM
    if class_idx is not None:
        print(f"Generating Grad-CAM for class {class_idx}")
        output_path = os.path.join(output_dir, f"{base_name}_class_{class_idx}_gradcam.png")
        visualizer.visualize_gradcam(image_tensor, class_idx=class_idx, save_path=output_path)
    else:
        print("Generating Grad-CAM for predicted class")
        output_path = os.path.join(output_dir, f"{base_name}_predicted_gradcam.png")
        visualizer.visualize_gradcam(image_tensor, save_path=output_path)
    
    # Generate multi-class visualization
    print("Generating multi-class Grad-CAM visualization")
    multi_output_path = os.path.join(output_dir, f"{base_name}_multi_class_gradcam.png")
    visualizer.visualize_multiple_classes(image_tensor, save_path=multi_output_path)
    
    # Get prediction details
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1)
        predicted_class = torch.argmax(output, dim=1).item()
        confidence = probabilities[0, predicted_class].item()
    
    class_names = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']
    
    print(f"\nPrediction Results:")
    print(f"Predicted Class: {class_names[predicted_class]}")
    print(f"Confidence: {confidence:.4f}")
    print(f"All Class Probabilities:")
    for i, prob in enumerate(probabilities[0]):
        print(f"  {class_names[i]}: {prob:.4f}")


def run_gradcam_batch(model_path: str, 
                     image_dir: str, 
                     output_dir: str = 'gradcam_batch_output',
                     num_samples: int = 10) -> None:
    """Run Grad-CAM on multiple images from a directory"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print(f"Loading model from {model_path}")
    model = load_model(model_path, device)
    
    # Get transforms
    _, val_transform = get_transforms()
    
    # Create visualizer
    visualizer = GradCAMVisualizer(model, device)
    
    # Get image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    image_files = []
    
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(root, file))
    
    if not image_files:
        print(f"No image files found in {image_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Process images
    processed_count = 0
    for image_path in image_files[:num_samples]:
        try:
            print(f"Processing {processed_count + 1}/{min(num_samples, len(image_files))}: {os.path.basename(image_path)}")
            
            # Preprocess image
            image_tensor = preprocess_image(image_path, val_transform)
            
            # Get filename for output
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(output_dir, f"{base_name}_gradcam.png")
            
            # Visualize Grad-CAM
            visualizer.visualize_gradcam(image_tensor, save_path=output_path)
            
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            continue
    
    print(f"Processed {processed_count} images successfully")


def main():
    parser = argparse.ArgumentParser(description='Grad-CAM inference for diabetic retinopathy classification')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--image_path', type=str, help='Path to single image')
    parser.add_argument('--image_dir', type=str, help='Path to directory of images')
    parser.add_argument('--output_dir', type=str, default='gradcam_output', help='Output directory')
    parser.add_argument('--class_idx', type=int, help='Specific class index for Grad-CAM (0-4)')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples for batch processing')
    
    args = parser.parse_args()
    
    if args.image_path:
        run_gradcam_single_image(
            model_path=args.model_path,
            image_path=args.image_path,
            output_dir=args.output_dir,
            class_idx=args.class_idx
        )
    elif args.image_dir:
        run_gradcam_batch(
            model_path=args.model_path,
            image_dir=args.image_dir,
            output_dir=args.output_dir,
            num_samples=args.num_samples
        )
    else:
        print("Please provide either --image_path or --image_dir")
        parser.print_help()


if __name__ == "__main__":
    main()

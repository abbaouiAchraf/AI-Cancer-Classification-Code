"""Inference utilities for kidney cancer classification."""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Tuple, Dict, List
import os


class Predictor:
    """Inference manager for kidney cancer classification.

    Args:
        model: Trained PyTorch model
        device: Device to run inference on
        class_names: Names of classes (e.g., ['Normal', 'Tumor'])
        image_size: Input image size (default: 331 for NASNet)
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        class_names: List[str] = None,
        image_size: int = 331
    ):
        self.model = model
        self.device = device
        self.class_names = class_names or ['Normal', 'Tumor']
        self.image_size = image_size

        # Set model to evaluation mode
        self.model.eval()

        # Define transform
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

    def predict_image(self, image_path: str) -> Dict:
        """Predict class for a single image.

        Args:
            image_path: Path to image file

        Returns:
            Dictionary containing prediction results
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred_idx = torch.max(probs, 1)

        # Prepare results
        pred_idx = pred_idx.item()
        confidence = confidence.item()
        probs_np = probs.squeeze().cpu().numpy()

        result = {
            'image_path': image_path,
            'predicted_class': self.class_names[pred_idx],
            'predicted_index': pred_idx,
            'confidence': confidence,
            'probabilities': {
                name: float(prob)
                for name, prob in zip(self.class_names, probs_np)
            }
        }

        return result

    def predict_batch(self, image_paths: List[str]) -> List[Dict]:
        """Predict classes for multiple images.

        Args:
            image_paths: List of image file paths

        Returns:
            List of prediction result dictionaries
        """
        results = []
        for image_path in image_paths:
            result = self.predict_image(image_path)
            results.append(result)
        return results

    def predict_directory(
        self,
        directory: str,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png')
    ) -> List[Dict]:
        """Predict classes for all images in a directory.

        Args:
            directory: Path to directory containing images
            extensions: Tuple of valid image extensions

        Returns:
            List of prediction result dictionaries
        """
        image_paths = []
        for filename in os.listdir(directory):
            if filename.lower().endswith(extensions):
                image_paths.append(os.path.join(directory, filename))

        return self.predict_batch(image_paths)


def predict_single_image(
    model: nn.Module,
    image_path: str,
    device: str = 'cuda',
    class_names: List[str] = None,
    image_size: int = 331
) -> Dict:
    """Convenience function to predict a single image.

    Args:
        model: Trained PyTorch model
        image_path: Path to image file
        device: Device to run inference on
        class_names: Names of classes
        image_size: Input image size

    Returns:
        Dictionary containing prediction results
    """
    predictor = Predictor(
        model=model,
        device=device,
        class_names=class_names,
        image_size=image_size
    )

    return predictor.predict_image(image_path)


def load_model_for_inference(
    model_path: str,
    num_classes: int = 2,
    device: str = 'cuda'
) -> nn.Module:
    """Load a trained model for inference.

    Args:
        model_path: Path to saved model weights (.pth file)
        num_classes: Number of classes
        device: Device to load model on

    Returns:
        Loaded model in evaluation mode
    """
    from src.model import NASNetWithAdapters

    model = NASNetWithAdapters(num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    return model


def format_prediction_output(result: Dict, verbose: bool = True) -> str:
    """Format prediction result for display.

    Args:
        result: Prediction result dictionary
        verbose: Whether to include detailed probabilities

    Returns:
        Formatted string
    """
    output = [
        f"Image: {os.path.basename(result['image_path'])}",
        f"Predicted Class: {result['predicted_class']}",
        f"Confidence: {result['confidence']:.2%}"
    ]

    if verbose:
        output.append("Probabilities:")
        for class_name, prob in result['probabilities'].items():
            output.append(f"  {class_name}: {prob:.2%}")

    return '\n'.join(output)

"""NASNet-Large model with adapter layers for kidney cancer classification."""

import torch
import torch.nn as nn
import timm


class NASNetWithAdapters(nn.Module):
    """NASNet-Large with efficient adapter layers for binary classification.

    This model uses a frozen NASNet-Large backbone with trainable adapter blocks
    and a classification head. The architecture is designed for transfer learning
    on medical imaging tasks.

    Args:
        num_classes: Number of output classes (default: 2 for binary classification)
        pretrained: Whether to use pretrained ImageNet weights (default: True)

    Architecture:
        - Backbone: NASNet-Large (frozen, pretrained on ImageNet)
        - Adapters: Bottleneck convolutions with grouped convolutions
        - Classifier: Multi-layer perceptron with LayerNorm and Dropout
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()

        # Initialize NASNet backbone with pretrained weights
        self.backbone = timm.create_model(
            'nasnetalarge',
            pretrained=pretrained,
            features_only=True,
            out_indices=(4,)  # Get the last feature map
        )

        # Freeze backbone parameters
        with torch.no_grad():
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Enhanced adapter blocks with bottleneck architecture
        self.adapters = nn.Sequential(
            # Bottleneck: reduce channels from 4032 to 1024
            nn.Conv2d(4032, 1024, kernel_size=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.GELU(),

            # Grouped convolution for efficiency
            nn.Conv2d(1024, 1024, kernel_size=3, padding=1, groups=32),
            nn.BatchNorm2d(1024),
            nn.GELU(),

            # Global pooling and flatten
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        # Enhanced classifier with attention
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.5),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),

            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 3, 331, 331)

        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # Extract features from frozen backbone
        features = self.backbone(x)[0]

        # Process through adapters
        x = self.adapters(features)

        # Classify
        return self.classifier(x)

    def get_trainable_parameters(self):
        """Get only trainable parameters (adapters + classifier)."""
        return filter(lambda p: p.requires_grad, self.parameters())

    def freeze_backbone(self):
        """Freeze the backbone network."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze the backbone network for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True


def create_model(num_classes: int = 2, pretrained: bool = True, device: str = 'cuda') -> NASNetWithAdapters:
    """Factory function to create and initialize the model.

    Args:
        num_classes: Number of output classes
        pretrained: Use pretrained weights
        device: Device to place model on ('cuda' or 'cpu')

    Returns:
        Initialized NASNetWithAdapters model
    """
    model = NASNetWithAdapters(num_classes=num_classes, pretrained=pretrained)
    model = model.to(device)
    return model

"""Training utilities for kidney cancer classification model."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import copy
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score
from typing import Dict, Optional
import os


class Trainer:
    """Training manager for NASNet model.

    Handles training loop, validation, early stopping, learning rate scheduling,
    and mixed precision training.

    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        save_dir: Directory to save checkpoints and plots
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        device: str = 'cuda',
        save_dir: str = 'results'
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.save_dir = save_dir

        # Create save directory
        os.makedirs(save_dir, exist_ok=True)

        # Initialize scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3, verbose=True
        )

        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler()

        # History tracking
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'precision': [],
            'recall': [],
            'f1': [],
            'lr': []
        }

        # Best model tracking
        self.best_f1 = 0
        self.best_model_wts = None

    def train_epoch(self) -> float:
        """Train for one epoch.

        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        running_loss = 0.0

        progress_bar = tqdm(self.train_loader, desc='Training', unit='batch')

        for inputs, labels in progress_bar:
            inputs = inputs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Zero gradients
            self.optimizer.zero_grad(set_to_none=True)

            # Mixed precision forward pass
            with torch.cuda.amp.autocast():
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

            # Backward pass with gradient scaling
            self.scaler.scale(loss).backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Update weights
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item() * inputs.size(0)
            progress_bar.set_postfix({'loss': loss.item()})

        epoch_loss = running_loss / len(self.train_loader.dataset)
        return epoch_loss

    def validate(self) -> Dict[str, float]:
        """Validate the model.

        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item() * inputs.size(0)

                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss = running_loss / len(self.val_loader.dataset)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)

        return {
            'val_loss': val_loss,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    def train(self, epochs: int = 30, early_stopping_patience: int = 5) -> Dict:
        """Train the model for multiple epochs.

        Args:
            epochs: Number of epochs to train
            early_stopping_patience: Number of epochs to wait for improvement

        Returns:
            Training history dictionary
        """
        early_stop_counter = 0

        for epoch in range(epochs):
            print(f'\nEpoch {epoch + 1}/{epochs}')
            print('-' * 50)

            # Train
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)

            # Validate
            val_metrics = self.validate()
            self.history['val_loss'].append(val_metrics['val_loss'])
            self.history['precision'].append(val_metrics['precision'])
            self.history['recall'].append(val_metrics['recall'])
            self.history['f1'].append(val_metrics['f1'])
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])

            # Update learning rate
            self.scheduler.step(val_metrics['f1'])

            # Print metrics
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['val_loss']:.4f}")
            print(f"Precision: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f} | F1: {val_metrics['f1']:.4f}")
            print(f"Learning Rate: {self.history['lr'][-1]:.2e}")

            # Save best model
            if val_metrics['f1'] > self.best_f1:
                self.best_f1 = val_metrics['f1']
                self.best_model_wts = copy.deepcopy(self.model.state_dict())
                torch.save(
                    self.model.state_dict(),
                    os.path.join(self.save_dir, 'best_model.pth')
                )
                print(f"✓ New best model saved with F1: {val_metrics['f1']:.4f}")
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                if early_stop_counter >= early_stopping_patience:
                    print(f'\nEarly stopping triggered at epoch {epoch + 1}')
                    break

        # Load best model weights
        if self.best_model_wts is not None:
            self.model.load_state_dict(self.best_model_wts)

        # Plot training history
        self.plot_history()

        print('\n✓ Training complete!')
        return self.history

    def plot_history(self):
        """Plot training history."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Loss plot
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_title('Training/Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Metrics plot
        axes[1].plot(self.history['precision'], label='Precision')
        axes[1].plot(self.history['recall'], label='Recall')
        axes[1].plot(self.history['f1'], label='F1 Score')
        axes[1].set_title('Validation Metrics')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Score')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Learning rate plot
        axes[2].plot(self.history['lr'], label='Learning Rate')
        axes[2].set_title('Learning Rate Schedule')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Learning Rate')
        axes[2].set_yscale('log')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(self.save_dir, 'training_history.png'),
            dpi=300,
            bbox_inches='tight'
        )
        plt.close()


def create_optimizer(model: nn.Module, lr: float = 3e-4, weight_decay: float = 0.05) -> optim.Optimizer:
    """Create AdamW optimizer for the model.

    Args:
        model: Model to optimize
        lr: Learning rate
        weight_decay: Weight decay for regularization

    Returns:
        Configured optimizer
    """
    return optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        eps=1e-8
    )


def create_criterion(class_weights: Optional[torch.Tensor] = None) -> nn.Module:
    """Create loss criterion.

    Args:
        class_weights: Optional class weights for imbalanced datasets

    Returns:
        Loss function
    """
    return nn.CrossEntropyLoss(weight=class_weights)

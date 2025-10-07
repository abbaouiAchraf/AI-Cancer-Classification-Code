"""Evaluation utilities for kidney cancer classification model."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
from typing import Dict, List, Tuple
import os


class Evaluator:
    """Model evaluation manager.

    Handles model evaluation, metric computation, and visualization.

    Args:
        model: Trained PyTorch model
        dataloader: Test/validation data loader
        device: Device to run evaluation on
        class_names: Names of classes (e.g., ['Normal', 'Tumor'])
        save_dir: Directory to save plots
    """

    def __init__(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        device: str = 'cuda',
        class_names: List[str] = None,
        save_dir: str = 'results'
    ):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.class_names = class_names or ['Normal', 'Tumor']
        self.save_dir = save_dir

        os.makedirs(save_dir, exist_ok=True)

    def evaluate(self) -> Dict:
        """Run complete evaluation pipeline.

        Returns:
            Dictionary containing all evaluation metrics and predictions
        """
        # Get predictions
        predictions, labels, probabilities = self._get_predictions()

        # Compute metrics
        metrics = self._compute_metrics(labels, predictions, probabilities)

        # Print classification report
        print("\nClassification Report:")
        print("-" * 50)
        print(classification_report(
            labels,
            predictions,
            target_names=self.class_names,
            digits=4
        ))

        # Generate visualizations
        self._plot_confusion_matrix(labels, predictions)
        self._plot_roc_curve(labels, probabilities)
        self._plot_precision_recall_curve(labels, probabilities)

        return {
            'metrics': metrics,
            'predictions': predictions,
            'labels': labels,
            'probabilities': probabilities
        }

    def _get_predictions(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get model predictions for all data.

        Returns:
            Tuple of (predictions, labels, probabilities)
        """
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for inputs, labels in self.dataloader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(inputs)
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)

                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        return (
            np.array(all_preds),
            np.array(all_labels),
            np.array(all_probs)
        )

    def _compute_metrics(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray
    ) -> Dict[str, float]:
        """Compute evaluation metrics.

        Args:
            labels: True labels
            predictions: Predicted labels
            probabilities: Prediction probabilities

        Returns:
            Dictionary of metrics
        """
        # Basic metrics
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
        f1 = f1_score(labels, predictions, zero_division=0)

        # ROC AUC
        fpr, tpr, _ = roc_curve(labels, probabilities[:, 1])
        roc_auc = auc(fpr, tpr)

        # Precision-Recall AUC
        precision_curve, recall_curve, _ = precision_recall_curve(
            labels, probabilities[:, 1]
        )
        pr_auc = auc(recall_curve, precision_curve)

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc
        }

    def _plot_confusion_matrix(
        self,
        labels: np.ndarray,
        predictions: np.ndarray
    ):
        """Plot and save confusion matrix.

        Args:
            labels: True labels
            predictions: Predicted labels
        """
        cm = confusion_matrix(labels, predictions)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(
            os.path.join(self.save_dir, 'confusion_matrix.png'),
            dpi=300,
            bbox_inches='tight'
        )
        plt.close()

    def _plot_roc_curve(
        self,
        labels: np.ndarray,
        probabilities: np.ndarray
    ):
        """Plot and save ROC curve.

        Args:
            labels: True labels
            probabilities: Prediction probabilities
        """
        fpr, tpr, _ = roc_curve(labels, probabilities[:, 1])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(
            fpr, tpr,
            color='darkorange',
            lw=2,
            label=f'ROC curve (AUC = {roc_auc:.4f})'
        )
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            os.path.join(self.save_dir, 'roc_curve.png'),
            dpi=300,
            bbox_inches='tight'
        )
        plt.close()

    def _plot_precision_recall_curve(
        self,
        labels: np.ndarray,
        probabilities: np.ndarray
    ):
        """Plot and save precision-recall curve.

        Args:
            labels: True labels
            probabilities: Prediction probabilities
        """
        precision, recall, _ = precision_recall_curve(labels, probabilities[:, 1])
        pr_auc = auc(recall, precision)

        plt.figure(figsize=(8, 6))
        plt.plot(
            recall, precision,
            color='darkgreen',
            lw=2,
            label=f'PR curve (AUC = {pr_auc:.4f})'
        )
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            os.path.join(self.save_dir, 'precision_recall_curve.png'),
            dpi=300,
            bbox_inches='tight'
        )
        plt.close()


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = 'cuda',
    class_names: List[str] = None,
    save_dir: str = 'results'
) -> Dict:
    """Convenience function to evaluate a model.

    Args:
        model: Trained PyTorch model
        dataloader: Test/validation data loader
        device: Device to run evaluation on
        class_names: Names of classes
        save_dir: Directory to save plots

    Returns:
        Dictionary containing evaluation results
    """
    evaluator = Evaluator(
        model=model,
        dataloader=dataloader,
        device=device,
        class_names=class_names,
        save_dir=save_dir
    )

    return evaluator.evaluate()

"""Command-line interface for kidney cancer classification."""

import argparse
import os
import sys
import torch
import yaml

from src.model import create_model
from src.data import create_dataloaders, get_class_weights
from src.train import Trainer, create_optimizer, create_criterion
from src.evaluate import evaluate_model
from src.predict import (
    load_model_for_inference,
    predict_single_image,
    Predictor,
    format_prediction_output
)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def train(args):
    """Train the model."""
    # Load configuration
    config = load_config(args.config)

    # Set device
    device = args.device or config['device']
    print(f"Using device: {device}")

    # Create dataloaders
    print("Loading data...")
    train_loader, val_loader, test_loader, dataset_info = create_dataloaders(
        train_dir=config['data']['train_dir'],
        val_dir=config['data']['val_dir'],
        test_dir=config['data']['test_dir'],
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers'],
        image_size=config['data']['image_size']
    )

    print(f"Dataset loaded:")
    print(f"  Training samples: {dataset_info['total_train']}")
    print(f"  Validation samples: {dataset_info['total_val']}")
    print(f"  Test samples: {dataset_info['total_test']}")
    print(f"  Class distribution: {dataset_info['class_counts']}")

    # Create model
    print("\nCreating model...")
    model = create_model(
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained'],
        device=device
    )

    # Setup training
    optimizer = create_optimizer(
        model,
        lr=config['training']['optimizer']['lr'],
        weight_decay=config['training']['optimizer']['weight_decay']
    )

    class_weights = get_class_weights(train_loader.dataset, device=device)
    criterion = create_criterion(class_weights if config['class_balancing']['use_weighted_loss'] else None)

    # Train
    print("\nStarting training...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        save_dir=config['output']['save_dir']
    )

    history = trainer.train(
        epochs=config['training']['num_epochs'],
        early_stopping_patience=config['training']['early_stopping']['patience']
    )

    print(f"\n✓ Training complete! Best model saved to {config['output']['save_dir']}/best_model.pth")


def evaluate(args):
    """Evaluate the model."""
    # Load configuration
    config = load_config(args.config)
    device = args.device or config['device']

    # Load data
    print("Loading test data...")
    _, _, test_loader, dataset_info = create_dataloaders(
        train_dir=config['data']['train_dir'],
        val_dir=config['data']['val_dir'],
        test_dir=config['data']['test_dir'],
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers'],
        image_size=config['data']['image_size']
    )

    # Load model
    print("Loading model...")
    model_path = args.model or os.path.join(config['output']['save_dir'], 'best_model.pth')
    model = load_model_for_inference(model_path, num_classes=config['model']['num_classes'], device=device)

    # Evaluate
    print("\nEvaluating model...")
    results = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        class_names=config['data']['class_names'],
        save_dir=config['output']['save_dir']
    )

    print("\nTest Set Performance:")
    for metric, value in results['metrics'].items():
        print(f"  {metric}: {value:.4f}")


def predict(args):
    """Predict on a single image or directory."""
    # Load configuration if provided
    if args.config:
        config = load_config(args.config)
        device = args.device or config['device']
        class_names = config['data']['class_names']
        model_path = args.model or os.path.join(config['output']['save_dir'], 'best_model.pth')
    else:
        device = args.device or 'cuda'
        class_names = ['Normal', 'Tumor']
        model_path = args.model

    # Load model
    print("Loading model...")
    model = load_model_for_inference(model_path, num_classes=2, device=device)

    # Create predictor
    predictor = Predictor(
        model=model,
        device=device,
        class_names=class_names
    )

    # Predict
    if os.path.isdir(args.input):
        print(f"\nPredicting on all images in {args.input}...")
        results = predictor.predict_directory(args.input)
        for result in results:
            print("\n" + "="*50)
            print(format_prediction_output(result, verbose=True))
    else:
        print(f"\nPredicting on {args.input}...")
        result = predictor.predict_image(args.input)
        print("\n" + format_prediction_output(result, verbose=True))


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Kidney Cancer Classification CLI")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--config', type=str, default='configs/config.yaml',
                             help='Path to configuration file')
    train_parser.add_argument('--device', type=str, choices=['cuda', 'cpu'],
                             help='Device to use (overrides config)')

    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate the model')
    eval_parser.add_argument('--config', type=str, default='configs/config.yaml',
                            help='Path to configuration file')
    eval_parser.add_argument('--model', type=str, help='Path to model weights')
    eval_parser.add_argument('--device', type=str, choices=['cuda', 'cpu'],
                            help='Device to use (overrides config)')

    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Predict on image(s)')
    predict_parser.add_argument('--input', type=str, required=True,
                               help='Path to image file or directory')
    predict_parser.add_argument('--model', type=str, required=True,
                               help='Path to model weights')
    predict_parser.add_argument('--config', type=str,
                               help='Path to configuration file (optional)')
    predict_parser.add_argument('--device', type=str, choices=['cuda', 'cpu'],
                               help='Device to use')

    args = parser.parse_args()

    if args.command == 'train':
        train(args)
    elif args.command == 'evaluate':
        evaluate(args)
    elif args.command == 'predict':
        predict(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

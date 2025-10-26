#!/usr/bin/env python3
"""
Deep Lung: Chest X-ray Segmentation Demo
Modular implementation with configurable parameters
"""

import json
import os
from models import ModelFactory
from datasets import DatasetHandler
from train import Trainer
from test import Tester

def load_config(config_path='config.jsn'):
    """Load configuration from JSON file"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        return json.load(f)

def setup_output_path(config):
    """Setup output path, handling relative paths"""
    output_path = config['paths']['output_path']
    
    # Convert relative path to absolute path
    output_path = os.path.abspath(os.path.expanduser(output_path))
    
    # Create directory if it doesn't exist
    os.makedirs(output_path, exist_ok=True)
    
    return output_path

def main():
    print("=============================================")
    print("    DEEP LUNG: Chest X-ray segmentation")
    print("=============================================")
    
    # Get current working directory
    print(f"Current working directory: {os.getcwd()}")
    
    # Load configuration
    try:
        config = load_config()
        print("Configuration loaded successfully!")
    except Exception as e:
        print(f"Error loading configuration: {e}")
        return
    
    # Setup paths
    try:
        output_path = setup_output_path(config)
        print(f"Output path: {output_path}")
    except Exception as e:
        print(f"Error setting up output path: {e}")
        return
    
    # Initialize dataset handler
    try:
        dataset_handler = DatasetHandler(config)
        print("Dataset handler initialized successfully!")
    except Exception as e:
        print(f"Error initializing dataset handler: {e}")
        return
    
    # Visualize sample data
    figures_path = os.path.join(output_path, 'figures')
    os.makedirs(figures_path, exist_ok=True)
    dataset_handler.visualize_samples(figures_path)
    
    # Create datasets
    train_ds, val_ds, test_ds, split_info = dataset_handler.create_dataset()
    print(f"Dataset split - Train: {split_info[0]}, Val: {split_info[1]}, Test: {split_info[2]}")
    
    # Create model
    model = ModelFactory.create_model(
        config['model']['name'], 
        config['model']['input_shape']
    )
    print("Model created successfully!")
    model.summary()
    
    # Train model
    trainer = Trainer(config, model, output_path)
    history = trainer.train(train_ds, val_ds)
        
    # Test model
    tester = Tester(config, output_path)
    best_model = tester.load_best_model()

    # Visualize predictions
    tester.visualize_predictions(best_model, test_ds)

    # Compute test metrics (both regular and detailed)
    test_metrics = tester.compute_test_metrics(best_model, test_ds)
    detailed_metrics = tester.compute_detailed_metrics(best_model, test_ds)
   
    print("=============================================")
    print("Training and evaluation completed successfully!")
    print(f"Model saved to: {os.path.join(output_path, 'models')}")
    print(f"Figures saved to: {os.path.join(output_path, 'figures')}")
    print("=============================================")

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Federated Learning Demo for Chest X-ray Segmentation
Usage: python demoFL.py <device_id>
"""

import os
import sys
import json
import logging
import tensorflow as tf
from models import ModelFactory
from flClient import FederatedClient
from datasets import DatasetHandler

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config(config_path='config.jsn'):
    """Load main configuration"""
    with open(config_path, 'r') as f:
        return json.load(f)

def load_fl_config(fl_config_path='flConfig.jsn'):
    """Load federated learning configuration"""
    with open(fl_config_path, 'r') as f:
        return json.load(f)

def calculate_dataset_samples(dataset, batch_size=16):
    """Calculate actual number of samples in dataset"""
    try:
        # Method 1: Count samples by iterating through dataset
        total_samples = 0
        sample_count = 0

        print(f"Calculating dataset size...")
        for batch_idx, batch in enumerate(dataset):
            batch_samples = batch[0].shape[0]  # Get batch size from first element (images)
            total_samples += batch_samples
            sample_count += 1
            if sample_count <= 3:  # Show first few batches
                print(f"  Batch {batch_idx + 1}: {batch_samples} samples")

        print(f"Total batches: {sample_count}, Total samples: {total_samples}")
        return total_samples

    except Exception as e:
        logger.warning(f"Could not calculate exact sample count: {e}")
        # Fallback: estimate based on batch count and default batch size
        try:
            batch_count = sum(1 for _ in dataset)
            estimated_samples = batch_count * batch_size
            logger.info(f"Estimated {estimated_samples} samples ({batch_count} batches × {batch_size})")
            return estimated_samples
        except:
            logger.error("Could not estimate sample count, using default")
            return 100  # Fallback value

def main():
    if len(sys.argv) != 2:
        print("Usage: python demoFL.py <device_id>")
        print("Example: python demoFL.py 1")
        sys.exit(1)

    try:
        device_id = int(sys.argv[1])
    except ValueError:
        print("Error: device_id must be an integer")
        sys.exit(1)

    logger.info(f"Starting federated learning demo for device {device_id}")

    try:
        # Load configurations
        config = load_config()
        fl_config = load_fl_config('flConfig.jsn')

        # Validate device_id
        valid_device_ids = [d['device_id'] for d in fl_config['devices']]
        if device_id not in valid_device_ids:
            logger.error(f"Invalid device_id {device_id}. Valid IDs: {valid_device_ids}")
            sys.exit(1)

        # Set output path
        output_path = config['paths']['output_path']
        os.makedirs(output_path, exist_ok=True)

        # Create federated client
        logger.info(f"Device {device_id}: Creating federated client...")
        fl_client = FederatedClient(config, fl_config, device_id)

        # Wait for server to be available
        if not fl_client.wait_for_server():
            logger.error(f"Device {device_id}: Server not available")
            sys.exit(1)

        # Initialize dataset handler
        try:
            dataset_handler = DatasetHandler(config)
            logger.info(f"Device {device_id}: Dataset handler initialized successfully!")

        except Exception as e:
            logger.error(f"Device {device_id}: Error initializing dataset handler: {e}")
            return

        # Visualize sample data
        logger.info(f"Device {device_id}: Visualize sample data")
        figures_path = os.path.join(output_path, 'figures')
        os.makedirs(figures_path, exist_ok=True)
        dataset_handler.visualize_samples(figures_path)

        # Create dataset handler and get device-specific data
        logger.info(f"Device {device_id}: Loading device dataset...")
        train_ds, val_ds, test_ds, split_info = dataset_handler.create_dataset()
        logger.info(f"Device {device_id}: Dataset split - Train: {split_info[0]}, Val: {split_info[1]}, Test: {split_info[2]}")
        print("train_ds, val_ds, test_ds batch counts:", len(train_ds), len(val_ds), len(test_ds))

        # ✅ FIXED: Calculate actual number of samples with better method
        batch_size = config['training']['batch_size']
        num_samples = calculate_dataset_samples(train_ds, batch_size)
        logger.info(f"Device {device_id}: Dataset loaded - {num_samples} training samples")

        # Print federated learning setup
        print(f"\n{'='*70}")
        print(f"FEDERATED LEARNING SETUP - DEVICE {device_id}")
        print('='*70)
        print(f"Server: {fl_config['federated_learning']['server_ip']}:{fl_config['federated_learning']['server_port']}")
        print(f"Total rounds: {fl_config['federated_learning']['communication_rounds']}")
        print(f"Local epochs per round: {fl_config['federated_learning']['local_epochs']}")
        print(f"Training samples: {num_samples}")
        print(f"Device config: {fl_client.device_config}")
        print('='*70)

        # Participate in federated learning rounds
        max_rounds = fl_config['federated_learning']['communication_rounds']
        for round_num in range(max_rounds):
            print(f"\n{'🚀'*20}")
            print(f"STARTING FEDERATED ROUND {round_num + 1}/{max_rounds}")
            print(f"{'🚀'*20}")

            logger.info(f"Device {device_id}: Starting round {round_num + 1}/{max_rounds}")

            success = fl_client.participate_in_round(train_ds, val_ds, num_samples)

            if not success:
                logger.error(f"Device {device_id}: Failed in round {round_num + 1}")
                break

            print(f"\n{'✅'*20}")
            print(f"COMPLETED FEDERATED ROUND {round_num + 1}/{max_rounds}")
            print(f"{'✅'*20}")
            logger.info(f"Device {device_id}: Completed round {round_num + 1}")

        logger.info(f"Device {device_id}: Federated learning completed successfully!")

    except FileNotFoundError as e:
        logger.error(f"Configuration file not found: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Device {device_id}: Error during federated training: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
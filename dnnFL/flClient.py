import os
import json
import time
import pickle
import requests
import numpy as np
import tensorflow as tf
from models import ModelFactory
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FederatedClient:
    def __init__(self, config, fl_config, device_id):
        self.config = config
        self.fl_config = fl_config
        self.device_id = device_id
        self.device_config = self._get_device_config()
        self.local_model = None
        self.server_url = f"http://{fl_config['federated_learning']['server_ip']}:{fl_config['federated_learning']['server_port']}"
        self.current_round = 0

        # Initialize local model
        self._initialize_local_model()

    def _get_device_config(self):
        """Get configuration for this specific device"""
        for device in self.fl_config['devices']:
            if device['device_id'] == self.device_id:
                return device
        raise ValueError(f"Device {self.device_id} not found in configuration")

    def _initialize_local_model(self):
        """Initialize local model"""
        logger.info(f"Client {self.device_id}: Initializing local model...")
        self.local_model = ModelFactory.create_model(
            self.config['model']['name'],
            self.config['model']['input_shape']
        )
        self.local_model.compile(
            optimizer=self.config['model']['optimizer'],
            loss=self.config['model']['loss'],
            metrics=self.config['model']['metrics']
        )
        logger.info(f"Client {self.device_id}: Local model initialized")

    def get_global_model(self):
        """Download global model from server"""
        try:
            logger.info(f"Client {self.device_id}: Requesting global model from server...")
            response = requests.get(f"{self.server_url}/get_model", timeout=30)

            if response.status_code == 200:
                data = response.json()
                if data['status'] == 'success':
                    # Deserialize weights
                    weights_hex = data['model_weights']
                    weights_bytes = bytes.fromhex(weights_hex)
                    weights = pickle.loads(weights_bytes)

                    # Update local model
                    self.local_model.set_weights(weights)
                    self.current_round = data['round']

                    logger.info(f"Client {self.device_id}: Global model received for round {self.current_round}")
                    return True
                else:
                    logger.error(f"Client {self.device_id}: Server returned error: {data.get('message', 'Unknown error')}")
                    return False
            else:
                logger.error(f"Client {self.device_id}: HTTP error {response.status_code}")
                return False

        except requests.exceptions.RequestException as e:
            logger.error(f"Client {self.device_id}: Connection error: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Client {self.device_id}: Error getting global model: {str(e)}")
            return False

    def train_local_model(self, train_ds, val_ds, num_samples):
        """Train local model on device data"""
        logger.info(f"Client {self.device_id}: Starting local training for round {self.current_round}")
        print(f"\n{'='*60}")
        print(f"CLIENT {self.device_id} - ROUND {self.current_round + 1} LOCAL TRAINING")
        print(f"Training samples: {num_samples}")
        print('='*60)

        # Simulate device latency
        time.sleep(self.device_config['latency_ms'] / 1000.0)

        try:
            # Train for specified number of local epochs
            local_epochs = self.fl_config['federated_learning']['local_epochs']

            # ✅ FIXED: Always show training progress (verbose=1)
            history = self.local_model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=local_epochs,
                verbose=1  # ✅ Always show training progress
            )

            # Print training summary
            print(f"\n{'='*60}")
            print(f"CLIENT {self.device_id} - TRAINING COMPLETED")
            if 'loss' in history.history:
                final_loss = history.history['loss'][-1]
                final_val_loss = history.history['val_loss'][-1]
                print(f"Final Training Loss: {final_loss:.4f}")
                print(f"Final Validation Loss: {final_val_loss:.4f}")
            if 'accuracy' in history.history:
                final_acc = history.history['accuracy'][-1]
                final_val_acc = history.history['val_accuracy'][-1]
                print(f"Final Training Accuracy: {final_acc:.4f}")
                print(f"Final Validation Accuracy: {final_val_acc:.4f}")
            print('='*60)

            logger.info(f"Client {self.device_id}: Local training completed")
            return history

        except Exception as e:
            logger.error(f"Client {self.device_id}: Error during local training: {str(e)}")
            return None

    def send_model_update(self, num_samples):
        """Send model update to server"""
        try:
            logger.info(f"Client {self.device_id}: Sending model update to server...")

            # Serialize model weights
            weights = self.local_model.get_weights()
            serialized_weights = pickle.dumps(weights)

            # ✅ FIXED: Convert numpy types to native Python types for JSON serialization
            data = {
                'client_id': int(self.device_id),  # Ensure it's a Python int
                'round': int(self.current_round),  # Ensure it's a Python int
                'model_weights': serialized_weights.hex(),
                'num_samples': int(num_samples)  # ✅ FIXED: Convert to Python int
            }

            # Send to server
            response = requests.post(
                f"{self.server_url}/submit_update",
                json=data,
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                if result['status'] == 'success':
                    logger.info(f"Client {self.device_id}: Model update sent successfully")
                    return True
                else:
                    logger.error(f"Client {self.device_id}: Server error: {result.get('message', 'Unknown error')}")
                    return False
            else:
                logger.error(f"Client {self.device_id}: HTTP error {response.status_code}")
                return False

        except requests.exceptions.RequestException as e:
            logger.error(f"Client {self.device_id}: Connection error: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Client {self.device_id}: Error sending update: {str(e)}")
            return False

    def participate_in_round(self, train_ds, val_ds, num_samples):
        """Participate in one round of federated learning"""
        logger.info(f"Client {self.device_id}: Participating in federated learning round")

        # Step 1: Get global model
        if not self.get_global_model():
            logger.error(f"Client {self.device_id}: Failed to get global model")
            return False

        # Step 2: Train locally
        history = self.train_local_model(train_ds, val_ds, num_samples)
        if history is None:
            logger.error(f"Client {self.device_id}: Local training failed")
            return False

        # Step 3: Send update to server
        if not self.send_model_update(num_samples):
            logger.error(f"Client {self.device_id}: Failed to send model update")
            return False

        logger.info(f"Client {self.device_id}: Successfully completed round {self.current_round}")
        return True

    def get_server_status(self):
        """Get server status"""
        try:
            response = requests.get(f"{self.server_url}/status", timeout=10)
            if response.status_code == 200:
                return response.json()
            return None
        except:
            return None

    def wait_for_server(self, max_wait_time=300):
        """Wait for server to be available"""
        logger.info(f"Client {self.device_id}: Waiting for server to be available...")
        start_time = time.time()

        while time.time() - start_time < max_wait_time:
            status = self.get_server_status()
            if status is not None:
                logger.info(f"Client {self.device_id}: Server is available")
                return True
            time.sleep(5)

        logger.error(f"Client {self.device_id}: Server not available after {max_wait_time} seconds")
        return False

def load_config(config_path='config.jsn'):
    """Load main configuration"""
    with open(config_path, 'r') as f:
        return json.load(f)

def load_fl_config(fl_config_path='flConfig.jsn'):
    """Load federated learning configuration"""
    with open(fl_config_path, 'r') as f:
        return json.load(f)

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python flClient.py <device_id>")
        sys.exit(1)

    device_id = int(sys.argv[1])

    # Load configurations
    config = load_config()
    fl_config = load_fl_config()

    # Create client
    client = FederatedClient(config, fl_config, device_id)

    # Wait for server
    if not client.wait_for_server():
        sys.exit(1)

    logger.info(f"Client {device_id}: Ready for federated learning")
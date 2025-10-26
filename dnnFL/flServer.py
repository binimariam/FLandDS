import os
import json
import time
import pickle
import threading
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from models import ModelFactory
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FederatedServer:
    def __init__(self, config, fl_config):
        self.config = config
        self.fl_config = fl_config
        self.global_model = None
        self.client_updates = {}
        self.current_round = 0
        self.max_rounds = fl_config['federated_learning']['communication_rounds']
        self.expected_clients = fl_config['federated_learning']['num_devices']
        self.client_weights = {}
        self.round_start_time = None

        # Initialize global model
        self._initialize_global_model()

        # Flask app for communication
        self.app = Flask(__name__)
        self._setup_routes()

    def _initialize_global_model(self):
        """Initialize the global model"""
        logger.info("Initializing global model...")
        self.global_model = ModelFactory.create_model(
            self.config['model']['name'],
            self.config['model']['input_shape']
        )
        self.global_model.compile(
            optimizer=self.config['model']['optimizer'],
            loss=self.config['model']['loss'],
            metrics=self.config['model']['metrics']
        )
        logger.info("Global model initialized successfully")

    def _setup_routes(self):
        """Setup Flask routes for client communication"""

        @self.app.route('/get_model', methods=['GET'])
        def get_model():
            """Send current global model to clients"""
            try:
                # Serialize model weights
                weights = self.global_model.get_weights()
                serialized_weights = pickle.dumps(weights)

                response = {
                    'round': self.current_round,
                    'model_weights': serialized_weights.hex(),
                    'status': 'success'
                }

                logger.info(f"Sent model to client for round {self.current_round}")
                return jsonify(response)

            except Exception as e:
                logger.error(f"Error sending model: {str(e)}")
                return jsonify({'status': 'error', 'message': str(e)}), 500

        @self.app.route('/submit_update', methods=['POST'])
        def submit_update():
            """Receive model updates from clients"""
            try:
                data = request.get_json()
                client_id = data['client_id']
                round_num = data['round']
                num_samples = data['num_samples']

                # Deserialize weights
                weights_hex = data['model_weights']
                weights_bytes = bytes.fromhex(weights_hex)
                weights = pickle.loads(weights_bytes)

                # Store client update
                self.client_updates[client_id] = {
                    'weights': weights,
                    'num_samples': num_samples,
                    'round': round_num
                }

                logger.info(f"Received update from client {client_id} for round {round_num}")

                # Check if all clients have submitted
                if len(self.client_updates) == self.expected_clients:
                    self._aggregate_models()

                return jsonify({'status': 'success', 'message': 'Update received'})

            except Exception as e:
                logger.error(f"Error receiving update: {str(e)}")
                return jsonify({'status': 'error', 'message': str(e)}), 500

        @self.app.route('/status', methods=['GET'])
        def status():
            """Get server status"""
            return jsonify({
                'current_round': self.current_round,
                'max_rounds': self.max_rounds,
                'clients_connected': len(self.client_updates),
                'expected_clients': self.expected_clients,
                'status': 'running' if self.current_round < self.max_rounds else 'completed'
            })

    def _aggregate_models(self):
        """Aggregate client model updates using FedAvg"""
        logger.info(f"Aggregating models for round {self.current_round}")

        # Calculate total samples across all clients
        total_samples = sum(update['num_samples'] for update in self.client_updates.values())

        # Initialize aggregated weights
        aggregated_weights = None

        for client_id, update in self.client_updates.items():
            client_weights = update['weights']
            weight_factor = update['num_samples'] / total_samples

            if aggregated_weights is None:
                # Initialize with first client's weights
                aggregated_weights = [w * weight_factor for w in client_weights]
            else:
                # Add weighted contributions
                for i, w in enumerate(client_weights):
                    aggregated_weights[i] += w * weight_factor

        # Update global model
        self.global_model.set_weights(aggregated_weights)

        # Save model checkpoint
        self._save_checkpoint()

        # Prepare for next round
        self.current_round += 1
        self.client_updates.clear()

        logger.info(f"Model aggregation completed. Starting round {self.current_round}")

        # Check if training is complete
        if self.current_round >= self.max_rounds:
            logger.info("Federated training completed!")
            self._save_final_model()

    def _save_checkpoint(self):
        """Save model checkpoint"""
        checkpoint_dir = os.path.join(self.config['paths']['output_path'], 'fl_checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(checkpoint_dir, f'global_model_round_{self.current_round}.h5')
        self.global_model.save(checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")

    def _save_final_model(self):
        """Save final trained model"""
        models_dir = os.path.join(self.config['paths']['output_path'], 'models')
        os.makedirs(models_dir, exist_ok=True)

        final_model_path = os.path.join(models_dir, 'federated_unet_final.h5')
        self.global_model.save(final_model_path)
        logger.info(f"Final model saved: {final_model_path}")

    def start_server(self):
        """Start the federated learning server"""
        logger.info(f"Starting federated learning server on port {self.fl_config['federated_learning']['server_port']}")
        logger.info(f"Expected {self.expected_clients} clients for {self.max_rounds} rounds")

        self.app.run(
            host='0.0.0.0',
            port=self.fl_config['federated_learning']['server_port'],
            debug=False,
            threaded=True
        )

def load_config(config_path='config.jsn'):
    """Load main configuration"""
    with open(config_path, 'r') as f:
        return json.load(f)

def load_fl_config(fl_config_path='flConfig.jsn'):
    """Load federated learning configuration"""
    with open(fl_config_path, 'r') as f:
        return json.load(f)

if __name__ == "__main__":
    # Load configurations
    config = load_config()
    fl_config = load_fl_config()

    # Create and start server
    server = FederatedServer(config, fl_config)
    server.start_server()

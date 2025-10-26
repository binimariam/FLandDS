# Enhanced Dataset Partitioning Script for Federated Learning
# Creates device-specific dataset folders AND generates docker-compose.yml based on flConfig.jsn

import os
import json
import shutil
import numpy as np
import yaml
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_config(config_path='config.jsn'):
    """Load main configuration"""
    with open(config_path, 'r') as f:
        return json.load(f)

def load_fl_config(fl_config_path='flConfig.jsn'):
    """Load federated learning configuration"""
    with open(fl_config_path, 'r') as f:
        return json.load(f)

def generate_docker_compose(fl_config, output_path='docker-compose.yml'):
    """Generate docker-compose.yml based on FL configuration"""
    logger.info("Generating docker-compose.yml...")

    # Base docker-compose structure
    compose_config = {
        'version': '3.8',
        'services': {},
        'networks': {
            'fl-net': {
                'driver': 'bridge'
            }
        },
        'volumes': {
            'fl-data': None
        }
    }

    # Add FL Server service
    server_port = fl_config['federated_learning']['server_port']
    compose_config['services']['fl-server'] = {
        'build': {
            'context': '.',
            'dockerfile': 'Dockerfile.server'
        },
        'image': 'fl-server:latest',
        'container_name': 'fl-server',
        'ports': [f"{server_port}:{server_port}"],
        'volumes': [
            './output:/app/output',
            '../../dataset:/app/dataset'
        ],
        'environment': [
            'PYTHONUNBUFFERED=1',
            f'NUM_DEVICES={fl_config["federated_learning"]["num_devices"]}',
            f'COMMUNICATION_ROUNDS={fl_config["federated_learning"]["communication_rounds"]}',
            f'LOCAL_EPOCHS={fl_config["federated_learning"]["local_epochs"]}'
        ],
        'networks': ['fl-net'],
        'healthcheck': {
            'test': ['CMD', 'curl', '-f', f"http://localhost:{server_port}/status"],
            'interval': '30s',
            'timeout': '10s',
            'retries': 3,
            'start_period': '40s'
        }
    }

    # Add FL Client services dynamically
    for device in fl_config['devices']:
        device_id = device['device_id']
        service_name = f"fl-client-{device_id}"

        client_service = {
            'build': {
                'context': '.',
                'dockerfile': 'Dockerfile.client'
            },
            'image': 'fl-client:latest',
            'container_name': service_name,
            'depends_on': {
                'fl-server': {
                    'condition': 'service_healthy'
                }
            },
            'volumes': [
                './output:/app/output',
                f'../../datasetsFL/dataset{device_id:02d}:/app/dataset'
            ],
            'environment': [
                'PYTHONUNBUFFERED=1',
                f'CLIENT_ID={device_id}',
                f'DEVICE_ID={device_id-1}',
                f'SERVER_IP={fl_config["federated_learning"]["server_ip"]}',
                f'SERVER_PORT={server_port}',
                f'DATA_PERCENTAGE={device["data_percentage"]}',
                f'LOCAL_EPOCHS={fl_config["federated_learning"]["local_epochs"]}',
                f'LATENCY_MS={device.get("latency_ms", 100)}'
            ],
            'command': f'python demoFL.py {device_id}',
            'networks': ['fl-net']
        }

        # Add GPU configuration if device has GPU
        if device.get('has_gpu', False):
            # Smart GPU assignment: cycle through available GPUs
            gpu_id = (device_id - 1) % 2  # Assumes 2 GPUs, modify as needed
            client_service['environment'].append(f'CUDA_VISIBLE_DEVICES={gpu_id}')
            client_service['deploy'] = {
                'resources': {
                    'reservations': {
                        'devices': [{
                            'driver': 'nvidia',
                            'count': 1,
                            'capabilities': ['gpu']
                        }]
                    }
                }
            }
            logger.info(f"Device {device_id}: Assigned GPU {gpu_id}")
        else:
            # CPU only
            client_service['environment'].append('CUDA_VISIBLE_DEVICES=""')
            logger.info(f"Device {device_id}: CPU only")

        # Add port mapping if specified
        if 'port' in device:
            client_service['ports'] = [f"{device['port']}:{device['port']}"]

        compose_config['services'][service_name] = client_service

    # Convert to YAML and save
    yaml_content = yaml.dump(compose_config, default_flow_style=False, sort_keys=False)

    with open(output_path, 'w') as f:
        f.write(yaml_content)

    logger.info(f"Docker Compose file generated: {output_path}")
    logger.info(f"Generated {len(fl_config['devices'])} client services")

    return output_path

def get_file_lists(base_path, images_subdir, masks_subdir):
    """Get lists of image and mask files"""
    images_dir = os.path.join(base_path, images_subdir)
    masks_dir = os.path.join(base_path, masks_subdir)

    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not os.path.exists(masks_dir):
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    # Get all image files
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    image_files.sort()

    # Create corresponding mask file paths
    image_paths = [os.path.join(images_dir, f) for f in image_files]
    mask_paths = [os.path.join(masks_dir, f) for f in image_files]

    # Verify all masks exist
    missing_masks = [mask for mask in mask_paths if not os.path.exists(mask)]
    if missing_masks:
        logger.warning(f"Missing {len(missing_masks)} mask files")
        # Filter out missing masks
        valid_pairs = [(img, mask) for img, mask in zip(image_paths, mask_paths) if os.path.exists(mask)]
        image_paths, mask_paths = zip(*valid_pairs) if valid_pairs else ([], [])

    logger.info(f"Found {len(image_paths)} valid image-mask pairs")
    return list(image_paths), list(mask_paths)

def create_device_folders(fl_config):
    """Create folder structure for each federated device"""
    base_fl_dir = "../../datasetsFL"

    # Remove existing FL datasets directory if it exists
    if os.path.exists(base_fl_dir):
        logger.info(f"Removing existing {base_fl_dir} directory...")
        shutil.rmtree(base_fl_dir)

    # Create base directory
    os.makedirs(base_fl_dir, exist_ok=True)

    device_dirs = {}
    for device in fl_config['devices']:
        device_id = device['device_id']
        device_dir = os.path.join(base_fl_dir, f"dataset{device_id:02d}")

        # Create device directory structure
        images_dir = os.path.join(device_dir, "image")
        masks_dir = os.path.join(device_dir, "mask")

        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(masks_dir, exist_ok=True)

        device_dirs[device_id] = {
            'base': device_dir,
            'images': images_dir,
            'masks': masks_dir
        }

        logger.info(f"Created directories for device {device_id}: {device_dir}")

    return device_dirs

def partition_and_copy_dataset(config, fl_config):
    """Partition dataset and copy files to device-specific folders"""

    # Get file lists from main dataset
    base_path = config['paths']['base_path']
    images_subdir = config['paths']['images_subdir']
    masks_subdir = config['paths']['masks_subdir']

    logger.info(f"Loading dataset from: {base_path}")
    image_paths, mask_paths = get_file_lists(base_path, images_subdir, masks_subdir)

    if len(image_paths) == 0:
        raise ValueError("No valid image-mask pairs found in dataset")

    # Shuffle data consistently
    np.random.seed(42)
    indices = np.random.permutation(len(image_paths))
    image_paths = [image_paths[i] for i in indices]
    mask_paths = [mask_paths[i] for i in indices]

    # Create device folders
    device_dirs = create_device_folders(fl_config)

    # Calculate splits for each device
    total_samples = len(image_paths)
    start_idx = 0

    logger.info(f"Partitioning {total_samples} samples among {len(fl_config['devices'])} devices...")

    for device in fl_config['devices']:
        device_id = device['device_id']
        data_percentage = device['data_percentage']
        device_samples = int(total_samples * data_percentage)
        end_idx = min(start_idx + device_samples, total_samples)

        logger.info(f"Device {device_id}: Copying {end_idx - start_idx} samples ({data_percentage*100:.1f}%)")

        # Copy files for this device
        device_image_dir = device_dirs[device_id]['images']
        device_mask_dir = device_dirs[device_id]['masks']

        for i in range(start_idx, end_idx):
            # Get original file names
            img_filename = os.path.basename(image_paths[i])
            mask_filename = os.path.basename(mask_paths[i])

            # Copy image and mask
            shutil.copy2(image_paths[i], os.path.join(device_image_dir, img_filename))
            shutil.copy2(mask_paths[i], os.path.join(device_mask_dir, mask_filename))

        actual_copied = len(os.listdir(device_image_dir))
        logger.info(f"Device {device_id}: Successfully copied {actual_copied} files")

        start_idx = end_idx

    # Create summary
    create_partition_summary(fl_config, device_dirs, total_samples)

def create_partition_summary(fl_config, device_dirs, total_samples):
    """Create a summary of the dataset partitioning"""
    summary = {
        "total_samples": total_samples,
        "partitioning_date": str(np.datetime64('now')),
        "num_devices": len(fl_config['devices']),
        "devices": []
    }

    for device in fl_config['devices']:
        device_id = device['device_id']
        device_dir = device_dirs[device_id]['images']
        actual_samples = len(os.listdir(device_dir))

        device_summary = {
            "device_id": device_id,
            "expected_percentage": device['data_percentage'],
            "expected_samples": int(total_samples * device['data_percentage']),
            "actual_samples": actual_samples,
            "actual_percentage": actual_samples / total_samples,
            "has_gpu": device.get('has_gpu', False),
            "folder_path": device_dirs[device_id]['base']
        }
        summary["devices"].append(device_summary)

    # Save summary
    summary_path = "../../datasetsFL/partition_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info(f"Partition summary saved to: {summary_path}")

    # Print summary
    print("\n" + "="*70)
    print("FEDERATED LEARNING SETUP SUMMARY")
    print("="*70)
    print(f"Total samples: {total_samples}")
    print(f"Number of devices: {len(fl_config['devices'])}")
    print(f"Communication rounds: {fl_config['federated_learning']['communication_rounds']}")
    print(f"Local epochs per round: {fl_config['federated_learning']['local_epochs']}")
    print("-"*70)

    for device_info in summary["devices"]:
        gpu_status = "GPU" if device_info['has_gpu'] else "CPU"
        print(f"Device {device_info['device_id']:2d}: {device_info['actual_samples']:3d} samples "
              f"({device_info['actual_percentage']*100:5.1f}%) [{gpu_status}] -> {device_info['folder_path']}")

    print("="*70)

def main():
    try:
        # Load configurations
        logger.info("Loading configurations...")
        config = load_config()
        fl_config = load_fl_config()

        # Validate base dataset path
        base_path = config['paths']['base_path']
        if not os.path.exists(base_path):
            raise FileNotFoundError(f"Base dataset path not found: {base_path}")

        # Generate docker-compose.yml first
        compose_file = generate_docker_compose(fl_config)

        # Partition and copy dataset
        partition_and_copy_dataset(config, fl_config)

        logger.info("Setup completed successfully!")
        print("\n" + "="*70)
        print("NEXT STEPS:")
        print("="*70)
        print("1. Review the generated docker-compose.yml")
        print("2. Ensure your Dockerfile.server and Dockerfile.client are ready")
        print("3. Run: docker compose up --build")
        print("4. Monitor logs: docker compose logs -f")
        print("="*70)

    except Exception as e:
        logger.error(f"Error during setup: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    print("Enhanced Federated Learning Setup Script")
    print("This script will:")
    print("   1. Generate docker-compose.yml based on flConfig.jsn")
    print("   2. Load your main dataset from config.jsn")
    print("   3. Split it according to device percentages in flConfig.jsn")
    print("   4. Create device-specific folders with data")
    print("   5. Generate setup summary")
    print("   6. Prepare everything for: docker compose up")
    print()
    main()
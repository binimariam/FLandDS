# Deep Learning Segmentation of Chest X-ray 2D Images using U-Net with Federated Learning



This project implements federated learning approaches for chest X-ray lung segmentation using U-Net architecture.

## Dataset 
   
The dataset can be downloaded from:
- Kaggle: https://www.kaggle.com/datasets/iamtapendu/chest-x-ray-lungs-segmentation?resource=download
- Shared folder in the cloud: datasets 

The dataset contains 704 2D PNG images. The folder `image` contains the images (e.g., 1000.png) and the folder `mask` contains the labels with the same filename (e.g., 1000.png).

- Image height, width, channels =  (2908, 2789, 3)
- Mask height, width, channels  =  (2908, 2789, 3)

## Project Structure

### Core Files
- `config.jsn`:  Main configuration for model and training parameters
- `models.py`:   U-Net model architecture
- `datasets.py`: Dataset handling and preprocessing
- `train.py`:    Training classes (both centralized and federated)
- `test.py`:     Model testing and evaluation

### Federated Learning Files
- `flConfig.jsn`: Federated learning configuration (devices, IPs, data distribution)
- `flPrep.py`:  Dataset splitting for federated devices based on flConfig.jsn and docker-compose.yaml modification
- `flServer.py`:   Federated learning server implementation
- `flClient.py`:   Federated learning client implementation
- `demoFL.py`: Federated learning demo script

### Docker Files
- `Dockerfile.server` - Docker configuration for FL server
- `Dockerfile.client` - Docker configuration for FL clients
- `docker-compose.yml` - Multi-container and networking

## How ro run 

1. Install all requirements 

    pip3 install -r requirements.txt

2. build the docker images if they are not already built 
             
             docker pull tensorflow/tensorflow:2.13.0-gpu
             export DOCKER_BUILDKIT=1
             export COMPOSE_DOCKER_CLI_BUILD=1
             docker build -f Dockerfile.server -t fl-server:latest . 
             docker build -f Dockerfile.client -t fl-client:latest .

3. Modify the config files e.g. number of devices, dataset sizes, and training parameters

3. Run flPrep.py to prepare the datasets and the docker files 

             python3 flPrep.py

4. Build the docker containers and run the training

   docker compose up 



## TODOS:   

- Fix server client connection bugs 
  - [X] Done! and tested for one client  
  - [ ] Test on multiple clients
- Check the GPUs workload and the speed
* Add time recording
- Improve teh accuracy and the code in general   
- Fix the docker-compose adding block 
- Review and clean the code 
- Change the trfaining parameters for each device e.g. in prep the config.jsn take its values from flConfig.jsn 
- Record the building time
- Experiment with different parameters and record the results 
- Experiment in a virtual network
- Experiment in real network 



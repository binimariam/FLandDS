# Deep learning segmentation of chest x-ray 2d images using U-net


## Dataset 
   
   The dataset can be downloaded from:
     
     - Kaggle: dataset: https://www.kaggle.com/datasets/iamtapendu/chest-x-ray-lungs-segmentation?resource=download
     - shared folder in the cloud: datasets 

The dataset contains 704  2D png images. The folder image contains the images e.g. 1000.png and the folder mask contains the labels of images with the same filename  e.g. 1000.png. 


## How to run:

* 1. install required tools:

           pip3 install -r requirements.txt

* 2. Modify the file config.jsn and configFL.jsn e.g. number of devices, datasets size, change the paths if needed or the train parameters. 
* 2. change to the script directory e.g. 

           cd dnnFL

* 3. Partition the dataset to have different dataset for each device
           
           python3 flDataset.py

* 4. Modify the client part of the docker-compose to be the same as the number of devices 
* 5. run the docker compose 

          docker-compose up

This will load the config file then run the training based on the defined parameters. 
* In case one needs to test the model only, one can comment out the training lines in the demo file: 

          # Train model
          # trainer = Trainer(config, model, output_path)
          # history = trainer.train(train_ds, val_ds)

The test assume the model is saved in 

          output/models/unet_best_model.h5      

* The current results and checkpoints should be uploaded to the cloud sharedfolder e.g. /results/res20250606_dnnSeg/output

## Results

With the current implementation and parameters the validation accuracy is 0.98 after 30 epoch  

           Epoch 30: val_loss did not improve from 0.05284
           30/30 [==============================] - 19s 594ms/step - loss: 0.0530 - accuracy: 0.9788 - val_loss: 0.0591 - val_accuracy: 0.9776

And the test accuracy is also around 0.98           

           DETAILED TEST DATASET EVALUATION RESULTS
           =========================================
           Average Accuracy: 0.9782
           Average IoU Score: 0.9123
           Average F1 Score: 0.9518
           Average Precision: 0.9614
           Average Recall: 0.9451
           Total Images Evaluated: 96

## TODOs

Future work, not needed now for the current master theses.

- separate the metrics, the utilities, and the augmentation to different files 
- optimize the code and the parameters
- add two more datsets: 3D images, and tabular data    
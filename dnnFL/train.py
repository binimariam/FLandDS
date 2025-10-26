import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

class Trainer:
    def __init__(self, config, model, output_path):
        self.config = config
        self.model = model
        self.output_path = output_path
        self.model_path = os.path.join(output_path, 'models')
        self.figures_path = os.path.join(output_path, 'figures')
        
        # Create directories
        os.makedirs(self.model_path, exist_ok=True)
        os.makedirs(self.figures_path, exist_ok=True)
    
    def setup_callbacks(self):
        """Setup training callbacks"""
        return [
            ModelCheckpoint(
                filepath=os.path.join(self.model_path, "unet_best_model.h5"),
                save_best_only=True,
                monitor="val_loss",
                verbose=1
            ),
            EarlyStopping(
                patience=self.config['training']['early_stopping_patience'], 
                restore_best_weights=True, 
                verbose=1
            )
        ]
    
    def compile_model(self):
        """Compile the model"""
        self.model.compile(
            optimizer=self.config['model']['optimizer'],
            loss=self.config['model']['loss'],
            metrics=self.config['model']['metrics']
        )
    
    def train(self, train_ds, val_ds, fl_client=None, num_samples=None):
        """Train the model"""
        self.compile_model()
        callbacks = self.setup_callbacks()
        
        print("Starting model training...")
        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config['training']['epochs'],
            callbacks=callbacks,
            verbose=1
        )
        
        # FEDERATED LEARNING ADDITION - Only these 4 lines added!
        if fl_client is not None:
            fl_client.local_model.set_weights(self.model.get_weights())
            fl_client.send_model_update(num_samples)
            fl_client.get_global_model()
            self.model.set_weights(fl_client.local_model.get_weights())
        
        self.plot_training_history(history)
        return history
    
    def plot_training_history(self, history):
        """Plot and save training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Plot training & validation loss
        ax1.plot(history.history['loss'], label='Training Loss')
        ax1.plot(history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)

        # Plot training & validation accuracy
        ax2.plot(history.history['accuracy'], label='Training Accuracy')
        ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(self.figures_path, 'training_history.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        print("Training history saved!")
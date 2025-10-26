import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import accuracy_score, jaccard_score, f1_score

class Tester:
    def __init__(self, config, output_path):
        self.config = config
        self.output_path = output_path
        self.model_path = os.path.join(output_path, 'models')
        self.figures_path = os.path.join(output_path, 'figures')
    
    def load_best_model(self):
        """Load the best trained model"""
        model_file = os.path.join(self.model_path, "unet_best_model.h5")
        return tf.keras.models.load_model(model_file)
    
    def visualize_predictions(self, model, test_ds):
        """Visualize model predictions"""
        num_samples = self.config['prediction']['num_samples_to_visualize']
        threshold = self.config['prediction']['threshold']
        
        for batch_idx, (images, masks) in enumerate(test_ds.take(1)):
            preds = model.predict(images)
            preds = (preds > threshold).astype("float32")

            for i in range(min(num_samples, len(images))):
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))

                # Original Image
                axes[0].imshow(images[i].numpy())
                axes[0].set_title("Input Image")
                axes[0].axis("off")

                # Ground Truth Mask
                axes[1].imshow(masks[i].numpy().squeeze(), cmap="viridis")
                axes[1].set_title("True Mask")
                axes[1].axis("off")

                # Predicted Mask
                axes[2].imshow(preds[i].squeeze(), cmap="viridis")
                axes[2].set_title("Predicted Mask")
                axes[2].axis("off")

                plt.tight_layout()
                plt.savefig(
                    os.path.join(self.figures_path, f'prediction_sample_{i+1}.png'),
                    dpi=300,
                    bbox_inches='tight'
                )
                plt.close()

        print("Prediction samples saved!")
    
    def compute_test_metrics(self, model, test_dataset):
        """Compute various metrics for the test dataset"""
        print("Computing test metrics...")
        threshold = self.config['prediction']['threshold']

        all_true_masks = []
        all_pred_masks = []
        total_accuracy = 0
        total_batches = 0

        # Iterate through test dataset
        for batch_idx, (images, true_masks) in enumerate(test_dataset):
            # Make predictions
            pred_masks = model.predict(images, verbose=0)
            pred_masks_binary = (pred_masks > threshold).astype(np.float32)

            # Convert true masks to binary as well (in case they're continuous)
            true_masks_binary = (true_masks.numpy() > threshold).astype(np.float32)

            # Flatten masks for metric calculation
            true_flat = true_masks_binary.flatten()
            pred_flat = pred_masks_binary.flatten()

            # Convert to integers for sklearn metrics (0 or 1)
            true_flat_int = true_flat.astype(int)
            pred_flat_int = pred_flat.astype(int)

            # Store for overall metrics
            all_true_masks.extend(true_flat_int)
            all_pred_masks.extend(pred_flat_int)

            # Calculate batch accuracy
            batch_accuracy = np.mean(true_flat_int == pred_flat_int)
            total_accuracy += batch_accuracy
            total_batches += 1

            print(f"Batch {batch_idx + 1}: Accuracy = {batch_accuracy:.4f}")

        # Calculate overall metrics
        overall_accuracy = total_accuracy / total_batches
        pixel_accuracy = accuracy_score(all_true_masks, all_pred_masks)
        
        # Handle edge cases for IoU and F1 score
        try:
            iou_score = jaccard_score(all_true_masks, all_pred_masks, average='binary', zero_division=0)
        except ValueError:
            print("Warning: IoU score calculation failed, setting to 0")
            iou_score = 0.0
            
        try:
            f1 = f1_score(all_true_masks, all_pred_masks, average='binary', zero_division=0)
        except ValueError:
            print("Warning: F1 score calculation failed, setting to 0")
            f1 = 0.0

        metrics = {
            'batch_accuracy': overall_accuracy,
            'pixel_accuracy': pixel_accuracy,
            'iou_score': iou_score,
            'f1_score': f1
        }

        self.save_results(metrics)
        return metrics
    
    def save_results(self, metrics):
        """Save test results to file"""
        results_text = f"""
TEST DATASET EVALUATION RESULTS
================================
Average Batch Accuracy: {metrics['batch_accuracy']:.4f}
Pixel-wise Accuracy: {metrics['pixel_accuracy']:.4f}
IoU (Jaccard) Score: {metrics['iou_score']:.4f}
F1 Score: {metrics['f1_score']:.4f}
"""
        
        with open(os.path.join(self.output_path, 'test_results.txt'), 'w') as f:
            f.write(results_text)
        
        print("Test results saved!")
        print(results_text)
    
    def compute_detailed_metrics(self, model, test_dataset):
        """Compute more detailed metrics including per-image statistics"""
        print("Computing detailed test metrics...")
        threshold = self.config['prediction']['threshold']
        
        image_metrics = []
        
        for batch_idx, (images, true_masks) in enumerate(test_dataset):
            pred_masks = model.predict(images, verbose=0)
            pred_masks_binary = (pred_masks > threshold).astype(np.float32)
            true_masks_binary = (true_masks.numpy() > threshold).astype(np.float32)
            
            # Calculate metrics for each image in the batch
            for i in range(len(images)):
                true_flat = true_masks_binary[i].flatten().astype(int)
                pred_flat = pred_masks_binary[i].flatten().astype(int)
                
                # Calculate per-image metrics
                accuracy = np.mean(true_flat == pred_flat)
                
                # Calculate IoU manually to avoid sklearn issues
                intersection = np.sum(true_flat * pred_flat)
                union = np.sum(true_flat) + np.sum(pred_flat) - intersection
                iou = intersection / union if union > 0 else 0.0
                
                # Calculate F1 manually
                tp = intersection
                fp = np.sum(pred_flat) - tp
                fn = np.sum(true_flat) - tp
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                
                image_metrics.append({
                    'batch': batch_idx,
                    'image': i,
                    'accuracy': accuracy,
                    'iou': iou,
                    'f1': f1,
                    'precision': precision,
                    'recall': recall
                })
        
        # Calculate overall statistics
        avg_accuracy = np.mean([m['accuracy'] for m in image_metrics])
        avg_iou = np.mean([m['iou'] for m in image_metrics])
        avg_f1 = np.mean([m['f1'] for m in image_metrics])
        avg_precision = np.mean([m['precision'] for m in image_metrics])
        avg_recall = np.mean([m['recall'] for m in image_metrics])
        
        detailed_results = {
            'average_accuracy': avg_accuracy,
            'average_iou': avg_iou,
            'average_f1': avg_f1,
            'average_precision': avg_precision,
            'average_recall': avg_recall,
            'per_image_metrics': image_metrics
        }
        
        self.save_detailed_results(detailed_results)
        return detailed_results
    
    def save_detailed_results(self, results):
        """Save detailed test results to file"""
        results_text = f"""
DETAILED TEST DATASET EVALUATION RESULTS
=========================================
Average Accuracy: {results['average_accuracy']:.4f}
Average IoU Score: {results['average_iou']:.4f}
Average F1 Score: {results['average_f1']:.4f}
Average Precision: {results['average_precision']:.4f}
Average Recall: {results['average_recall']:.4f}

Total Images Evaluated: {len(results['per_image_metrics'])}
"""
        
        with open(os.path.join(self.output_path, 'detailed_test_results.txt'), 'w') as f:
            f.write(results_text)
            f.write("\n\nPER-IMAGE METRICS:\n")
            f.write("Batch\tImage\tAccuracy\tIoU\tF1\tPrecision\tRecall\n")
            for metric in results['per_image_metrics']:
                f.write(f"{metric['batch']}\t{metric['image']}\t"
                       f"{metric['accuracy']:.4f}\t{metric['iou']:.4f}\t"
                       f"{metric['f1']:.4f}\t{metric['precision']:.4f}\t"
                       f"{metric['recall']:.4f}\n")
        
        print("Detailed test results saved!")
        print(results_text)
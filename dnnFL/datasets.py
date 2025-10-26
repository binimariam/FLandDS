import os
import cv2
import numpy as np
import tensorflow as tf
import albumentations as A
import matplotlib.pyplot as plt

class DatasetHandler:
    def __init__(self, config):
        self.config = config
        # Convert relative paths to absolute paths
        self.base_path = os.path.abspath(os.path.expanduser(config['paths']['base_path']))
        self.images_path = os.path.join(self.base_path, config['paths']['images_subdir'])
        self.masks_path = os.path.join(self.base_path, config['paths']['masks_subdir'])
        self.augment = self._setup_augmentation()
        
        # Verify paths exist
        self._verify_paths()
        
    def _verify_paths(self):
        """Verify that all required paths exist"""
        if not os.path.exists(self.base_path):
            raise FileNotFoundError(f"Base path does not exist: {self.base_path}")
        if not os.path.exists(self.images_path):
            raise FileNotFoundError(f"Images path does not exist: {self.images_path}")
        if not os.path.exists(self.masks_path):
            raise FileNotFoundError(f"Masks path does not exist: {self.masks_path}")
        
        print(f"Base path: {self.base_path}")
        print(f"Images path: {self.images_path}")
        print(f"Masks path: {self.masks_path}")
        print(f"Total Number of Images: {len(os.listdir(self.images_path))}")
        print(f"Total Number of Masks: {len(os.listdir(self.masks_path))}")
        
    def _setup_augmentation(self):
        aug_config = self.config['augmentation']
        return A.Compose([
            A.HorizontalFlip(p=aug_config['horizontal_flip_prob']),
            A.RandomBrightnessContrast(p=aug_config['brightness_contrast_prob']),
            A.GaussianBlur(p=aug_config['gaussian_blur_prob']),
            A.GaussNoise(var_limit=tuple(aug_config['gauss_noise_var_limit']), 
                        p=aug_config['gauss_noise_prob']),
            A.Resize(self.config['model']['input_shape'][0], 
                    self.config['model']['input_shape'][1]),
        ])
    
    def get_file_lists(self):
        """Get lists of image and mask file paths"""
        images_ds = [os.path.join(self.images_path, img) 
                    for img in sorted(os.listdir(self.images_path))]
        mask_ds = [os.path.join(self.masks_path, img) 
                  for img in sorted(os.listdir(self.masks_path))]
        return images_ds, mask_ds
    
    def preprocess_images(self, image_paths, mask_paths):
        """Custom preprocessing function"""
        image_path = image_paths.decode()
        mask_path = mask_paths.decode()

        # Read and resize the input image
        image = cv2.imread(image_path)

        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        image = cv2.resize(image, (self.config['model']['input_shape'][1], 
                                 self.config['model']['input_shape'][0]))

        # Read and resize the corresponding mask
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not read mask: {mask_path}")
        mask = cv2.resize(mask, (self.config['model']['input_shape'][1], 
                               self.config['model']['input_shape'][0]))
        mask = np.expand_dims(mask, axis=-1)

        # Apply augmentations
        augmented = self.augment(image=image, mask=mask)

        # Normalize to [0, 1] and convert to float32
        image = augmented["image"] / 255.0
        mask = augmented["mask"] / 255.0

        return image.astype(np.float32), mask.astype(np.float32)

    def augment_images(self, images_path, mask_path):
        """TensorFlow wrapper for preprocessing function"""
        image, mask = tf.numpy_function(
            func=self.preprocess_images,
            inp=(images_path, mask_path),
            Tout=[tf.float32, tf.float32],
        )
        image.set_shape(self.config['model']['input_shape'])
        mask.set_shape(self.config['model']['input_shape'][:2] + [1])
        return image, mask

    def create_dataset(self):
        """Create and split the dataset"""
        image_paths, mask_paths = self.get_file_lists()
        
        dataset = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
        dataset = dataset.map(self.augment_images, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.shuffle(self.config['training']['shuffle_buffer'])
        dataset = dataset.batch(self.config['training']['batch_size'])
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        # Split dataset
        total_size = len(image_paths) // self.config['training']['batch_size']
        train_size = int(self.config['training']['train_split'] * total_size)
        val_size = int(self.config['training']['val_split'] * total_size)

        train_ds = dataset.take(train_size)
        val_ds = dataset.skip(train_size).take(val_size)
        test_ds = dataset.skip(train_size + val_size)

        return train_ds, val_ds, test_ds, (train_size, val_size, total_size - train_size - val_size)

    def visualize_samples(self, output_path):
        """Visualize sample images and masks"""
        images_ds, mask_ds = self.get_file_lists()

        # Read and resize the input image
        img = cv2.imread(images_ds[0])
        height, width, channels = img.shape
        print("Image height, width, channels = ",img.shape)
        
        msk = cv2.imread(mask_ds[0])
        height, width, channels = msk.shape
        print("Mask height, width, channels = ",msk.shape)
                
        # Visualize sample images
        fig, ax = plt.subplots(1, 5, figsize=(15, 5))
        fig.suptitle('Sample Chest X-ray Images', fontsize=16)

        for i, img in enumerate(images_ds[:5]):
            image = cv2.imread(img)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image_rgb, (256, 256))
            ax[i].imshow(image)
            ax[i].axis("off")
            ax[i].set_title(f'Image {i+1}')

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'sample_xray_images.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()

        # Visualize sample masks
        fig, ax = plt.subplots(1, 5, figsize=(15, 5))
        fig.suptitle('Sample Lung Masks', fontsize=16)

        for i, img in enumerate(mask_ds[:5]):
            image = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
            image = cv2.resize(image, (256, 256))
            ax[i].imshow(image, cmap='gray')
            ax[i].axis("off")
            ax[i].set_title(f'Mask {i+1}')

        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'sample_masks.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Sample visualizations saved!")
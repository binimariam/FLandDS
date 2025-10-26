import tensorflow as tf

class UNetModel:
    def __init__(self, input_shape=(256, 256, 3)):
        self.input_shape = input_shape
    
    def build_model(self):
        """Build U-Net architecture for image segmentation"""
        x = tf.keras.layers.Input(shape=self.input_shape)

        # Encoder - Contracting Path
        # Level 1
        l1_conv1 = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        l1_conv2 = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(l1_conv1)
        l1_pool = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(l1_conv2)

        # Level 2
        l2_conv1 = tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same')(l1_pool)
        l2_conv2 = tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same')(l2_conv1)
        l2_pool = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(l2_conv2)

        # Level 3
        l3_conv1 = tf.keras.layers.Conv2D(256, 3, activation='relu', padding='same')(l2_pool)
        l3_conv2 = tf.keras.layers.Conv2D(256, 3, activation='relu', padding='same')(l3_conv1)
        l3_pool = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(l3_conv2)

        # Level 4
        l4_conv1 = tf.keras.layers.Conv2D(512, 3, activation='relu', padding='same')(l3_pool)
        l4_conv2 = tf.keras.layers.Conv2D(512, 3, activation='relu', padding='same')(l4_conv1)
        l4_pool = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(l4_conv2)

        # Bottleneck
        l5_conv1 = tf.keras.layers.Conv2D(1024, 3, activation='relu', padding='same')(l4_pool)
        l5_conv2 = tf.keras.layers.Conv2D(1024, 3, activation='relu', padding='same')(l5_conv1)

        # Decoder - Expanding Path
        # Level 1
        up6 = tf.keras.layers.Conv2DTranspose(512, 2, strides=(2, 2), padding='same')(l5_conv2)
        concat6 = tf.keras.layers.Concatenate()([up6, l4_conv2])
        l6_conv1 = tf.keras.layers.Conv2D(512, 3, activation='relu', padding='same')(concat6)
        l6_conv2 = tf.keras.layers.Conv2D(512, 3, activation='relu', padding='same')(l6_conv1)

        # Level 2
        up5 = tf.keras.layers.Conv2DTranspose(256, 2, strides=(2, 2), padding='same')(l6_conv2)
        concat5 = tf.keras.layers.Concatenate()([up5, l3_conv2])
        l5_conv3 = tf.keras.layers.Conv2D(256, 3, activation='relu', padding='same')(concat5)
        l5_conv4 = tf.keras.layers.Conv2D(256, 3, activation='relu', padding='same')(l5_conv3)

        # Level 3
        up4 = tf.keras.layers.Conv2DTranspose(128, 2, strides=(2, 2), padding='same')(l5_conv4)
        concat4 = tf.keras.layers.Concatenate()([up4, l2_conv2])
        l4_conv3 = tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same')(concat4)
        l4_conv4 = tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same')(l4_conv3)

        # Level 4
        up3 = tf.keras.layers.Conv2DTranspose(64, 2, strides=(2, 2), padding='same')(l4_conv4)
        concat3 = tf.keras.layers.Concatenate()([up3, l1_conv2])
        l3_conv3 = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(concat3)
        l3_conv4 = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(l3_conv3)

        # Output Layer
        output = tf.keras.layers.Conv2D(1, 1, activation='sigmoid')(l3_conv4)

        model = tf.keras.Model(inputs=x, outputs=output)
        return model

class ModelFactory:
    @staticmethod
    def create_model(model_name, input_shape):
        if model_name.lower() == 'unet':
            return UNetModel(input_shape).build_model()
        else:
            raise ValueError(f"Unknown model: {model_name}")
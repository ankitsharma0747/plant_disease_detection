from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
import tensorflow as tf

def build_transfer_model(num_classes, input_shape):
    """Builds and compiles a fine-tuned ResNet50 model."""
    
    # Load the base model without the classification layer (include_top=False)
    base_model = ResNet50(
        weights='imagenet', 
        include_top=False,  
        input_shape=input_shape
    )

    # Freeze the layers in the base model (crucial for initial transfer learning)
    for layer in base_model.layers:
        layer.trainable = False

    # Define the new classification head
    x = base_model.output
    x = GlobalAveragePooling2D(name='avg_pool')(x) # Condenses the feature maps
    x = Dense(512, activation='relu', name='dense_1')(x)
    x = Dropout(0.5)(x) # Helps prevent overfitting
    predictions = Dense(num_classes, activation='softmax', name='predictions')(x)

    # Combine base model and new head
    model = Model(inputs=base_model.input, outputs=predictions)

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.0001), # Use a low learning rate for fine-tuning
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
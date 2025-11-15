import tensorflow as tf
import os

# Configuration constants
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

def augment(image, label):
    # Cast to float32 BEFORE division (The fix from the previous step)
    image = tf.cast(image, tf.float32) / 255.0
    # Add basic augmentation (e.g., random flip)
    image = tf.image.random_flip_left_right(image)
    return image, label

# src/tf_data_loader.py (New loading function)

# ... (IMAGE_SIZE, BATCH_SIZE, and augment function remain the same) ...

def load_split_tf_data_datasets(data_root_dir):
    """
    Loads data from pre-split train/valid directories using tf.data.Dataset.
    """
    
    # 1. Load the Training Dataset
    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_root_dir, 'train'),
        labels='inferred',
        label_mode='categorical',
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    # 2. Load the Validation Dataset
    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(data_root_dir, 'valid'),
        labels='inferred',
        label_mode='categorical',
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False 
    )

    # 3. Get Class Names and save them
    class_names = train_ds.class_names
    # ... (rest of the class name saving logic remains the same) ...
    with open('models/class_names.txt', 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")
            
    print(f"Total Classes: {len(class_names)}")
    
    # 4. Apply Augmentation and Optimization (Mapping the datasets)
    AUTOTUNE = tf.data.AUTOTUNE
    
    train_ds = train_ds.map(augment, num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    val_ds = val_ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y), num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, len(class_names), class_names
    
    # --- Training Dataset Loader ---
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='categorical',
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        validation_split=validation_split,
        subset='training',
        seed=42 # Use a seed to ensure non-overlapping split
    )
    
    # --- Validation Dataset Loader ---
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='categorical',
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False, # No need to shuffle validation data
        validation_split=validation_split,
        subset='validation',
        seed=42
    )

    # 1. Check for empty validation set (Safety check)
    if not tf.data.experimental.cardinality(val_ds).numpy() > 0:
        print("ERROR: Validation dataset is empty. Check data size or validation_split ratio.")
        return None, None, 0, [] # Return None to trigger the Type Error safety

    # 2. Get Class Names and save them
    class_names = train_ds.class_names
    with open('models/class_names.txt', 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")
            
    print(f"Total Classes: {len(class_names)}")
    
    # 3. Apply Augmentation and Optimization
    AUTOTUNE = tf.data.AUTOTUNE
    
    # Apply Augmentation (with normalization built into augment function)
    train_ds = train_ds.map(augment, num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    # Apply only normalization to validation set
    val_ds = val_ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y), num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, len(class_names), class_names


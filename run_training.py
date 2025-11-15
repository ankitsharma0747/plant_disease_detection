import os
import tensorflow as tf
import pandas as pd
from src.tf_data_loader import load_split_tf_data_datasets, IMAGE_SIZE, BATCH_SIZE
from src.model_builder import build_transfer_model 

# ----------------- ESSENTIAL MACOS STABILITY FIXES ------------------

# 1. Bypass conflicts in underlying libraries (Common macOS fix)
os.environ['KMP_DUPLICATE_LIB_OK']='True' 

# 2. Force TensorFlow to use only 1 thread for concurrent operations (Eliminates the mutex error)
# This removes the concurrency issue causing the 'mutex lock failed' crash.
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

# ---------------------------------------------------------------------

# Define INPUT_SHAPE needed for model_builder (assuming 3 color channels)
INPUT_SHAPE = IMAGE_SIZE + (3,)

# --- Configuration ---
# Use one consistent variable for the root data path
DATA_ROOT_DIR = 'dataset' # Assuming the 'train' and 'valid' folders are inside 'data'
MODEL_PATH = 'models/plant_disease_resnet50.h5'
EPOCHS = 5 

if __name__ == "__main__":
    
    # Check for the root data directory (which should contain 'train' and 'valid' subfolders)
    if not os.path.exists(DATA_ROOT_DIR): 
        print(f"ERROR: Data root directory not found. Please create or check: {DATA_ROOT_DIR}")
    else:
        # 1. Load Data (CALLING THE CORRECT FUNCTION NAME)
        train_ds, val_ds, num_classes, class_names = load_split_tf_data_datasets(DATA_ROOT_DIR)
        
        # Check if the load was successful (as per the safeguard added to the loader)
        if train_ds is None or val_ds is None:
            print("ERROR: Data loading failed. Ensure your data structure is 'data/[train/valid]/[class_name]' and folders are not empty.")
        else:
            # 2. Build Model
            print(f"Building model for {num_classes} classes.")
            model = build_transfer_model(num_classes, INPUT_SHAPE)
            
            # 3. Train Model
            print("\nStarting training with tf.data.Dataset...")
            history = model.fit(
                train_ds,
                epochs=EPOCHS,
                validation_data=val_ds
            )
            
            # 4. Save Model
            model.save(MODEL_PATH)
            print(f"\nTraining complete. Model saved to {MODEL_PATH}")
    
            # 5. Save History 
            pd.DataFrame(history.history).to_csv('models/model_history.csv', index=False)
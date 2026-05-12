import os
import shutil
import numpy as np

def create_val_split(data_dir, test_dir_name='test', val_dir_name='val', split_ratio=0.5):
    """
    FER-2013 dataset usually comes with a 'train' directory and a 'test' directory.
    This function splits the test directory into validation and testing directories,
    moving 50% of the testing images into a new 'val' folder to satisfy the requirement
    of an 80% train / 10% val / 10% test split.
    """
    test_path = os.path.join(data_dir, test_dir_name)
    val_path = os.path.join(data_dir, val_dir_name)
    
    if not os.path.exists(test_path):
        print(f"Error: Test directory '{test_path}' not found.")
        print("Please ensure the FER-2013 dataset is placed in the 'data' folder correctly.")
        return
        
    if os.path.exists(val_path):
        print(f"Validation directory already exists at {val_path}. No split needed.")
        return

    os.makedirs(val_path, exist_ok=True)
    
    classes = os.listdir(test_path)
    for c in classes:
        class_test_path = os.path.join(test_path, c)
        class_val_path = os.path.join(val_path, c)
        
        if not os.path.isdir(class_test_path):
            continue
            
        os.makedirs(class_val_path, exist_ok=True)
        images = os.listdir(class_test_path)
        
        # Set a fixed seed for reproducibility
        np.random.seed(42)
        np.random.shuffle(images)
        
        # Split half for validation, half for testing
        val_size = int(len(images) * split_ratio)
        val_images = images[:val_size]
        
        # Move files
        for img in val_images:
            src = os.path.join(class_test_path, img)
            dst = os.path.join(class_val_path, img)
            shutil.move(src, dst)
            
    print("Validation split created successfully! Data is now distributed across train, val, and test.")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_directory = os.path.join(project_root, 'data')
    create_val_split(data_directory)

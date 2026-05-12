import os
import cv2
import numpy as np

def generate_dummy_data(data_dir, num_samples_per_class=10):
    classes = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
    splits = ['train', 'test']
    
    os.makedirs(data_dir, exist_ok=True)
    
    for split in splits:
        split_dir = os.path.join(data_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        
        for c in classes:
            class_dir = os.path.join(split_dir, c)
            os.makedirs(class_dir, exist_ok=True)
            
            for i in range(num_samples_per_class):
                # Creating a 48x48 random noise image
                dummy_img = np.random.randint(0, 256, (48, 48), dtype=np.uint8)
                img_path = os.path.join(class_dir, f"dummy_{i}.jpg")
                cv2.imwrite(img_path, dummy_img)
                
    print(f"Successfully generated {num_samples_per_class} dummy images per class in '{data_dir}'.")
    print("You can now test running 'python src/dataset_loader.py' and 'python src/train.py'.")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_directory = os.path.join(project_root, 'data')
    generate_dummy_data(data_directory)

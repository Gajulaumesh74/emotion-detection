import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_data_generators(data_dir, batch_size=64, target_size=(48, 48)):
    """
    Creates the training, validation, and testing ImageDataGenerators.
    Includes data augmentation for the training set.
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')
    
    # 3. DATA PREPROCESSING
    # Data Augmentation & Normalization (rescale) for Training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2]
    )

    # Only Normalization (rescale) for Validation and Testing
    val_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    print("Loading Training Data:")
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=target_size,
        color_mode='grayscale',
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    print("Loading Validation Data:")
    try:
        val_generator = val_datagen.flow_from_directory(
            val_dir,
            target_size=target_size,
            color_mode='grayscale',
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
    except FileNotFoundError:
        print("Validation directory not found. Please run dataset_loader.py first.")
        val_generator = None
    
    print("Loading Testing Data:")
    try:
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=target_size,
            color_mode='grayscale',
            batch_size=batch_size,
            class_mode='categorical',
            shuffle=False
        )
    except FileNotFoundError:
        print("Test directory not found.")
        test_generator = None
        
    return train_generator, val_generator, test_generator

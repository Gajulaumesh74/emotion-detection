import os
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam
from preprocessing import get_data_generators
from model import create_model

def plot_curves(history, save_dir):
    """
    Plots training and validation accuracy and loss tracking curves.
    """
    plt.figure(figsize=(12, 4))
    
    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(loc='lower right')

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'))
    print(f"Training curves saved to {os.path.join(save_dir, 'training_curves.png')}")

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_dir = os.path.join(project_root, 'data')
    models_dir = os.path.join(project_root, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    # 5. TRAINING PARAMETERS
    batch_size = 64
    epochs = 10
    input_shape = (48, 48, 1)
    num_classes = 7

    print("Initializing data generators...")
    train_generator, val_generator, _ = get_data_generators(data_dir, batch_size=batch_size, target_size=(48, 48))
    
    if train_generator is None or val_generator is None:
        print("Required data is missing. Make sure you have downloaded the data and ran dataset_loader.py")
        return

    print("Creating model architecture...")
    model = create_model(input_shape=input_shape, num_classes=num_classes)
    
    # Compiling with Adam and Categorical Crossentropy as per requirements
    optimizer = Adam()
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    
    print(f"Starting training for {epochs} epochs...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.n // train_generator.batch_size,
        epochs=epochs,
        validation_data=val_generator,
        validation_steps=val_generator.n // val_generator.batch_size
    )
    
    # Save the trained model (.h5 format)
    model_path = os.path.join(models_dir, 'emotion_model.h5')
    model.save(model_path)
    print(f"Model saved successfully at {model_path}")
    
    # Save training progress curves
    plot_curves(history, models_dir)

if __name__ == "__main__":
    main()

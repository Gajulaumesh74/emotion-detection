from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

def create_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Builds a Convolutional Neural Network (CNN) as per requirements:
    - Layer 1: Conv2D(32, 3x3, ReLU) -> MaxPooling2D
    - Layer 2: Conv2D(64, 3x3, ReLU) -> MaxPooling2D
    - Layer 3: Conv2D(128, 3x3, ReLU) -> MaxPooling2D
    - Fully Connected: Flatten -> Dense(128, ReLU) -> Dropout(0.5)
    - Output: Dense(7, Softmax)
    """
    model = Sequential([
        # Layer 1
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(2, 2)),
        
        # Layer 2
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        # Layer 3
        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        # Fully Connected Layer
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        
        # Output Layer
        Dense(num_classes, activation='softmax')
    ])
    
    return model

if __name__ == "__main__":
    # Test model building
    model = create_model()
    model.summary()

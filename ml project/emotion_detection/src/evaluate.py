import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from tensorflow.keras.models import load_model
from preprocessing import get_data_generators

def evaluate_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_dir = os.path.join(project_root, 'data')
    models_dir = os.path.join(project_root, 'models')
    
    model_path = os.path.join(models_dir, 'emotion_model.h5')
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train the model first.")
        return
        
    print("Loading saved model (.h5)...")
    model = load_model(model_path)
    
    print("Loading test dataset...")
    # Load generators; only test data is strictly needed here
    _, _, test_generator = get_data_generators(data_dir, batch_size=64, target_size=(48, 48))
    
    if test_generator is None:
        print("Cannot evaluate without test data.")
        return

    print("Evaluating model...")
    # Evaluate provides overall loss and accuracy
    results = model.evaluate(test_generator)
    print(f"Test Loss: {results[0]:.4f}")
    print(f"Test Accuracy: {results[1]:.4f}")

    # Generate predictions
    print("Generating predictions on test data for precision/recall and confusion matrix...")
    test_generator.reset() # Reset to align predictions with true labels
    predictions = model.predict(test_generator, steps=int(np.ceil(test_generator.n / test_generator.batch_size)))
    y_pred = np.argmax(predictions, axis=1)
    
    # We must slice y_true properly because if batch size doesn't divide number of samples
    # the predictions and y_true could be out of sync if we pull from generator multiple times without resetting
    y_true = test_generator.classes
    y_pred = y_pred[:len(y_true)] # align sizes safely
    
    class_labels = list(test_generator.class_indices.keys())

    # Calculate metrics
    precision, recall, f1_score, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    
    print("\n--- Detailed Evaluation Metrics ---")
    print(f"Accuracy:  {results[1]:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1_score:.4f}")

    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=class_labels))

    print("\n--- Confusion Matrix ---")
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    cm_path = os.path.join(models_dir, 'confusion_matrix.png')
    plt.savefig(cm_path)
    print(f"Confusion matrix visualized and saved to {cm_path}")

if __name__ == "__main__":
    evaluate_model()

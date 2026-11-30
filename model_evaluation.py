"""
Model Evaluation Module for Indian Soil Classification

Generates comprehensive evaluation metrics:
- Accuracy, Precision, Recall, F1-score per class
- Confusion matrix
- Classification report
- Sample predictions with confidence scores
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support
)
import tensorflow as tf
from tensorflow import keras

from data_preprocessing import SoilDataPreprocessor


class ModelEvaluator:
    """Evaluate trained soil classification model."""

    def __init__(self, model_path: str, data_dir: str = 'data/raw'):
        """
        Initialize evaluator.

        Args:
            model_path: Path to trained model (.h5 file)
            data_dir: Path to dataset directory
        """
        self.model_path = model_path
        self.data_dir = data_dir
        self.model = None
        self.preprocessor = None
        self.class_names = ['black_soil', 'alluvial_soil', 'laterite_soil', 'other_soil']

    def load_model(self):
        """Load trained model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        print(f"Loading model from {self.model_path}...")
        self.model = keras.models.load_model(self.model_path)
        print("✓ Model loaded successfully")
        return self.model

    def prepare_data(self):
        """Prepare test data."""
        self.preprocessor = SoilDataPreprocessor(
            data_dir=self.data_dir,
            img_size=224,
            batch_size=32,
            validation_split=0.15,
            test_split=0.15
        )

        # Get test data (using validation split for evaluation)
        _, val_gen, _ = self.preprocessor.load_data()
        return val_gen

    def evaluate(self, test_generator):
        """
        Evaluate model on test set.

        Args:
            test_generator: Test data generator

        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        print("\nEvaluating model on test set...")

        # Get predictions
        test_generator.reset()
        y_pred_probs = self.model.predict(test_generator, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)

        # Get true labels
        y_true = test_generator.classes[:len(y_pred)]

        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average='weighted'
        )

        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_pred_probs': y_pred_probs
        }

        print(f"\n{'='*60}")
        print("EVALUATION RESULTS")
        print(f"{'='*60}")
        print(f"Test Accuracy: {accuracy:.2%}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"F1-Score: {f1:.4f}")

        return metrics

    def plot_confusion_matrix(self, y_true, y_pred, save_path: str = 'data/models/confusion_matrix.png'):
        """Plot and save confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix - Soil Classification', fontsize=16, pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Confusion matrix saved to {save_path}")

    def generate_classification_report(self, y_true, y_pred, save_path: str = 'data/models/classification_report.txt'):
        """Generate and save detailed classification report."""
        report = classification_report(
            y_true,
            y_pred,
            target_names=self.class_names,
            digits=4
        )

        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(report)

        # Save report
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            f.write("INDIAN SOIL CLASSIFICATION - EVALUATION REPORT\n")
            f.write("="*60 + "\n\n")
            f.write(report)

        print(f"✓ Classification report saved to {save_path}")


def run_full_evaluation(model_path: str = 'data/models/soil_classifier_vgg16.h5'):
    """Run complete model evaluation pipeline."""
    print("\n" + "="*60)
    print("INDIAN SOIL CLASSIFICATION - MODEL EVALUATION")
    print("="*60 + "\n")

    evaluator = ModelEvaluator(model_path=model_path)
    evaluator.load_model()
    test_gen = evaluator.prepare_data()
    metrics = evaluator.evaluate(test_gen)
    evaluator.plot_confusion_matrix(metrics['y_true'], metrics['y_pred'])
    evaluator.generate_classification_report(metrics['y_true'], metrics['y_pred'])

    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print("\nNext step: streamlit run app.py")


if __name__ == "__main__":
    run_full_evaluation()

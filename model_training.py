"""
VGG16 Transfer Learning Model Training for Indian Soil Classification

Fixes vs. the original:
- Stage 2 now continues training the SAME model (original rebuilt a fresh
  VGG16 + random head, discarding Stage 1 -> same prediction for every image)
- Fine-tuning unfreezes layers and recompiles instead of rebuilding
- Stage 1 + Stage 2 histories are merged for plotting
- class_weight for imbalanced classes
- class_indices saved so the app can map predictions to labels
- Prediction-distribution check to catch "one class for everything"
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)

from data_preprocessing import SoilDataPreprocessor


class SoilClassifierVGG16:
    """VGG16-based soil classifier with transfer learning."""

    def __init__(self, num_classes: int = 4, img_size: int = 224,
                 learning_rate: float = 1e-4):
        self.num_classes = num_classes
        self.img_size = img_size
        self.learning_rate = learning_rate
        self.model = None
        self.base_model = None
        self.history = {}  # merged across stages

    # ------------------------------------------------------------------
    def build_model(self):
        """Build VGG16 model with frozen base (feature-extraction stage)."""
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_size, self.img_size, 3)
        )
        base_model.trainable = False

        x = base_model.output
        x = GlobalAveragePooling2D(name='global_avg_pool')(x)
        x = Dense(512, activation='relu', name='fc1')(x)
        x = Dropout(0.5, name='dropout1')(x)
        x = Dense(256, activation='relu', name='fc2')(x)
        x = Dropout(0.3, name='dropout2')(x)
        outputs = Dense(self.num_classes, activation='softmax',
                        name='predictions')(x)

        model = Model(inputs=base_model.input, outputs=outputs,
                      name='soil_vgg16')
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        self.base_model = base_model
        self.model = model
        print("Feature extraction mode: base model frozen")
        return model

    def enable_fine_tuning(self, num_layers: int = 4, learning_rate: float = 1e-5):
        """
        Unfreeze the last `num_layers` of VGG16 on the EXISTING model and
        recompile with a lower learning rate. Keeps the trained head.
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        self.base_model.trainable = True
        for layer in self.base_model.layers[:-num_layers]:
            layer.trainable = False

        n_trainable = len([l for l in self.base_model.layers if l.trainable])
        print(f"Fine-tuning mode: {n_trainable} base layers trainable")

        # Recompile is REQUIRED after changing trainable flags
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

    # ------------------------------------------------------------------
    def get_callbacks(self, stage: str = 'stage1', patience: int = 8):
        os.makedirs('data/models', exist_ok=True)
        return [
            EarlyStopping(monitor='val_loss', patience=patience,
                          restore_best_weights=True, verbose=1),
            ModelCheckpoint(filepath=f'data/models/best_model_{stage}.h5',
                            monitor='val_accuracy', save_best_only=True,
                            verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,
                              min_lr=1e-7, verbose=1)
        ]

    @staticmethod
    def compute_class_weights(train_generator):
        """Balanced class weights from the training generator labels."""
        classes = train_generator.classes
        counts = np.bincount(classes)
        total = len(classes)
        n = len(counts)
        return {i: total / (n * c) for i, c in enumerate(counts)}

    def train(self, train_generator, val_generator, epochs: int = 20,
              stage: str = 'stage1', class_weight=None, patience: int = 8):
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        print(f"\n{'=' * 60}\nStarting {stage.upper()} Training\n{'=' * 60}\n")

        history = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs,
            callbacks=self.get_callbacks(stage, patience),
            class_weight=class_weight,
            verbose=1
        )

        # Merge into overall history (so plots show both stages)
        for key, values in history.history.items():
            self.history.setdefault(key, []).extend(values)
        return history

    # ------------------------------------------------------------------
    def save_model(self, filepath='data/models/soil_classifier_vgg16.h5'):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"\n✓ Model saved to {filepath}")

    def save_training_history(self, filepath='data/models/training_history.json'):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        history_dict = {k: [float(v) for v in vals]
                        for k, vals in self.history.items()}
        with open(filepath, 'w') as f:
            json.dump(history_dict, f, indent=4)
        print(f"✓ Training history saved to {filepath}")

    def plot_training_history(self, save_dir='data/models', stage1_epochs=None):
        os.makedirs(save_dir, exist_ok=True)
        plt.figure(figsize=(12, 5))

        for i, (train_key, val_key, title) in enumerate([
            ('accuracy', 'val_accuracy', 'Model Accuracy'),
            ('loss', 'val_loss', 'Model Loss'),
        ], start=1):
            plt.subplot(1, 2, i)
            plt.plot(self.history[train_key], label=f'Training {train_key}')
            plt.plot(self.history[val_key], label=f'Validation {train_key}')
            if stage1_epochs:
                plt.axvline(stage1_epochs - 1, color='gray', linestyle='--',
                            label='Fine-tuning starts')
            plt.title(title)
            plt.xlabel('Epoch')
            plt.legend()
            plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_history.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Training plots saved to {save_dir}/training_history.png")


# ----------------------------------------------------------------------
def check_prediction_distribution(model, generator, class_names):
    """Print how many images are predicted as each class.
    If one class gets (almost) everything, the model has collapsed."""
    generator.reset()
    preds = model.predict(generator, verbose=0)
    pred_classes = np.argmax(preds, axis=1)
    counts = np.bincount(pred_classes, minlength=len(class_names))
    print("\nPrediction distribution on validation set:")
    for name, c in zip(class_names, counts):
        print(f"  {name}: {c}")
    if counts.max() / counts.sum() > 0.8:
        print("⚠️  Model predicts one class for most images - something is "
              "wrong (check preprocessing / class balance).")


def two_stage_training(data_dir: str = 'data/raw'):
    print("\n" + "=" * 60)
    print("INDIAN SOIL CLASSIFICATION - VGG16 TRAINING")
    print("=" * 60 + "\n")

    preprocessor = SoilDataPreprocessor(
        data_dir=data_dir,
        img_size=224,
        batch_size=32,
        validation_split=0.15,
        test_split=0.15
    )

    info = preprocessor.get_dataset_info()
    print("Dataset Information:")
    print(f"  Total Images: {info['total_images']}")
    print(f"  Classes: {', '.join(info['classes'])}")
    print("\nClass Distribution:")
    for class_name, count in info['class_counts'].items():
        print(f"  {class_name}: {count} images")

    if info['total_images'] == 0:
        print(f"\n❌ Error: No images found in {data_dir}")
        return

    print("\nLoading data generators...")
    train_gen, val_gen, test_gen = preprocessor.load_data()
    print(f"  Training samples: {train_gen.samples}")
    print(f"  Validation samples: {val_gen.samples}")

    # Save class order so the app uses the SAME label mapping
    os.makedirs('data/models', exist_ok=True)
    with open('data/models/class_indices.json', 'w') as f:
        json.dump(train_gen.class_indices, f, indent=4)
    print(f"  Class indices: {train_gen.class_indices}")

    class_weight = SoilClassifierVGG16.compute_class_weights(train_gen)
    print(f"  Class weights: {class_weight}")

    classifier = SoilClassifierVGG16(
        num_classes=len(info['classes']), img_size=224, learning_rate=1e-4
    )

    # ---------------- STAGE 1: frozen base ----------------
    print("\n" + "=" * 60)
    print("STAGE 1: Feature Extraction (Frozen Base)")
    print("=" * 60)

    classifier.build_model()
    classifier.model.summary()

    h1 = classifier.train(train_gen, val_gen, epochs=20, stage='stage1',
                          class_weight=class_weight, patience=8)
    stage1_epochs = len(h1.history['loss'])

    # ---------------- STAGE 2: fine-tune SAME model ----------------
    print("\n" + "=" * 60)
    print("STAGE 2: Fine-Tuning (Last 4 Layers Unfrozen)")
    print("=" * 60)

    classifier.enable_fine_tuning(num_layers=4, learning_rate=1e-5)  # no rebuild!

    h2 = classifier.train(train_gen, val_gen, epochs=10, stage='stage2',
                          class_weight=class_weight, patience=5)

    # ---------------- Save + report ----------------
    classifier.save_model('data/models/soil_classifier_vgg16.h5')
    classifier.save_training_history('data/models/final_training_history.json')
    classifier.plot_training_history('data/models', stage1_epochs=stage1_epochs)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    final_train_acc = h2.history['accuracy'][-1]
    final_val_acc = h2.history['val_accuracy'][-1]
    gap = abs(final_train_acc - final_val_acc)

    print(f"\n  Training Accuracy:   {final_train_acc:.2%}")
    print(f"  Validation Accuracy: {final_val_acc:.2%}")
    print(f"  Accuracy Gap:        {gap:.2%}")
    print("\n⚠️  Large gap suggests overfitting" if gap > 0.10
          else "\n✓ Model shows good generalization")

    check_prediction_distribution(classifier.model, val_gen, info['classes'])


if __name__ == "__main__":
    two_stage_training()
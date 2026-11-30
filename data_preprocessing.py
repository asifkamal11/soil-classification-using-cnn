"""
Data Preprocessing Module for Indian Soil Classification

Fixes vs. the previous version:
- Uses VGG16 preprocess_input instead of rescale=1./255 (VGG16 was pretrained
  with this preprocessing; /255 badly hurts transfer learning)
- Real, stratified 3-way split (train / validation / test). Before, the
  validation and test generators were the same data.
- Validation/test generators never shuffle (needed for correct metrics)
- Augmentation only on the training generator
- preprocess_image() for single images matches training
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Tuple, Dict

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import preprocess_input

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg')


class SoilDataPreprocessor:
    """Handles all data preprocessing for soil classification."""

    def __init__(
        self,
        data_dir: str,
        img_size: int = 224,
        batch_size: int = 32,
        validation_split: float = 0.15,
        test_split: float = 0.15,
        seed: int = 42
    ):
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.test_split = test_split
        self.seed = seed

        # Class order (index 0..3). Generators below use exactly this order.
        self.classes = ['black_soil', 'alluvial_soil', 'laterite_soil', 'other_soil']

    # ------------------------------------------------------------------
    def create_train_augmentor(self) -> ImageDataGenerator:
        """Augmentation for the training set only."""
        return ImageDataGenerator(
            preprocessing_function=preprocess_input,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )

    def create_val_test_augmentor(self) -> ImageDataGenerator:
        """No augmentation, only VGG16 preprocessing."""
        return ImageDataGenerator(preprocessing_function=preprocess_input)

    # ------------------------------------------------------------------
    def _build_dataframe(self) -> pd.DataFrame:
        """List every image with its class label."""
        rows = []
        for class_name in self.classes:
            class_path = os.path.join(self.data_dir, class_name)
            if not os.path.isdir(class_path):
                continue
            for fname in sorted(os.listdir(class_path)):
                if fname.lower().endswith(IMAGE_EXTENSIONS):
                    rows.append({
                        'filepath': os.path.join(class_path, fname),
                        'label': class_name
                    })
        return pd.DataFrame(rows)

    def split_dataframe(self):
        """Stratified train / validation / test split (keeps class ratios)."""
        df = self._build_dataframe()
        if df.empty:
            raise ValueError(f"No images found in {self.data_dir}")

        holdout = self.validation_split + self.test_split
        train_df, temp_df = train_test_split(
            df, test_size=holdout, stratify=df['label'],
            random_state=self.seed
        )
        test_fraction_of_temp = self.test_split / holdout
        val_df, test_df = train_test_split(
            temp_df, test_size=test_fraction_of_temp,
            stratify=temp_df['label'], random_state=self.seed
        )
        return train_df, val_df, test_df

    def _flow(self, datagen, df, shuffle):
        return datagen.flow_from_dataframe(
            dataframe=df,
            x_col='filepath',
            y_col='label',
            target_size=(self.img_size, self.img_size),
            batch_size=self.batch_size,
            class_mode='categorical',
            classes=self.classes,
            shuffle=shuffle,
            seed=self.seed
        )

    def load_data(self) -> Tuple:
        """
        Returns (train_generator, val_generator, test_generator).
        Validation and test are different images and are never shuffled.
        """
        train_df, val_df, test_df = self.split_dataframe()

        train_gen = self._flow(self.create_train_augmentor(), train_df, shuffle=True)
        val_gen = self._flow(self.create_val_test_augmentor(), val_df, shuffle=False)
        test_gen = self._flow(self.create_val_test_augmentor(), test_df, shuffle=False)

        print(f"Split sizes -> train: {len(train_df)}, "
              f"val: {len(val_df)}, test: {len(test_df)}")
        print(f"Class indices: {train_gen.class_indices}")

        return train_gen, val_gen, test_gen

    # ------------------------------------------------------------------
    def get_dataset_info(self) -> Dict:
        info = {
            'classes': self.classes,
            'num_classes': len(self.classes),
            'image_size': self.img_size,
            'batch_size': self.batch_size,
            'validation_split': self.validation_split,
            'test_split': self.test_split
        }

        class_counts = {}
        for class_name in self.classes:
            class_path = os.path.join(self.data_dir, class_name)
            if os.path.exists(class_path):
                class_counts[class_name] = len([
                    f for f in os.listdir(class_path)
                    if f.lower().endswith(IMAGE_EXTENSIONS)
                ])
            else:
                class_counts[class_name] = 0

        info['class_counts'] = class_counts
        info['total_images'] = sum(class_counts.values())
        return info

    def preprocess_image(self, img_path: str) -> np.ndarray:
        """Preprocess a single image exactly like training."""
        from tensorflow.keras.preprocessing import image

        img = image.load_img(img_path, target_size=(self.img_size, self.img_size))
        img_array = image.img_to_array(img)
        img_array = preprocess_input(img_array)
        return np.expand_dims(img_array, axis=0)

    def save_preprocessing_config(self, output_path: str):
        config = {
            'img_size': self.img_size,
            'batch_size': self.batch_size,
            'validation_split': self.validation_split,
            'test_split': self.test_split,
            'classes': self.classes,
            'preprocessing': 'tensorflow.keras.applications.vgg16.preprocess_input'
        }
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=4)
        print(f"Preprocessing config saved to {output_path}")


def verify_dataset_structure(data_dir: str, required_classes: list) -> bool:
    if not os.path.exists(data_dir):
        print(f"Error: Dataset directory {data_dir} does not exist!")
        return False

    missing = [c for c in required_classes
               if not os.path.exists(os.path.join(data_dir, c))]
    if missing:
        print(f"Error: Missing class folders: {missing}")
        print("Expected structure:")
        print(f"{data_dir}/")
        for cls in required_classes:
            print(f"  ├── {cls}/")
        return False
    return True


if __name__ == "__main__":
    data_dir = "data/raw"
    print("=== Soil Data Preprocessor Test ===\n")

    required_classes = ['black_soil', 'alluvial_soil', 'laterite_soil', 'other_soil']
    if not verify_dataset_structure(data_dir, required_classes):
        print("\nPlease organize your dataset according to the required structure.")
        raise SystemExit(1)

    preprocessor = SoilDataPreprocessor(data_dir=data_dir)
    info = preprocessor.get_dataset_info()

    print("Dataset Information:")
    print(f"  Total Images: {info['total_images']}")
    print(f"  Classes: {', '.join(info['classes'])}")
    print("\nClass Distribution:")
    for class_name, count in info['class_counts'].items():
        print(f"  {class_name}: {count} images")

    train_gen, val_gen, test_gen = preprocessor.load_data()
    preprocessor.save_preprocessing_config("data/processed/preprocessing_config.json")
    print("\n✓ Data preprocessing module ready!")
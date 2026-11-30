"""
Project Setup Verification Script
Checks if all required files and directories are in place
"""

import os
import sys

def check_file(filepath, description):
    """Check if a file exists."""
    exists = os.path.exists(filepath)
    status = "[OK]" if exists else "[MISSING]"
    print(f"{status} {description}: {filepath}")
    return exists

def check_directory(dirpath, description):
    """Check if a directory exists."""
    exists = os.path.isdir(dirpath)
    status = "[OK]" if exists else "[MISSING]"
    print(f"{status} {description}: {dirpath}")
    return exists

def main():
    print("="*60)
    print("Indian Soil Classification Project - Setup Verification")
    print("="*60)
    print()
    
    all_good = True
    
    # Check core application files
    print("Core Application Files:")
    all_good &= check_file("app.py", "Streamlit Web App")
    all_good &= check_file("requirements.txt", "Dependencies")
    all_good &= check_file("README.md", "Documentation")
    all_good &= check_file("QUICKSTART.md", "Setup Guide")
    all_good &= check_file(".env.example", "Environment Template")
    print()
    
    # Check source files
    print("Source Code Modules:")
    all_good &= check_file("src/data_preprocessing.py", "Data Preprocessing")
    all_good &= check_file("src/model_training.py", "Model Training")
    all_good &= check_file("src/model_evaluation.py", "Model Evaluation")
    all_good &= check_file("src/gemini_integration.py", "Gemini Integration")
    print()
    
    # Check directories
    print("Directory Structure:")
    all_good &= check_directory("data", "Data Directory")
    all_good &= check_directory("data/raw", "Raw Data Directory")
    all_good &= check_directory("data/processed", "Processed Data Directory")
    all_good &= check_directory("data/models", "Models Directory")
    all_good &= check_directory("src", "Source Directory")
    print()
    
    # Check dataset structure
    print("Dataset Structure (Required for Training):")
    dataset_ready = True
    dataset_ready &= check_directory("data/raw/black_soil", "Black Soil Images")
    dataset_ready &= check_directory("data/raw/alluvial_soil", "Alluvial Soil Images")
    dataset_ready &= check_directory("data/raw/laterite_soil", "Laterite Soil Images")
    dataset_ready &= check_directory("data/raw/other_soil", "Other Soil Images")
    print()
    
    if not dataset_ready:
        print("WARNING: Dataset folders not found. You need to:")
        print("   1. Download soil images from Kaggle")
        print("   2. Organize them into the required folder structure")
        print("   3. See QUICKSTART.md for detailed instructions")
        print()
    
    # Check if model exists
    print("Trained Model:")
    model_exists = check_file("data/models/soil_classifier_vgg16.h5", "Trained VGG16 Model")
    print()
    
    if not model_exists:
        print("INFO: Model not found (expected - you haven't trained yet)")
        print("      Run: python src/model_training.py")
        print()
    
    # Final summary
    print("="*60)
    print("Setup Summary:")
    print("="*60)
    
    if all_good:
        print("[OK] All core files are present!")
        print()
        if dataset_ready and model_exists:
            print("SUCCESS: Project is FULLY READY!")
            print("         Run: streamlit run app.py")
        elif dataset_ready:
            print("NEXT STEP: Train the model")
            print("           Run: python src/model_training.py")
        else:
            print("NEXT STEP: Prepare dataset")
            print("           See QUICKSTART.md for instructions")
    else:
        print("[ERROR] Some files are missing!")
        print("        Please ensure all files are properly created")
    
    print()
    print("For detailed setup instructions, see QUICKSTART.md")
    print("="*60)

if __name__ == "__main__":
    main()

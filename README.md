# Cat vs Dog Image Classification

A binary image classification project built with TensorFlow and Keras that uses a Convolutional Neural Network (CNN) to distinguish between cats and dogs.

## Overview

This project trains a CNN from scratch on the Kaggle "Cat and Dog" dataset. The model takes a 256x256 RGB image as input and outputs a probability score: values below 0.5 are classified as Cat, and values of 0.5 or above are classified as Dog.

## Dataset

The dataset is sourced from Kaggle:

- **Dataset**: [tongpython/cat-and-dog](https://www.kaggle.com/datasets/tongpython/cat-and-dog)
- **Structure**: Two splits — `training_set/training_set` and `test_set/test_set`
- **Labels**: Inferred from directory names (integer encoding)

Download using the Kaggle CLI:

```bash
kaggle datasets download -d tongpython/cat-and-dog
unzip -q cat-and-dog.zip -d data/
```

## Project Structure

```
.
├── Cat_Vs_Dogs_Classification.ipynb   # Main notebook
├── best_model.keras                   # Saved best model checkpoint
├── cat.jpg                            # Sample cat image for inference
└── dog.jpg                            # Sample dog image for inference
```

## Model Architecture

The model is a Sequential CNN with three convolutional blocks followed by fully connected layers.

| Layer | Details |
|---|---|
| Conv2D | 32 filters, 3x3 kernel, ReLU |
| BatchNormalization | - |
| MaxPooling2D | 2x2 pool, stride 2 |
| Conv2D | 64 filters, 3x3 kernel, ReLU |
| BatchNormalization | - |
| MaxPooling2D | 2x2 pool, stride 2 |
| Conv2D | 128 filters, 3x3 kernel, ReLU |
| BatchNormalization | - |
| MaxPooling2D | 2x2 pool, stride 2 |
| Flatten | - |
| Dense | 128 units, ReLU |
| Dropout | 0.1 |
| Dense | 64 units, ReLU |
| Dropout | 0.1 |
| Dense (Output) | 1 unit, Sigmoid |

**Input shape**: (256, 256, 3)  
**Output**: Single sigmoid unit (binary classification)

## Training Configuration

- **Optimizer**: Adam
- **Loss**: Binary Crossentropy
- **Metric**: Accuracy
- **Epochs**: Up to 20
- **Batch size**: 32
- **Early Stopping**: Monitors `val_loss`, patience of 5, restores best weights
- **Model Checkpoint**: Saves best model to `best_model.keras` based on `val_accuracy`

## Data Pipeline

Images are loaded and preprocessed using the Keras data utilities:

- Resized to 256x256
- Pixel values normalized to [0, 1]
- Training set: cached, shuffled (buffer size 1000), and prefetched
- Validation set: cached and prefetched

Prefetching uses `tf.data.AUTOTUNE` for optimal performance.

## Requirements

```
tensorflow
keras
opencv-python (cv2)
matplotlib
```

Install dependencies:

```bash
pip install tensorflow opencv-python matplotlib
```

## Running the Notebook

1. Download the dataset from Kaggle (requires a Kaggle account and API token).
2. Open `Cat_Vs_Dogs_Classification.ipynb` in Jupyter or Google Colab.
3. Update any hardcoded `/content/` paths to match your local directory structure.
4. Run all cells sequentially to train the model and evaluate on sample images.

## Inference

After training, the model can classify a single image as follows:

```python
import cv2
import numpy as np

img = cv2.imread('your_image.jpg')
img = cv2.resize(img, (256, 256))
img = img / 255.0
img_input = img.reshape((1, 256, 256, 3))

prediction = model.predict(img_input)[0][0]
label = "Dog" if prediction >= 0.5 else "Cat"
print(f"Prediction: {label}")
```

## Results

Training progress is visualised using Matplotlib with two plots:

- Accuracy over epochs (training vs. validation)
- Loss over epochs (training vs. validation)

The best-performing model weights are automatically saved to `best_model.keras` during training.

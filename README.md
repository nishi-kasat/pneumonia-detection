# Pneumonia Detection from Chest X-Ray Images using CNN

## Technical Overview
An end-to-end, notebook-based image classification project that trains a Convolutional Neural Network (CNN) with TensorFlow/Keras to classify chest X-ray images as **Normal** or **Pneumonia**. The notebook covers Kaggle dataset acquisition, image preprocessing and augmentation, CNN model definition and training, accuracy/loss visualization, model persistence, and single-image inference.

## Problem Statement
Pneumonia is a serious respiratory disease that requires timely diagnosis, and manual interpretation of chest X-rays is time-consuming and depends on expert radiologists. This project explores automating pneumonia detection from chest X-ray images using a CNN as a binary classifier (Normal vs. Pneumonia).

## Proposed Solution
A custom CNN is built with Keras' `Sequential` API for binary image classification:

- `Conv2D(32, 3x3, relu)` → `MaxPooling2D(2x2)`
- `Conv2D(64, 3x3, relu)` → `MaxPooling2D(2x2)`
- `Conv2D(128, 3x3, relu)` → `MaxPooling2D(2x2)`
- `Flatten()`
- `Dense(128, relu)` → `Dropout(0.5)`
- `Dense(1, sigmoid)` (binary output)

The model is compiled with the Adam optimizer, binary cross-entropy loss, and accuracy as the tracked metric, and takes `224x224x3` images as input.

## Key Features
- Programmatic dataset download from Kaggle via the Kaggle API
- Image augmentation during training (rescaling, zoom, shear, horizontal flip) using `ImageDataGenerator`
- A from-scratch CNN architecture (no transfer learning) for binary classification
- Training/validation accuracy and loss curves plotted with Matplotlib
- Model persistence to an `.h5` file
- Single-image inference example that loads a test image and prints a Normal/Pneumonia prediction

## Technology Stack
- Python
- TensorFlow / Keras (`Sequential`, `Conv2D`, `MaxPooling2D`, `Flatten`, `Dense`, `Dropout`, `ImageDataGenerator`)
- NumPy
- Matplotlib
- Scikit-learn (listed in `requirements.txt`; not used directly in the current notebook)
- Kaggle API (dataset download)
- Google Colab (the notebook uses `google.colab.files.upload()` for credential upload)

## Methodology

### Dataset
- Source: Kaggle dataset `paultimothymooney/chest-xray-pneumonia` ("Chest X-Ray Images (Pneumonia)")
- Classes: `NORMAL`, `PNEUMONIA`
- Image type: chest X-ray images
- Loaded from `train`/`test` directories via `ImageDataGenerator.flow_from_directory`, which reported **5,216 training images** and **624 test/validation images** belonging to 2 classes

### Data Preprocessing & Augmentation
- All images rescaled to `[0, 1]` (`rescale=1./255`)
- Training images resized to `224x224`
- Training-time augmentation: zoom (`zoom_range=0.2`), shear (`shear_range=0.2`), and horizontal flip
- Test data only rescaled (no augmentation)
- Batch size: 32

### Model Architecture & Training
- 3-block CNN (Conv2D + MaxPooling2D) feeding into a dense classifier head with dropout, described under Proposed Solution above
- Loss: binary cross-entropy; Optimizer: Adam; Metric: accuracy
- Configured for 10 epochs (`EPOCHS = 10`) with the Kaggle test split used as validation data during `model.fit`
- Trained model intended to be saved as `pneumonia_cnn_model.h5`

## Installation

```bash
git clone https://github.com/nishi-kasat/pneumonia-detection-cnn.git
cd pneumonia-detection-cnn
pip install -r requirements.txt
```

### Kaggle API setup
The dataset is downloaded programmatically via the Kaggle API, so you need a Kaggle account and API token:

1. Create an API token from your Kaggle account settings (downloads a `kaggle.json` file).
2. Place it where the Kaggle CLI expects it:
   ```bash
   mkdir -p ~/.kaggle
   cp kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```
3. Download and unzip the dataset:
   ```bash
   kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
   unzip chest-xray-pneumonia.zip
   ```

**Security note:** never commit your `kaggle.json` credentials or paste its contents into a notebook cell that gets saved/committed — keep it local and out of version control.

## Usage
1. Open `Pneumonia_Detection_using_CNN.ipynb` (originally written for Google Colab).
2. Provide your Kaggle API credentials and download the dataset as described above.
3. Update `TRAIN_DIR` / `TEST_DIR` to point at your local `chest_xray/train` and `chest_xray/test` folders if running outside Colab.
4. Run the cells sequentially to build the data generators, define and compile the CNN, and start training with `model.fit`.
5. After training, the notebook plots accuracy/loss curves, saves the model to `pneumonia_cnn_model.h5`, and runs a single-image prediction example.

> Training time depends on available GPU resources; the notebook as committed runs on CPU/GPU in Colab.

## Model Evaluation and Results
Evaluation results pending. The committed notebook's training run was not completed — the execution log shows only a partial first epoch (batch 58/163 of epoch 1) before the recorded output stops, with no final training/validation accuracy, loss, confusion matrix, precision, recall, or F1-score captured anywhere in the notebook. The model summary shows a total of 11,169,089 trainable parameters. No saved metrics, logs, or `.h5` model file are included in the repository.

## Limitations
- No completed training run or evaluation metrics are currently checked into the repository, so classification performance is unverified.
- The CNN is trained from scratch rather than using a pretrained backbone (e.g., transfer learning), which may limit achievable accuracy on a dataset of this size.
- The dataset's known class imbalance (more Pneumonia than Normal images) is not explicitly addressed (e.g., no class weighting).
- The notebook is written for Google Colab (`google.colab.files.upload()`, hardcoded `/content/...` paths) and needs adaptation to run in a plain local/Jupyter environment.
- Only a single hold-out split (Kaggle's provided train/test folders) is used; there is no cross-validation.

## Future Scope
- Complete a full training run and record real accuracy, precision, recall, F1-score, and a confusion matrix.
- Experiment with transfer learning (e.g., VGG16, ResNet, EfficientNet) to compare against the from-scratch CNN.
- Add class weighting or resampling to address dataset class imbalance.
- Parameterize dataset paths and remove Colab-specific code so the notebook runs in any environment.
- Add a validation split separate from the test set, and track training with callbacks (early stopping, checkpointing).
- Package inference into a reusable script or simple web demo.

# Cats vs Dogs Image Classification (PyTorch + VGG16)

This project implements a **binary image classifier** that distinguishes between **cats** and **dogs** using **PyTorch** and a **VGG16-based Convolutional Neural Network (CNN)**.

The main development is done inside the Jupyter notebook:

> `cnn-vgg16-pytorch_cats-and-dogs.ipynb`

The notebook walks through data loading, model setup (VGG16 transfer learning), training, evaluation, and visualization of predictions (including side-by-side images with true vs predicted labels).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Setup & Installation](#setup--installation)
- [Running the Notebook](#running-the-notebook)
- [Training & Evaluation](#training--evaluation)
- [Inference / Testing on New Images](#inference--testing-on-new-images)
- [Troubleshooting](#troubleshooting)
- [Future Improvements](#future-improvements)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Project Overview

The aim of this project is to:

- Build a **CNN classifier** (based on **VGG16**) to distinguish cats from dogs.
- Demonstrate **transfer learning** in PyTorch.
- Show how to:
  - Prepare an image dataset using `torchvision.datasets.ImageFolder`.
  - Train and validate a model with GPU acceleration (if available).
  - Evaluate performance on a **held-out test set**.
  - Visualize **side-by-side predictions**: test images with *true* and *predicted* labels.

This project is suitable as:

- A **teaching example** for introductory deep learning / computer vision.
- A **template** for other binary image classification projects.

---

## Features

- ✅ Uses **VGG16** pretrained on ImageNet (transfer learning).
- ✅ Custom classifier head for **binary classification** (cat vs dog).
- ✅ Training loop with:
  - Loss and accuracy tracking.
  - GPU support (`cuda` if available).
- ✅ Separate **train / validation / test** splits.
- ✅ Inference on the **test dataset** with:
  - Overall test accuracy.
  - **Image grid showing predicted vs true labels**.
- ✅ Ready to extend with additional metrics (confusion matrix, F1 score, etc.).

---

## Project Structure

Typical structure (you can adapt this to your own repo):

```text
.
├── data/
│   ├── train/
│   │   ├── cats/
│   │   └── dogs/
│   ├── val/
│   │   ├── cats/
│   │   └── dogs/
│   └── test/
│       ├── cats/
│       └── dogs/
├── cnn-vgg16-pytorch_cats-and-dogs.ipynb
├── README.md
└── requirements.txt   (optional)
```

> Note: Folder names don’t have to be exactly like above, but the notebook assumes a **train / val / test** split and **class subfolders** (`cats`, `dogs`) when using `ImageFolder`.

---

## Dataset

Kaggle’s (**Dogs vs Cats** dataset)[https://www.kaggle.com/datasets/samuelcortinhas/cats-and-dogs-image-classification]

or you can use another **cats vs dogs** dataset, for example, Microsoft’s **Cats and Dogs** dataset from the old Kaggle challenge.

### Expected Folder Structure

For `torchvision.datasets.ImageFolder`, the minimum structure is:

```text
data/
  train/
    cats/
      cat001.jpg
      ...
    dogs/
      dog001.jpg
      ...
  val/
    cats/
    dogs/
  test/
    cats/
    dogs/
```

In the notebook, you’ll typically set something like:

```python
data_dir = "data"  # or your own path
```

and then define:

- `train_dataset`
- `val_dataset`
- `test_dataset`

using `ImageFolder`.

---

## Requirements

You’ll need:

- **Python** 3.8+ (3.12 recommended)
- **PyTorch** and **torchvision**
- **Jupyter Notebook**
- Common Python packages:
  - `numpy`
  - `matplotlib`
  - `Pillow` (optional, for progress bars)

Example `pip` install:

```bash
pip install numpy matplotlib pandas torch torchvision
```

(Adjust the PyTorch install command according to your OS and CUDA version.)

---

## Setup & Installation

1. **Clone / copy the project**

   ```bash
   git clone <your-repo-url>.git
   cd <your-repo-name>
   ```

2. **(Optional) Create and activate a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   # or
   venv\Scriptsctivate      # Windows
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Place your dataset**

   Put your images under `data/train`, `data/val`, `data/test` as described above, or update the path in the notebook accordingly.

---

## Running the Notebook

1. Start Jupyter:

   ```bash
   jupyter notebook
   ```

2. Open:

   ```text
   cnn-vgg16-pytorch_cats-and-dogs.ipynb
   ```

3. Run the cells in order:

   - **Imports & configuration** (device, hyperparameters, transforms).
   - **Dataset & DataLoader setup** (`train_loader`, `val_loader`, `test_loader`).
   - **Model definition** (VGG16 + custom classifier).
   - **Training loop**.
   - **Evaluation & visualization**.

---

## Training & Evaluation

### Training

The notebook:

- Loads **VGG16** (usually with `pretrained=True`).
- Freezes or unfreezes layers as needed (depending on your settings).
- Replaces the final classifier with a **binary output layer**.
- Uses a loss function like:
  - `nn.BCEWithLogitsLoss` (with a single output) or
  - `nn.CrossEntropyLoss` (with 2 outputs).

During training, it typically prints:

- Training loss per batch or per epoch.
- Validation loss and accuracy per epoch.

### Test / Inference

At the end, the notebook runs inference on the **test dataset**, computing:

- **Test accuracy**: e.g. `Test Accuracy: 95.42%`

It also plots a **row of test images** with **true vs predicted labels** above each image, e.g.:

> `T: cat`  
> `P: dog`

This is useful for visually checking which images are being misclassified.

---

## Inference / Testing on New Images

To use the trained model on your own images (e.g., one cat or dog photo):

1. Ensure the model is in **evaluation mode**:

   ```python
   model.eval()
   ```

2. Load and preprocess the image (same transforms as training: resize, center/resize crop, tensor, normalize).

3. Run a forward pass and apply the classification threshold or `argmax` (depending on whether you used BCE or CrossEntropy).

4. Map the predicted index (0/1) to the class name (`cat` / `dog`) using:

   ```python
   class_names = test_dataset.classes  # e.g. ["cats", "dogs"]
   ```

You can add a helper function in the notebook like `predict_image(path_to_image)` to streamline this.

---

## Troubleshooting

- **CUDA not available / GPU issues**

  - Check `torch.cuda.is_available()`.
  - If `False`, the notebook will run on CPU (slower, but still works).

- **Dataset path errors**

  - Make sure your `data_dir` matches the actual folder path.
  - Ensure subfolders are correctly named and not empty (`cats`, `dogs`).

- **Image size / transform issues**

  - VGG16 expects input size ~224x224.
  - Ensure your `transforms` include `Resize` (or `RandomResizedCrop`) and `ToTensor()`, and normalization compatible with ImageNet.

---

## Future Improvements

Some ideas to extend this project:

- Add **confusion matrix**, **precision/recall/F1** metrics.
- Implement **data augmentation** (random flips, rotations, color jitter).
- Try other architectures: **ResNet**, **EfficientNet**, **MobileNet**, etc.
- Turn the notebook into a **Python script** or **web app** (e.g. using Gradio or Streamlit).
- Add **model checkpointing** and early stopping.

---

## Acknowledgements

- **PyTorch** and **torchvision** for the deep learning framework and pretrained VGG16.
- Datasets sourced from public cats vs dogs datasets (e.g., Kaggle / Microsoft Dogs vs Cats).
- This project may be used as a **teaching / learning resource** for introductory AI and computer vision.

---

## License

This project is provided for educational purposes.  
You may add your preferred open-source license here (e.g., MIT, Apache 2.0), depending on how you intend to share and use the code.

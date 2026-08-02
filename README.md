# ♻️ Waste Classification using YOLOv8

An image classification project that automatically sorts waste into categories (e.g., plastic, glass, metal, paper) using a YOLOv8 classification model, with an interactive Gradio demo for real-time predictions.

## 📋 Description

This project builds a deep learning pipeline to classify images of waste into their correct disposal category, helping automate waste sorting for recycling systems. It uses the **TrashBox** dataset, performs extensive exploratory data analysis (EDA) on the images, trains a **YOLOv8 classification model** (`yolov8n-cls.pt`) on the labeled waste categories, and exposes the trained model through a simple **Gradio** web interface for live image uploads and predictions.

The notebook was originally developed and run on **Google Colab**, using Google Drive for dataset and model storage.

## ✨ Features

- **Exploratory Data Analysis (EDA)** on the waste image dataset:
  - Class distribution bar chart and heatmap
  - Sample image grid per category
  - Image resolution / aspect ratio distribution
  - Pixel intensity and color channel histograms
  - File size and image format distribution
- **Data preprocessing & augmentation** using both `Keras ImageDataGenerator` and `torchvision.transforms` (resize, flip, rotation, normalization)
- **Model training** with Ultralytics **YOLOv8** classification head (`yolov8n-cls.pt`), configurable epochs, batch size, image size, optimizer, and learning rate
- **Model evaluation** reporting Top-1 and Top-5 accuracy on a held-out test set
- **Interactive web demo** built with **Gradio**, allowing users to upload a waste image and get top-3 predicted categories with confidence scores

## 🗂️ Project Structure

```
Waste_Classification/
├── Waste_Classification_.ipynb        # Main Colab notebook (EDA, training, evaluation, demo)
├── waste_classification_-_Copy.py     # Script export of the notebook
├── yolov8n.pt                         # Pretrained YOLOv8 nano base weights
├── waste_data.yaml                    # Auto-generated dataset config (train/val paths, class names)
└── README.md
```

> **Note:** The trained classification weights are saved to `runs/classify/waste_classifier/weights/best.pt` after training and are not included in this repo — you'll need to train the model or supply your own weights.

## 🧠 Dataset

This project uses the **TrashBox** dataset (`TrashBox_testandvalid_set`), organized into `train`, `val`, and `test` folders, each containing subfolders per waste category (e.g., `plastic`, `glass`, `metal`, `paper`, `cardboard`, `trash`). The dataset is expected to live in Google Drive at:

```
/content/drive/MyDrive/TrashBox_testandvalid_set/
├── train/
│   ├── plastic/
│   ├── glass/
│   └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

## 🛠️ Tech Stack

- **Python 3**
- **[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)** — classification model training & inference
- **PyTorch** & **torchvision** — data loading, transforms, tensor operations
- **TensorFlow / Keras** — alternative data augmentation pipeline (`ImageDataGenerator`)
- **Gradio** — interactive web demo interface
- **OpenCV (`cv2`)** & **Pillow (`PIL`)** — image processing
- **Matplotlib** & **Seaborn** — data visualization/EDA
- **Pandas / NumPy** — data handling
- **Google Colab & Google Drive** — development and storage environment

## 🚀 Installation

### Prerequisites
- Python 3.8+
- A GPU-enabled environment is recommended for training (the notebook uses `device='0'`)
- Google Colab account (if running the notebook as-is) or a local Jupyter environment with the dataset available locally

### Setup

1. **Clone or download** this repository.
2. **Install dependencies:**
   ```bash
   pip install ultralytics gradio torch torchvision tensorflow matplotlib seaborn pandas numpy opencv-python pillow pyyaml
   ```
3. **Prepare the dataset:** download/organize the TrashBox dataset into `train`/`val`/`test` folders as shown above, and update the `dataset_path` variable in the script/notebook to point to your local or Drive path.
4. If running on Colab, mount your Google Drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
   If running locally, remove/skip the Drive-mounting cells and adjust all `dataset_path` references accordingly.

## ▶️ Usage

### 1. Run the EDA
Execute the early cells/sections of `Waste_Classification_.ipynb` (or the `.py` script) to generate class distribution plots, sample image grids, resolution/aspect-ratio charts, and other dataset diagnostics.

### 2. Train the model
```python
from ultralytics import YOLO

model = YOLO('yolov8n-cls.pt')
results = model.train(
    data='/path/to/TrashBox_testandvalid_set',
    epochs=50,
    imgsz=224,
    batch=32,
    name='waste_classifier',
    optimizer='Adam',
    lr0=0.001,
    device='0'   # use 'cpu' if no GPU is available
)
```
Trained weights will be saved to `runs/classify/waste_classifier/weights/best.pt`.

### 3. Evaluate the model
```python
metrics = model.val(data='waste_data.yaml')
print(f"Accuracy: {metrics.top1:.2f}%")
print(f"Top-5 Accuracy: {metrics.top5:.2f}%")
```

### 4. Launch the interactive demo
```python
import gradio as gr
from ultralytics import YOLO
from PIL import Image

model = YOLO('runs/classify/waste_classifier/weights/best.pt')

def classify_waste(image):
    img = Image.fromarray(image.astype('uint8'), 'RGB')
    results = model(img)
    probs = results[0].probs.data.tolist()
    return {model.names[i]: float(probs[i]) for i in range(len(model.names))}

interface = gr.Interface(
    fn=classify_waste,
    inputs=gr.Image(label="Upload Waste Image"),
    outputs=gr.Label(num_top_classes=3),
    title="Waste Classification"
)
interface.launch(share=True)
```
Upload an image of waste and the app will return the top predicted categories with confidence scores.

## 📈 Results

After training, the model reports **Top-1** and **Top-5 accuracy** on the validation/test set (values depend on your training run — see the training/evaluation output for your specific results).

## 📄 License
MIT
## 🙋 Author

Maintained by the project owner — HEMANTH

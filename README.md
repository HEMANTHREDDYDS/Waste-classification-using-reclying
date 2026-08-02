Waste Classification using YOLOv8
Exploratory Analysis, Model Training, and Interactive Deployment for Automated Waste Sorting

Executive Summary
Recycling and waste management systems depend on accurately sorting waste into the correct category, but manual sorting is slow, inconsistent, and labor-intensive — creating a need for an automated way to classify waste images at scale.

This project builds and evaluates a deep learning pipeline that classifies images of waste into their correct disposal category, using the TrashBox dataset and a YOLOv8 classification model, with the trained model deployed through an interactive web demo.

The analysis focuses on three core areas:

Dataset characteristics – understanding the composition, quality, and consistency of the waste image dataset
Model training – building an image classifier that can distinguish between waste categories
Real-world usability – deploying the trained model behind a simple interface for live image classification

Using Python, PyTorch, TensorFlow/Keras, and the Ultralytics YOLOv8 framework, the dataset was explored through visual and statistical analysis, the model was trained and evaluated on labeled waste images, and the result was deployed through a Gradio web interface.

Business Questions
This investigation focuses on answering several key analytical questions:

How many waste categories are present in the dataset, and how balanced are the classes?
How consistent are the images in terms of resolution, aspect ratio, file size, and format?
Can a YOLOv8 classification model reliably distinguish between waste categories?
What accuracy (Top-1 and Top-5) does the trained model achieve on the validation/test set?
Can the trained model be deployed in a way that allows real-time classification of a user-uploaded image?

Dataset
The project uses the TrashBox image dataset, organized into train, val, and test splits, each containing subfolders per waste category (e.g., plastic, glass, metal, paper, cardboard, trash):

TrashBox_testandvalid_set/train, /val, /test — labeled waste images grouped by category folder
Each image carries width, height, file size, and format attributes, in addition to its category label

These attributes allow analysis of class balance, image quality, and consistency across the dataset prior to training, as well as evaluation of classification performance after training.

Data Cleaning and Preparation
Before training the model, the raw image dataset was reviewed and profiled to ensure consistency and reliability. Proper data preparation is essential because unbalanced classes, inconsistent image formats, or corrupted files can distort training and degrade model accuracy.

Several inspection and preprocessing techniques were applied in Python.

Data Structure Validation
The dataset was first reviewed to understand its structure.

The train, val, and test subdirectories were listed to confirm each split was present.
Each class folder within train was checked, and the number of images per class was counted to build a class distribution profile.

This step confirmed the dataset was ready for further validation.

Class Balance Detection
To ensure no category was severely under- or over-represented, image counts were compared across all waste classes using a class distribution bar chart and heatmap.

This helped identify whether certain waste categories had far fewer training images than others, which could bias the classifier toward majority classes.

Image Quality and Consistency Checks
Image-level attributes were inspected across a sample of files per class.

Resolution (width × height) — profiled with a joint hex-density plot to check consistency across images
Aspect ratio (width / height) — profiled with a histogram to detect unusually cropped or distorted images
File size (KB) — profiled with a boxplot to flag unusually large or small files
File format — counted per extension to confirm the dataset used consistent, supported image types (.jpg, .png, etc.)

These checks improve confidence that the images fed into the model are structurally consistent.

Pixel and Color Distribution Validation
Sample images were further inspected at the pixel level.

Grayscale pixel intensity was plotted as a histogram to check for unusually dark, bright, or low-contrast images.
Color channel (B/G/R) histograms were plotted to confirm normal color distribution across sample images.

Prepared Dataset
After profiling and validation, the dataset was considered ready for augmentation and model training.

The prepared dataset was then used to:

train a YOLOv8 classification model on labeled waste images
validate model performance on a held-out validation/test set
deploy the trained model behind an interactive classification interface

Analytical Methodology
After profiling the data, the analysis followed a structured training and evaluation workflow.

Data Augmentation
Image augmentation was applied using both Keras ImageDataGenerator (rescaling, rotation, width/height shift, shear, zoom, horizontal flip) and torchvision.transforms (resize, random horizontal flip, random rotation, normalization), to increase training robustness.

Model Configuration
A YOLOv8 classification model (yolov8n-cls.pt) was configured with a dataset YAML file (waste_data.yaml) specifying the train/val paths, class names, and number of classes.

Model Training
The model was trained using the Ultralytics YOLO train() API, with epochs, image size, batch size, optimizer (Adam), and learning rate specified, using GPU acceleration where available.

Model Evaluation
The trained model was evaluated on the validation/test set, reporting Top-1 accuracy and Top-5 accuracy as the primary performance metrics.

Key Dataset and Model Insights
Class Distribution
The class distribution bar chart and heatmap reveal how many images exist per waste category in the training set, highlighting any classes that are under-represented relative to others — an important factor in interpreting model performance per class.

Image Resolution and Aspect Ratio
The resolution joint-plot and aspect ratio histogram show how consistent (or varied) the raw images are in size and shape before being resized to a uniform 224×224 input for the model.

File Size and Format Consistency
The file size boxplot and format distribution chart confirm whether the dataset is dominated by a single consistent format and size range, or contains a wider mix that may need additional standardization.

Pixel and Color Characteristics
The grayscale intensity histogram and color channel distribution give a sense of overall image brightness, contrast, and color balance across sample images from the dataset.

Model Accuracy
After training, the model reports Top-1 and Top-5 accuracy on the validation/test set, giving a direct measure of how reliably it distinguishes between waste categories (exact values depend on the specific training run).

Interactive Deployment
The trained model is deployed through a Gradio interface, allowing a user to upload a waste image and receive the top-3 predicted categories with confidence scores in real time.

Tools Used
Python, PyTorch, TensorFlow/Keras, Ultralytics YOLOv8, and Gradio

Key techniques demonstrated in this project include:

YOLOv8 classification model training and evaluation (yolov8n-cls.pt)
Image data augmentation (Keras ImageDataGenerator and torchvision.transforms)
Exploratory image analysis (class distribution, resolution, aspect ratio, file size, format, pixel/color histograms)
Dataset configuration via YAML (waste_data.yaml)
Interactive model deployment with Gradio

Analytical Limitations and Future Improvements
While the pipeline provides a working waste classification model, several limitations exist.

The analysis and training were run in a Google Colab environment with Google Drive-mounted data, which limits reproducibility outside that specific setup without path adjustments.
Class balance was profiled but not explicitly corrected (e.g., via oversampling or class weighting), which could bias performance toward majority classes.
The model's accuracy was evaluated using Top-1/Top-5 metrics only, without a full confusion matrix or per-class precision/recall breakdown to identify which categories are most often confused.

Future improvements could include:

adding class weighting or oversampling to address any class imbalance found during EDA
generating a confusion matrix and per-class precision/recall to identify weak categories
testing larger YOLOv8 variants (e.g., yolov8s-cls, yolov8m-cls) for improved accuracy
packaging the trained model and Gradio app for deployment outside of Colab (e.g., as a standalone web service)

Conclusion
The analysis demonstrates that a YOLOv8 classification model, trained on a well-profiled waste image dataset, can distinguish between waste categories and be deployed for real-time, user-facing classification.

Image quality and class distribution checks performed during EDA help explain and contextualize the model's Top-1/Top-5 accuracy, while the Gradio interface turns the trained model into a practical, interactive tool rather than a notebook-only result.

The findings highlight how structured EDA, augmentation, and evaluation can transform a raw labeled image dataset into a deployable waste classification system.

Author: HEMANTH
— Waste Classification using YOLOv8

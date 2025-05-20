Waste Classification System (YOLOv8 + Gradio)
Real-time waste detection for recycling using YOLOv8 object detection and Gradio interface. Classifies items into:
📄 Paper | 🥤 Plastic | 🥫 Metal | 🍏 Organic | 🫙 Glass | 🗑️ Trash

🚀 Features
YOLOv8-nano/small (lightweight & accurate)

Gradio UI (webcam/image upload)

Recycling tips for detected items

Mobile-friendly interface

⚡ Quick Start
bash
git clone https://github.com/yourusername/waste-classifier.git
cd waste-classifier
pip install -r requirements.txt
python app.py
Open http://localhost:7860 in browser.
Dataset LINK:https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2

📦 Files
├── model/           # YOLOv8 weights
├── app.py           # Gradio interface
├── requirements.txt # Dependencies
└── README.md
📚 Dataset
Custom-trained on TACO + augmented waste images.

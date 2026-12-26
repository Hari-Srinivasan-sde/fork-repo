# Plant Disease Detection

**Student name:** S Hari Srinivasan  
**Registration number:** 26BIT0138  
**Domain:** Technical — Machine Learning

## Project description (under 60 words)
A Streamlit image-classification app that analyzes an uploaded plant-leaf photo and displays the five most likely crop/disease categories using a pretrained MobileNetV2 model. It covers 38 PlantVillage classes, including several crops relevant to India, and highlights uncertain predictions. Results are educational screening estimates, not a confirmed diagnosis or treatment recommendation.

## Features
- Upload JPG, PNG, or WEBP leaf photos.
- Predict the top five crop/disease categories.
- Show the model's confidence scores.
- Flag low-confidence predictions for a clearer photo.
- Uses a pretrained model; no local training or dataset download is required.

## Tools and technologies
Python, Streamlit, Hugging Face Transformers, PyTorch, MobileNetV2, Pillow.

## Run locally
Python 3.10 or 3.11 is recommended. CPU inference is configured by default.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first launch downloads the pretrained model and processor from Hugging Face, so an internet connection is required. Later runs reuse the local model cache.

## Project structure
```text
plant-disease-detection/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Model and references
- Pretrained model: https://huggingface.co/Kathir56/plant-disease-tamilnadu
- Transformers documentation: https://huggingface.co/docs/transformers/index
- Streamlit documentation: https://docs.streamlit.io/
- PlantVillage dataset paper: Hughes & Salathé (2015): https://arxiv.org/abs/1511.08060

The model card describes a MobileNetV2 model fine-tuned on PlantVillage with 38 classes and lists an Apache-2.0 license. Its evaluation results are self-reported by the model publisher and are not a guarantee of performance on new field photographs.

## Responsible-use note
Image-based predictions can be incorrect due to lighting, camera quality, leaf age, background, crop variety, and differences between controlled dataset photos and field conditions. The classes do not cover every crop or disease. Confirm suspected disease with a local agricultural extension officer or plant-health specialist before taking action.

The pretrained model is downloaded automatically at first launch and is not committed to this repository.

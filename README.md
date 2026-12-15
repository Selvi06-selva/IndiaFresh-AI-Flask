# IndiaFresh AI

A simple web application that performs real-time image inference using the custom PyTorch CNN trained from scratch for the DataGenesis fruit and vegetable detection project.

## Classes

- brinjal
- onion
- potato
- tomato
- bitter_gourd
- banana
- pineapple
- pomegranate

## Architecture

The inference implementation matches the custom CNN architecture used by the training script:

- Input: 256 x 256 RGB
- 3 MaxPool stages
- Feature channels: 32 -> 64 -> 128 -> 256 -> 256 -> 128
- Detection head: 1x1 convolution
- Output: 32 x 32 x 13
- 13 = objectness + 4 bounding-box values + 8 class scores

## Run on Windows

Open PowerShell in this folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open:

http://127.0.0.1:5000

## Important

The application does not train the model. It loads `model/best_model.pth` and performs inference.

To use a newer checkpoint, replace:

```text
model/best_model.pth
```

with the newer checkpoint using the same filename.

The server loads the checkpoint when it starts, so restart `python app.py` after replacing the model.

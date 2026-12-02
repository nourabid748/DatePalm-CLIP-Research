# DatePalm-CLIP-Research
## Dataset

**Dataset Reference**:  
Namoun, Abdallah; Alkhodre, Ahmad B.; Abi Sen, Adnan Ahmad; Alsaawy, Yazed; Almoamari, Hani (2024), "Diseases of date palm leaves dataset", Mendeley Data, V2, doi: [10.17632/g684ghfxvg.2](https://data.mendeley.com/datasets/g684ghfxvg/2)

## Requirements

- Python 3.8+
- PyTorch 1.10+
- Torchvision
- NumPy

## Setup and Usage

1. Clone the repository
git clone https://github.com/nourabid748/DatePalm-CLIP-Research.git

cd DatesPalmDiseases

2. Install the required dependencies

pip install -r requirements.txt

3. Dataset Setup

Download the dataset from Mendeley Data here and place it in the dataset folder, ensuring the structure is organized by class folders.

4. Training the Model
   
To train the model, run:

python train.py

5. Evaluation
   
Once training is complete, you can evaluate the model on the test set:

python evaluation.py

6. Prediction
   
You can test on new images:

python prediction.py

# pour exécuter en colab
!git clone https://github.com/nourabid748/DatePalm-CLIP-Research.git

from google.colab import drive
drive.mount('/content/drive')

cd DatePalm-CLIP-Research

!python /content/DatePalm-CLIP-Research/train.py

!python /content/DatePalm-CLIP-Research/evaluation.py

!python /content/DatePalm-CLIP-Research/prediction.py



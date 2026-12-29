# SDERM AI

SDERM AI (Skin Disease Early Recognition Model) sorts a photo of a skin condition into one of 23 categories. It pairs a fine-tuned ConvNeXt-Tiny image model with a small FastAPI backend and a web app. I built it to see how far a lightweight model could go for people who can't easily get to a dermatologist.

SDERM placed in the global top 350 of the [2025 Blue Ocean Student Entrepreneur Competition](https://blueoceancompetition.org/2024-2025-winners/).

![How a photo becomes a prediction](docs/pipeline.png)

## Results

| | |
| --- | --- |
| Validation accuracy | **93%** (my local validation run) |
| Conditions | 23 |
| Training images | 20,000+ |
| Input size | 224 x 224 |

The logs and plots for the 93% run are on my desktop and aren't uploaded yet. `confusion_matrix.csv`, `f1_scores.csv` and `per_class_metrics.csv` in this repo don't match that run, so please don't read them as its results. I'll replace them, and add accuracy, F1 and confusion matrix graphs, when I upload the real files.

## Data

Images come from the [DermNet dataset on Kaggle](https://www.kaggle.com/datasets/umairshahab/dermnet-skin-diesease-images).

![Test images per condition](docs/test_images_per_class.png)

The classes are lopsided. The largest has 740 test images and the smallest has 27, about 27 to 1. A model can look good by favoring the big classes, so the loss is weighted to make mistakes on rare conditions cost more.

## Model and training

| Setting | Value |
| --- | --- |
| Backbone | ConvNeXt-Tiny, ImageNet weights, fully fine-tuned |
| Classifier head | 768 > 1024 > 512 > 23, ReLU, dropout 0.6 |
| Loss | Class-weighted cross-entropy, label smoothing 0.1 |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Schedule | Halve the learning rate after 2 flat epochs |
| Epochs and batch size | 50 and 64 |
| Augmentation | Random crop, flip, rotation, color jitter |
| Evaluation | 5-pass test-time augmentation |
| Precision | Mixed |

## Run it

```bash
git clone https://github.com/michael-wang0605/ai_derm.git
cd ai_derm
pip install torch torchvision scikit-learn numpy pandas matplotlib seaborn tqdm fastapi uvicorn pillow python-multipart
```

1. Download the dataset, name the folder `dataset_categorized_final_split`, and put it in the project folder.
2. Set `data_dir` in `base_model.py` to that folder, then train with `python base_model.py`. This saves `best_model.pth`.
3. Start the backend with `uvicorn server:app --reload`.
4. Run `python confusion_matrix.py`, then `python make_graphs.py --results` to rebuild the graphs.

## Files

| File | What it does |
| --- | --- |
| `base_model.py` | Trains the model and saves the best checkpoint |
| `server.py` | Prediction API |
| `metrics.py`, `confusion_matrix.py`, `find_error.py` | Evaluation |
| `make_graphs.py` | Builds the graphs in `docs/` |
| `frontend/` | Web app |

## Limits

This is a student prototype, not a medical device. It hasn't been clinically validated, and a photo alone leaves out the history a doctor would use.

## Credits

Development by Michael Wang. SDERM team: Michael Wang, Barghavan Mohankumar and Srithansh Mundlapudi. Research guidance from Prof. Kai Shu, Emory University. Images from DermNet.

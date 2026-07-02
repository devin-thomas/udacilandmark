# UdaciLandmark

Deep learning project 2 for the Udacity Deep Learning Nanodegree. The repository trains a landmark classifier from scratch, builds a stronger transfer-learning model, exports both with TorchScript, and ships an executed app notebook plus a small GitHub Pages site.

## Highlights

- Completed all rubric code in `src/` and executed the three required notebooks end to end
- Tuned the custom CNN from an underfitting baseline to a rubric-passing `50.0%` test accuracy
- Trained a two-stage `resnet18` transfer model that reached `78.8%` test accuracy
- Added an external CC0 Eiffel Tower sample for the saved app demo
- Implemented the standout image-retrieval extension using penultimate transfer-model features
- Published notebook HTML exports and a lightweight landing page through GitHub Pages

## Results

- Scratch CNN baseline: best validation loss `2.4626`, test accuracy `38.64%`
- Scratch CNN tuned: best validation loss `2.1274`, test accuracy `50.00%`
- Transfer learning (`resnet18`): best validation loss `0.9048`, test accuracy `78.80%`
- External Eiffel Tower sample: predicted `16.Eiffel_Tower` with probability `0.9878`

## Repository Layout

```text
.
├── .github/workflows/pages.yml
├── artifacts/
│   ├── metrics/
│   ├── retrieval/
│   └── sample_inputs/
├── checkpoints/                # generated locally, ignored by git
├── docs/
│   ├── index.html
│   ├── scratch.html
│   ├── transfer.html
│   ├── app.html
│   └── assets/
├── src/
├── scripts/
├── static_images/
├── Project_Landmarks_Part1_CNNfromScratch__starter.ipynb
├── Project_Landmarks_Part2_TransferLearning__starter.ipynb
├── Project_Landmarks_Part3_App__starter.ipynb
└── requirements.txt
```

## Setup

Use Python `3.12` or newer.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

The notebooks will download the Udacity landmark dataset on first run. The dataset is intentionally excluded from the repository.

## Usage

Run the notebooks in order:

```bash
jupyter notebook Project_Landmarks_Part1_CNNfromScratch__starter.ipynb
jupyter notebook Project_Landmarks_Part2_TransferLearning__starter.ipynb
jupyter notebook Project_Landmarks_Part3_App__starter.ipynb
```

Re-run the reproducible training script if you want to rebuild the saved metrics and TorchScript exports locally:

```bash
python scripts/train_landmarks.py --mode all
```

Export refreshed HTML artifacts:

```bash
jupyter nbconvert --to html --output scratch.html --output-dir docs Project_Landmarks_Part1_CNNfromScratch__starter.ipynb
jupyter nbconvert --to html --output transfer.html --output-dir docs Project_Landmarks_Part2_TransferLearning__starter.ipynb
jupyter nbconvert --to html --output app.html --output-dir docs Project_Landmarks_Part3_App__starter.ipynb
```

## Standout Additions

- Experiment tracking for both scratch and transfer runs in the executed notebooks
- Penultimate-feature image retrieval demonstrated on an external Eiffel Tower query image
- Additional discussion of practical use cases beyond geo-tagging
- GitHub Pages report surface for quick portfolio review

## GitHub Pages

The repository includes a static site in `docs/` and a deployment workflow in `.github/workflows/pages.yml`. After deployment, the site should be available at:

`https://devin-thomas.github.io/udacilandmark/`

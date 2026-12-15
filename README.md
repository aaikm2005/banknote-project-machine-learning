# Banknote Authentication System (CCS4602 Machine Learning Project)

A Multi-Layer Perceptron (MLP) neural network that predicts whether a banknote is **authentic** or **inauthentic**, with a Streamlit app where users enter new values and see the prediction and class probabilities.

**Group:** [Group number]
**Members:** [Name 1], [Name 2], [Name 3], [Name 4]

## Dataset

UCI Machine Learning Repository: [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication)

- 1,372 instances (1,348 after removing 24 duplicates)
- 4 numerical features extracted from banknote images: variance, skewness, curtosis, entropy
- 2 classes (assumed: 0 = authentic, 1 = inauthentic)
- This is feature data, not an image-scanning application.

## Project files

| File | Purpose |
|---|---|
| `train.py` | Loads and cleans the data, trains and compares 3 MLP configurations, saves the best model |
| `app.py` | Streamlit app that loads the saved model and makes predictions |
| `banknote_model.joblib` | Saved trained model (scaler + MLP in one pipeline) |
| `data_banknote_authentication.txt` | Dataset |
| `confusion_*.png` | Confusion matrices for each configuration |
| `requirements.txt` | Library versions used |

## Model summary

Each model is a scikit-learn pipeline: `StandardScaler` followed by `MLPClassifier` (ReLU hidden layers, Adam solver, learning rate 0.01, up to 2000 iterations). The data is split 80/20 with stratification, and configurations are compared with 5-fold cross-validation on the training set.

| Config | Hidden layers | Test accuracy |
|---|---|---|
| A_2 | (2) | 99.26% |
| B_8 | (8) | 99.63% |
| C_16_8 | (16, 8) | 100% (selected, best cross-validation score) |

## How to run the app

You need **Python 3.15** and **Git**. On Mac, use `python3` instead of `python`.

1. Get the project:
   ```
   git clone https://github.com/YOURUSERNAME/banknote-project-machine-learning.git
   cd banknote-project-machine-learning
   ```
   (Or download the ZIP from GitHub and extract it.)
2. Install the libraries (once):
   ```
   python -m pip install -r requirements.txt
   python -m pip install streamlit
   ```
3. Start the app:
   ```
   python -m streamlit run app.py
   ```
4. Open `http://localhost:8501` if the browser doesn't open by itself. Press `Ctrl+C` in the terminal to stop.

The app loads the saved model, so there is no retraining. Use the sidebar example buttons for a quick test. Empty or out-of-range inputs show an error message.

## Retraining (optional)

```
python train.py
```

This overwrites `banknote_model.joblib` and the confusion matrix images. Tell the group before pushing a retrained model, because the report and the app must match.

## Troubleshooting

- **`python` not recognised:** reinstall Python with "Add python.exe to PATH" ticked, then restart VS Code.
- **`ModuleNotFoundError`:** run the install commands in step 2 again.
- **Model file not found:** open the terminal in the project folder, next to `app.py`.
- **Model fails to load or warns about versions:** install the exact versions in `requirements.txt`.

## Acknowledgements

Dataset: UCI Machine Learning Repository, Banknote Authentication dataset (https://archive.ics.uci.edu/dataset/267/banknote+authentication). Built with scikit-learn, pandas, matplotlib, joblib and Streamlit.

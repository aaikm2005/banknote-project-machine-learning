import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load the data (the file has no header row)
features = ["variance", "skewness", "curtosis", "entropy"]
df = pd.read_csv("data_banknote_authentication.txt", names=features + ["class"])

# 2. Explore and clean
print(df.describe())
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()
print("Class counts:\n", df["class"].value_counts())

# 3. Split 80/20, keeping the class ratio the same in both parts
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["class"], test_size=0.2, stratify=df["class"], random_state=42)

# 4. Define the configurations (scaling is inside the pipeline)
configs = {"A_2": (2,), "B_8": (8,), "C_16_8": (16, 8)}
models = {
    name: make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=layers, activation="relu", solver="adam",
                      learning_rate_init=0.01, max_iter=2000, random_state=42))
    for name, layers in configs.items()
}

# 5. Compare with 5-fold cross-validation on the training data only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = {}
for name, model in models.items():
    result = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
    scores[name] = result.mean()
    print(f"{name}: CV F1 = {result.mean():.4f} (+/- {result.std():.4f})")

# 6. Train each model and evaluate on the test set
for name, model in models.items():
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    print(f"\n=== {name} | iterations: {model[-1].n_iter_} ===")
    print(classification_report(y_test, predicted, digits=4))
    ConfusionMatrixDisplay.from_predictions(y_test, predicted)
    plt.title(name)
    plt.savefig(f"confusion_{name}.png", dpi=150)
    plt.close()

# 7. Save the model with the best CV score (ties go to the smaller one, listed first)
best = max(scores, key=scores.get)
joblib.dump(models[best], "banknote_model.joblib")
print("Saved:", best)

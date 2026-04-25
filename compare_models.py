from preprocess import load_and_preprocess
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier


# Load data
X_train, X_test, y_train, y_test = load_and_preprocess()

results = {}


# -----------------------------
# Logistic Regression
# -----------------------------
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=2000)

log_model.fit(X_train_scaled, y_train)

pred = log_model.predict(X_test_scaled)

results["Logistic Regression"] = accuracy_score(y_test, pred)


# -----------------------------
# Random Forest
# -----------------------------
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

pred = rf_model.predict(X_test)

results["Random Forest"] = accuracy_score(y_test, pred)


# -----------------------------
# SVM
# -----------------------------
svm_model = SVC(kernel="linear")

svm_model.fit(X_train_scaled, y_train)

pred = svm_model.predict(X_test_scaled)

results["SVM"] = accuracy_score(y_test, pred)


# -----------------------------
# XGBoost
# -----------------------------
xgb_model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)

pred = xgb_model.predict(X_test)

results["XGBoost"] = accuracy_score(y_test, pred)


# -----------------------------
# ANN
# -----------------------------
ann_model = MLPClassifier(
    hidden_layer_sizes=(64,32),
    max_iter=500
)

ann_model.fit(X_train_scaled, y_train)

pred = ann_model.predict(X_test_scaled)

results["ANN"] = accuracy_score(y_test, pred)


# -----------------------------
# Print results
# -----------------------------
print("\nModel Accuracy Comparison\n")

for model, acc in results.items():
    print(f"{model}: {acc:.4f}")
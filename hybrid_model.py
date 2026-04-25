from preprocess import load_and_preprocess
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import joblib

# Load dataset
X_train, X_test, y_train, y_test = load_and_preprocess()

# Base models
rf = RandomForestClassifier(n_estimators=100, random_state=42)

svm = SVC(probability=True)

ann = MLPClassifier(hidden_layer_sizes=(32,16), max_iter=300)

xgb = XGBClassifier(n_estimators=100, eval_metric="logloss")

# Hybrid stacking model
hybrid = StackingClassifier(
    estimators=[
        ("rf", rf),
        ("svm", svm),
        ("ann", ann),
        ("xgb", xgb)
    ],
    final_estimator=XGBClassifier(n_estimators=100)
)

# Train model
print("Training hybrid model...")
hybrid.fit(X_train, y_train)

# Predict
pred = hybrid.predict(X_test)

# Accuracy
acc = accuracy_score(y_test, pred)
print("Hybrid Accuracy:", acc)

# Save model
joblib.dump(hybrid, "cardio_model.pkl")

print("Model saved as cardio_model.pkl")
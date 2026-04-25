from preprocess import load_and_preprocess
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load processed dataset
X_train, X_test, y_train, y_test = load_and_preprocess()

# Random Forest model
rf = RandomForestClassifier(
    n_estimators=600,
    max_depth=14,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# XGBoost model
xgb = XGBClassifier(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=6,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# Logistic Regression with scaling (meta-model)
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(max_iter=3000))
])

# Stacking Ensemble
stack = StackingClassifier(
    estimators=[("rf", rf), ("xgb", xgb)],
    final_estimator=lr_pipeline,
    passthrough=True,
    cv=2
)

print("Training Stacking Model...")

# Train model
stack.fit(X_train, y_train)

# Predictions
y_pred = stack.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Stacking Accuracy:", accuracy)

# Save trained model
joblib.dump(stack, "cardio_model.pkl")

print("Model saved as cardio_model.pkl")
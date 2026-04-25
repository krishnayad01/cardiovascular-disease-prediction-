from preprocess import load_and_preprocess
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

print("Loading dataset...")

X_train, X_test, y_train, y_test = load_and_preprocess()

print("Training XGBoost Model...")

xgb = XGBClassifier(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=5,
    eval_metric="logloss",
    random_state=42,
    n_jobs=1
)
# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")

print("Cross Validation Accuracy:", scores.mean())

# Train final model
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

accuracy = accuracy_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_prob)


print("ROC-AUC Score:", roc)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
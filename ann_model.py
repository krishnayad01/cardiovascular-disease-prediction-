from preprocess import load_and_preprocess
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

print("Loading dataset...")

X_train, X_test, y_train, y_test = load_and_preprocess()

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Training ANN...")

model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    max_iter=500,
    learning_rate_init=0.001,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

//print("ANN Accuracy:", accuracy)
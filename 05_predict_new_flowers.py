from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import pickle
import numpy as np

print("=" * 50)
print("FLOWER CLASSIFICATION SYSTEM")
print("=" * 50)

print("")
print("Training the complete system...")

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)

with open('final_model.pkl', 'wb') as f:
    pickle.dump(knn_model, f)

with open('final_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("System trained and saved!")

print("")
print("=" * 50)
print("TESTING THE SYSTEM")
print("=" * 50)

y_pred = knn_model.predict(X_test_scaled)
accuracy = (y_pred == y_test).sum() / len(y_test)
print("Final model accuracy:", round(accuracy * 100, 2), "%")

print("")
print("=" * 50)
print("PREDICT A NEW FLOWER")
print("=" * 50)

sepal_length = float(input("Enter sepal length (cm): "))
sepal_width = float(input("Enter sepal width (cm): "))
petal_length = float(input("Enter petal length (cm): "))
petal_width = float(input("Enter petal width (cm): "))

new_flower = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
new_flower_scaled = scaler.transform(new_flower)

prediction = knn_model.predict(new_flower_scaled)[0]
probabilities = knn_model.predict_proba(new_flower_scaled)[0]

species = ['setosa', 'versicolor', 'virginica']

print("")
print("=" * 50)
print("PREDICTION RESULT")
print("=" * 50)
print("")
print("This flower is:", species[prediction].upper())
print("")
print("Confidence levels:")
print("  setosa:", round(probabilities[0] * 100, 1), "%")
print("  versicolor:", round(probabilities[1] * 100, 1), "%")
print("  virginica:", round(probabilities[2] * 100, 1), "%")

print("")
print("FILE 5 COMPLETE!")
input("Press Enter to exit...")
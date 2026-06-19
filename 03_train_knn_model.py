from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import pickle

print("Loading and preparing data...")

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("")
print("=" * 50)
print("STEP 1: FEATURE SCALING")
print("=" * 50)

print("Before scaling:")
print("Feature 0 range:", round(X_train[:,0].min(), 2), "to", round(X_train[:,0].max(), 2))
print("Feature 1 range:", round(X_train[:,1].min(), 2), "to", round(X_train[:,1].max(), 2))
print("Feature 2 range:", round(X_train[:,2].min(), 2), "to", round(X_train[:,2].max(), 2))
print("Feature 3 range:", round(X_train[:,3].min(), 2), "to", round(X_train[:,3].max(), 2))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("")
print("After scaling: All features now have mean=0 and variance=1")

print("")
print("=" * 50)
print("STEP 2: TRAIN KNN MODEL")
print("=" * 50)

k_value = 5
knn_model = KNeighborsClassifier(n_neighbors=k_value)

print("Model: K-Nearest Neighbors Classifier")
print("K value:", k_value)
print("Training model...")

knn_model.fit(X_train_scaled, y_train)

print("Model training complete!")

print("")
print("=" * 50)
print("STEP 3: SAVE MODEL")
print("=" * 50)

with open('knn_model.pkl', 'wb') as f:
    pickle.dump(knn_model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Model saved to 'knn_model.pkl'")
print("Scaler saved to 'scaler.pkl'")

print("")
print("FILE 3 COMPLETE!")
input("Press Enter to exit...")
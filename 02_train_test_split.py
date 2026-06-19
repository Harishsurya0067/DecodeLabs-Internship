from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import numpy as np
import pickle

print("Loading iris dataset...")
iris = load_iris()
X = iris.data
y = iris.target

print("")
print("=" * 50)
print("DATA SPLITTING")
print("=" * 50)

print("Original dataset size:", len(X), "samples")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training set size:", len(X_train), "samples")
print("Testing set size:", len(X_test), "samples")

print("")
print("=" * 50)
print("CLASS DISTRIBUTION IN TRAINING SET")
print("=" * 50)

species = ['setosa', 'versicolor', 'virginica']
for i, name in enumerate(species):
    count = (y_train == i).sum()
    print(name + ":", count, "samples")

print("")
print("=" * 50)
print("CLASS DISTRIBUTION IN TESTING SET")
print("=" * 50)

for i, name in enumerate(species):
    count = (y_test == i).sum()
    print(name + ":", count, "samples")

data_split = {
    'X_train': X_train,
    'X_test': X_test,
    'y_train': y_train,
    'y_test': y_test
}

with open('data_split.pkl', 'wb') as f:
    pickle.dump(data_split, f)

print("")
print("Data saved to 'data_split.pkl'")
print("FILE 2 COMPLETE!")
input("Press Enter to exit...")
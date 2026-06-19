from sklearn.datasets import load_iris
import pandas as pd

print("Starting the project...")
print("Loading iris dataset...")

iris = load_iris()

df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target

species_names = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
df['species_name'] = df['species'].map(species_names)

print("")
print("=" * 50)
print("DATASET INFORMATION")
print("=" * 50)

print("Number of samples:", df.shape[0])
print("Number of features:", df.shape[1] - 2)
print("Number of classes: 3")

print("")
print("=" * 50)
print("FIRST 5 ROWS")
print("=" * 50)
print(df.head())

print("")
print("=" * 50)
print("CLASS DISTRIBUTION")
print("=" * 50)
print(df['species_name'].value_counts())

print("")
print("FILE 1 COMPLETE!")
input("Press Enter to exit...")
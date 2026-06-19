from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, classification_report

print("Loading data and training model...")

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

print("Making predictions on test data...")
y_pred = knn_model.predict(X_test_scaled)

print("")
print("=" * 50)
print("MODEL ACCURACY")
print("=" * 50)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", round(accuracy * 100, 2), "%")

correct = (y_test == y_pred).sum()
incorrect = (y_test != y_pred).sum()
print("Correct predictions:", correct, "out of", len(y_test))
print("Wrong predictions:", incorrect, "out of", len(y_test))

print("")
print("=" * 50)
print("CONFUSION MATRIX")
print("=" * 50)

cm = confusion_matrix(y_test, y_pred)

print("")
print("              PREDICTED")
print("              Setosa  Versicolor  Virginica")
print("Actual Setosa     ", cm[0,0], "        ", cm[0,1], "         ", cm[0,2])
print("Actual Versicolor  ", cm[1,0], "        ", cm[1,1], "         ", cm[1,2])
print("Actual Virginica   ", cm[2,0], "        ", cm[2,1], "         ", cm[2,2])

print("")
print("=" * 50)
print("F1 SCORE")
print("=" * 50)

f1 = f1_score(y_test, y_pred, average='weighted')
print("Weighted F1-Score:", round(f1, 4))

print("")
print("=" * 50)
print("CLASSIFICATION REPORT")
print("=" * 50)

species_names = ['setosa', 'versicolor', 'virginica']
print(classification_report(y_test, y_pred, target_names=species_names))

print("")
print("FILE 4 COMPLETE!")
input("Press Enter to exit...")
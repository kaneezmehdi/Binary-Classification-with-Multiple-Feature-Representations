import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

train_textseq = pd.read_csv('datasets/train/train_text_seq.csv')
valid_textseq = pd.read_csv('datasets/valid/valid_text_seq.csv')

X_train = train_textseq['input_str'].apply(lambda x: [int(char) for char in x]).tolist()
y_train = train_textseq['label']
X_valid = valid_textseq['input_str'].apply(lambda x: [int(char) for char in x]).tolist()
y_valid = valid_textseq['label']

X_train = pd.DataFrame(X_train)
X_valid = pd.DataFrame(X_valid)

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_train_encoded = encoder.fit_transform(X_train)
X_valid_encoded = encoder.transform(X_valid)

# Feature scaling
scaler = StandardScaler()
X_train_encoded = scaler.fit_transform(X_train_encoded)
X_valid_encoded = scaler.transform(X_valid_encoded)

training_sizes = [0.2, 0.4, 0.6, 0.8, 1.0]
results = []

for size in training_sizes:
    n_samples = int(size * len(X_train_encoded))
    X_train_subset = X_train_encoded[:n_samples]
    y_train_subset = y_train[:n_samples]

    # Experiment with different kernels or hyperparameters
    best_svm = SVC(C=1, kernel='rbf', gamma='scale')  # Changed kernel to RBF
    best_svm.fit(X_train_subset, y_train_subset)

    y_pred_valid = best_svm.predict(X_valid_encoded)
    validation_accuracy = accuracy_score(y_valid, y_pred_valid)

    results.append({
        'Training Size (%)': size * 100,
        'Validation Accuracy': validation_accuracy,
    })

    print(f"Training Size: {size * 100}%")
    print(f"Validation Accuracy: {validation_accuracy:.4f}")
    print("-" * 40)

training_sizes = [result['Training Size (%)'] for result in results]
validation_accuracies = [result['Validation Accuracy'] for result in results]

plt.figure(figsize=(8, 4))
plt.plot(training_sizes, validation_accuracies, marker='o', linestyle='-', color='b', label='Validation Accuracy')
plt.title('SVM- Validation Accuracy vs. Percentage of Training Data Used')
plt.xlabel('Percentage of Training Data Used (%)')
plt.ylabel('Validation Accuracy')
plt.grid(True)
plt.legend()
plt.show()

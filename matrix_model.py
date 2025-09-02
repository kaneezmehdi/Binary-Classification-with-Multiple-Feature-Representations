import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import matplotlib.pyplot as plt

data = np.load("datasets/train/train_feature.npz")
data1 = np.load("datasets/valid/valid_feature.npz")

X = data['features']
y = data['label']
X1 = data1['features']
y1 = data1['label']

X_flattened = X.reshape(X.shape[0], -1)
X_flattened1 = X1.reshape(X1.shape[0], -1)

scaler = StandardScaler()
X_standardized = scaler.fit_transform(X_flattened)
X_test = scaler.transform(X_flattened1)

zero_features = np.all(X_standardized == 0, axis=0)
X_cleaned = X_standardized[:, ~zero_features]
Xt_cleaned = X_test[:, ~zero_features]

training_sizes = [0.2, 0.4, 0.6, 0.8, 1.0]
accuracies = []

for size in training_sizes:
    if size != 1.0:
        X_train1, _, yy, _ = train_test_split(X_cleaned, y, train_size=size, shuffle=True)
    else:
        X_train1 = X_cleaned
        yy = y

    lda = LDA(n_components=1)
    X_train = lda.fit_transform(X_train1, yy)
    X_test_transformed = lda.transform(Xt_cleaned)

    model = xgb.XGBClassifier()
    param_grid = {
        'max_depth': [3, 6],
        'learning_rate': [0.1, 0.3],
        'n_estimators': [50, 100],
        'subsample': [0.7, 1.0],
        'colsample_bytree': [0.7, 1.0]
    }
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, scoring='accuracy', cv=5, verbose=1, n_jobs=-1)
    grid_search.fit(X_train, yy)

    y_pred = grid_search.best_estimator_.predict(X_test_transformed)
    accuracy = accuracy_score(y1, y_pred)
    accuracies.append(accuracy)
    print(f'Training size {size * 100}% - Validation Accuracy: {accuracy:.2f}')

plt.plot([int(size * 100) for size in training_sizes], accuracies, marker='o')
plt.title('Validation Accuracy vs. Training Size')
plt.xlabel('Training Size (%)')
plt.ylabel('Validation Accuracy')
plt.grid(True)
plt.show()

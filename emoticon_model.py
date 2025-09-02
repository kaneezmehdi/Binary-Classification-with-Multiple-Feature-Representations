import pandas as pd
import emoji
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense
from sklearn.metrics import accuracy_score

# Load the training and validation datasets
train_emoticon_df = pd.read_csv('datasets/train/train_emoticon.csv')
valid_emoticon_df = pd.read_csv('datasets/valid/valid_emoticon.csv')


# Define a function to translate emojis into their descriptions
def translate_emojis(text):
    return emoji.demojize(text, delimiters=(" ", " "))


# Apply translation to the 'input_emoticon' column in both datasets
train_emoticon_df['translated_emoticon'] = train_emoticon_df['input_emoticon'].apply(translate_emojis)
valid_emoticon_df['translated_emoticon'] = valid_emoticon_df['input_emoticon'].apply(translate_emojis)

# Tokenize the emoji descriptions
tokenizer = Tokenizer(char_level=True)
tokenizer.fit_on_texts(train_emoticon_df['input_emoticon'])

# Convert the emoji strings into sequences of integers for both datasets
X_train_full = tokenizer.texts_to_sequences(train_emoticon_df['input_emoticon'])
X_valid = tokenizer.texts_to_sequences(valid_emoticon_df['input_emoticon'])

# Pad the sequences to ensure uniform input size
max_sequence_length = max([len(seq) for seq in X_train_full])  # Maximum sequence length based on training data
X_train_full_padded = pad_sequences(X_train_full, maxlen=max_sequence_length, padding='post')
X_valid_padded = pad_sequences(X_valid, maxlen=max_sequence_length, padding='post')

# Prepare the label columns
y_train_full = train_emoticon_df['label']
y_valid = valid_emoticon_df['label']

# Define the vocabulary size
vocab_size = len(tokenizer.word_index) + 1


# Function to create and compile the model
def create_model():
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=128),
        Conv1D(filters=64, kernel_size=3, activation='relu'),
        GlobalMaxPooling1D(),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


# Percentages of training data to use
percentages = [0.2, 0.4, 0.6, 0.8, 1.0]
validation_accuracies = []

# Loop over each percentage
for percentage in percentages:
    # Get the subset of training data based on the percentage
    num_examples = int(percentage * len(X_train_full_padded))
    X_train = X_train_full_padded[:num_examples]
    y_train = y_train_full[:num_examples]

    # Create a new model instance
    model = create_model()

    # Train the model on the subset of training data
    model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_valid_padded, y_valid), verbose=0)

    # Make predictions on the validation set
    y_pred = (model.predict(X_valid_padded) > 0.5).astype("int32")

    # Calculate validation accuracy
    accuracy = accuracy_score(y_valid, y_pred)
    validation_accuracies.append(accuracy)
    print(f"Trained with {int(percentage * 100)}% of data - Validation Accuracy: {accuracy:.4f}")

# Plot the validation accuracy as a function of the training data percentage
plt.figure(figsize=(10, 6))
plt.plot([int(p * 100) for p in percentages], validation_accuracies, marker='o')
plt.title('Validation Accuracy vs. Percentage of Training Data')
plt.xlabel('Percentage of Training Data')
plt.ylabel('Validation Accuracy')
plt.grid(True)
plt.show()

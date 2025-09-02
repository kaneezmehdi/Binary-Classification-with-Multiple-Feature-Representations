import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM, SpatialDropout1D
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load training data
train_emoticon_df = pd.read_csv("datasets/train/train_emoticon.csv")
train_emoticon_X = train_emoticon_df['input_emoticon'].tolist()
train_emoticon_Y = train_emoticon_df['label'].tolist()

# Load validation data
valid_emoticon_df = pd.read_csv("datasets/valid/valid_emoticon.csv")
valid_emoticon_X = valid_emoticon_df['input_emoticon'].tolist()
valid_emoticon_Y = valid_emoticon_df['label'].tolist()

# Preprocessing: Encode labels
label_encoder = LabelEncoder()
train_emoticon_Y_encoded = label_encoder.fit_transform(train_emoticon_Y)
valid_emoticon_Y_encoded = label_encoder.transform(valid_emoticon_Y)

# Tokenization and padding
max_words = 10000
max_len = 20

# Using Tokenizer to create word indices
from tensorflow.keras.preprocessing.text import Tokenizer

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(train_emoticon_X)

train_sequences = tokenizer.texts_to_sequences(train_emoticon_X)
valid_sequences = tokenizer.texts_to_sequences(valid_emoticon_X)

train_data = pad_sequences(train_sequences, maxlen=max_len)
valid_data = pad_sequences(valid_sequences, maxlen=max_len)

# Define the LSTM model
model = Sequential()
model.add(Embedding(max_words, 128, input_length=max_len))
model.add(SpatialDropout1D(0.2))
model.add(LSTM(100, dropout=0.2, recurrent_dropout=0.2))
model.add(Dense(len(np.unique(train_emoticon_Y_encoded)), activation='softmax'))

# Compile the model
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
history = model.fit(train_data, train_emoticon_Y_encoded,
                    epochs=10,
                    batch_size=64,
                    validation_data=(valid_data, valid_emoticon_Y_encoded),
                    verbose=2)

# Evaluate the model
valid_loss, valid_accuracy = model.evaluate(valid_data, valid_emoticon_Y_encoded, verbose=0)
print(f'Validation Accuracy: {valid_accuracy * 100:.2f}%')

# Predictions
valid_predictions = model.predict(valid_data)
valid_predictions_classes = np.argmax(valid_predictions, axis=1)

# Classification report
print(classification_report(valid_emoticon_Y_encoded, valid_predictions_classes, target_names=label_encoder.classes_))

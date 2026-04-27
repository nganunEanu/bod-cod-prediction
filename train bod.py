
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# Load the dataset
data = pd.read_csv('/home/aditya/Downloads/bod_pred/True_vs_Predictions.csv')  # Adjusted for your uploaded file

# Extract input features (X) and output labels (y)
X = data[['pH', 'TDS', 'DO', 'NH3']]
y = data['Actual_BOD']  # Assuming 'BOD' is the column for predictions

# Calculate 70% of the dataset for training
train_size = int(0.7 * len(data))

# Split the dataset
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Normalize the features
X_train_mean = X_train.mean()
X_train_std = X_train.std()
X_train = (X_train - X_train_mean) / X_train_std
X_test = (X_test - X_train_mean) / X_train_std  # Use training mean and std for test set


# Build the model for regression
model = Sequential([
    Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(16, activation='relu'),
    Dense(1)  # Single output neuron for regression
])

# Compile the model for regression
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=4,
    validation_split=0.2,
    callbacks=[experiment.get_keras_callback()]
)

# Evaluate the model
loss, mae = model.evaluate(X_test, y_test)
print(f'Test Mean Absolute Error: {mae:.2f}')

# Save the model as an .h5 file
model.save('TRAIN_BOD.keras')
print("Model saved as water_quality_model.h5")

# Example prediction (replace with actual values)
sample_data = {'pH': 7.0, 'TDS': 300, 'DO': 5.0, 'NH3': 0.1}  # Replace with actual test values
sample = pd.DataFrame([sample_data])
sample = (sample - X_train_mean) / X_train_std  # Normalize using training set statistics
prediction = model.predict(sample)
print(f"Predicted BOD: {prediction[0][0]}")



from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LeakyReLU
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
file_path = '/home/aditya/Downloads/Data COD-newest.csv'
dataset = pd.read_csv(file_path)

# Define input and target features
X = dataset[['pH', 'TDS', 'BOD']].values
y = dataset['COD'].values

# Split data into train, validation, and test sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)  # 70% train
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)  # 15% val, 15% test

# Normalize the input features using MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 1))

# Fit and transform the training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform the validation and test data using the same scaler
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Build the model
model = Sequential([
    Dense(1024, input_shape=(X_train_scaled.shape[1],)),
    LeakyReLU(alpha=0.1),
    Dense(512),
    LeakyReLU(alpha=0.1),
    Dense(512),
    LeakyReLU(alpha=0.1),
    Dense(256),
    LeakyReLU(alpha=0.1),
    Dense(128),
    LeakyReLU(alpha=0.1),
    Dense(1, activation='linear')  # Output layer for regression
])

# Compile the model
model.compile(optimizer=Adam(learning_rate=0.0001), loss='mse', metrics=['mae'])

# Early stopping callback to prevent overfitting
early_stopping = EarlyStopping(monitor='val_loss', patience=50, restore_best_weights=True)

# Train the model with validation data
history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=20000,  # Reduced epochs for faster convergence
    batch_size=32,  # Increased batch size for faster training
    verbose=1,
    callbacks=[early_stopping]
)

# Save the model to a file
model.save('/home/aditya/Downloads/cod_prediction_model.h5')

# Evaluate the model on test data
test_loss, test_mae = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Test Loss (MSE): {test_loss}")
print(f"Test MAE: {test_mae}")

# Plot training history
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training History')
plt.legend()
plt.grid(True)
plt.show()

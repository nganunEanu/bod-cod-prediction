import tkinter as tk
from tkinter import messagebox, filedialog, ttk
import pandas as pd
import os
from tensorflow.keras.models import load_model

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Disable GPU

# Load the trained model
model = load_model('water_quality_model.keras')

# Mean and Std (Replace with your actual training normalization parameters)
X_train_mean = pd.Series({'pH': 8.367678646530425, 'TDS': 318.53973116193504500, 'DO': 9.118303520338875, 'NH3': 0.23410714218126877})  # Replace with your training data mean
X_train_std = pd.Series({'pH': 0.34397243784223563, 'TDS': 37.40881673254077, 'DO':  0.3466101725210335, 'NH3': 0.05789947057112059})  # Replace with your training data std

# Normalize function
def normalize_input(data):
    return (data - X_train_mean) / X_train_std

# Initialize the logger
data_logger = []

# Function to predict BOD from manual input
def predict_bod_manual():
    try:
        # Get input values from the user
        ph = float(ph_entry.get())
        tds = float(tds_entry.get())
        do = float(do_entry.get())
        nh3 = float(nh3_entry.get())
        
        # Create a dataframe for the input
        input_data = pd.DataFrame([[ph, tds, do, nh3]], columns=['pH', 'TDS', 'DO', 'NH3'])
        
        # Normalize the input
        normalized_data = normalize_input(input_data)
        
        # Predict using the model
        prediction = model.predict(normalized_data)
        predicted_bod = prediction[0][0]
        
        # Log the prediction
        data_logger.append({'pH': ph, 'TDS': tds, 'DO': do, 'NH3': nh3, 'Predicted BOD': predicted_bod})
        update_logger()
        
        # Display the prediction
        messagebox.showinfo("Prediction", f"Predicted BOD: {predicted_bod:.2f}")
    except ValueError:
        messagebox.showerror("Input Error", "Please enter valid numeric values for all fields.")

# Function to predict BOD from a CSV file
def predict_bod_csv():
    try:
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        
        # Load the CSV file
        input_data = pd.read_csv(file_path)
        
        # Check for required columns
        required_columns = ['pH', 'TDS', 'DO', 'NH3']
        if not all(col in input_data.columns for col in required_columns):
            messagebox.showerror("Input Error", "CSV file must contain columns: pH, TDS, DO, NH3.")
            return
        
        # Normalize the input
        normalized_data = normalize_input(input_data[required_columns])
        
        # Predict using the model
        predictions = model.predict(normalized_data)
        input_data['Predicted BOD'] = predictions[:, 0]
        
        # Log the predictions
        for _, row in input_data.iterrows():
            data_logger.append(row.to_dict())
        update_logger()
        
        messagebox.showinfo("Prediction", f"Predicted BOD for {len(input_data)} entries successfully.")
    except Exception as e:
        messagebox.showerror("Error", str(e))

# Function to update the logger display
def update_logger():
    logger_listbox.delete(0, tk.END)
    for entry in data_logger:
        # Convert each dictionary to a readable string
        log_entry = f"pH: {entry['pH']}, TDS: {entry['TDS']}, DO: {entry['DO']}, NH3: {entry['NH3']}, Predicted BOD: {entry['Predicted BOD']:.2f}"
        logger_listbox.insert(tk.END, log_entry)

# Function to export the log to a CSV file
def export_to_csv():
    try:
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        
        pd.DataFrame(data_logger).to_csv(file_path, index=False)
        messagebox.showinfo("Export Successful", f"Data exported to {file_path} successfully.")
    except Exception as e:
        messagebox.showerror("Export Error", str(e))

# Function to clear the logger
def clear_logger():
    global data_logger
    data_logger = []
    update_logger()

# Create the GUI window
root = tk.Tk()
root.title("Water Quality Prediction")

# Labels and Entry fields for manual input
tk.Label(root, text="pH:").grid(row=0, column=0, padx=10, pady=5, sticky="e")
ph_entry = tk.Entry(root)
ph_entry.grid(row=0, column=1, padx=10, pady=5)

tk.Label(root, text="TDS:").grid(row=1, column=0, padx=10, pady=5, sticky="e")
tds_entry = tk.Entry(root)
tds_entry.grid(row=1, column=1, padx=10, pady=5)

tk.Label(root, text="DO:").grid(row=2, column=0, padx=10, pady=5, sticky="e")
do_entry = tk.Entry(root)
do_entry.grid(row=2, column=1, padx=10, pady=5)

tk.Label(root, text="NH3:").grid(row=3, column=0, padx=10, pady=5, sticky="e")
nh3_entry = tk.Entry(root)
nh3_entry.grid(row=3, column=1, padx=10, pady=5)

# Predict Buttons
manual_button = tk.Button(root, text="Predict BOD (Manual)", command=predict_bod_manual)
manual_button.grid(row=4, column=0, columnspan=2, pady=5)

csv_button = tk.Button(root, text="Predict BOD (CSV)", command=predict_bod_csv)
csv_button.grid(row=5, column=0, columnspan=2, pady=5)

# Logger display
tk.Label(root, text="Prediction Logger:").grid(row=6, column=0, columnspan=2, pady=5)
logger_listbox = tk.Listbox(root, width=60, height=10)
logger_listbox.grid(row=7, column=0, columnspan=2, padx=10, pady=5)

# Logger buttons
export_button = tk.Button(root, text="Export to CSV", command=export_to_csv)
export_button.grid(row=8, column=0, pady=5)

clear_button = tk.Button(root, text="Clear Logger", command=clear_logger)
clear_button.grid(row=8, column=1, pady=5)

# Start the Tkinter main loop
root.mainloop()
zz
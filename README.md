# Predictive Maintenance for IoT Devices

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn"/>
</p>

An end-to-end deep learning project to predict equipment failure using time-series sensor data.

---

## 💡 The Problem Statement

When a physical IoT device fails in the field, it's costly. The company has to pay for a technician to travel and fix it, the customer is unhappy due to the downtime, and if it happens too often, the brand's reputation suffers. The traditional approach is "run-to-failure"—waiting for something to break before fixing it. This reactive model is expensive and inefficient.

## 🚀 The Solution: A Technical Deep-Dive

This project builds a **predictive maintenance** system to forecast equipment failures before they happen. Using time-series data streamed from IoT sensors on devices (e.g., temperature, vibration, voltage), the system learns the patterns that precede a failure.

The core of the solution is a **Long Short-Term Memory (LSTM) network**, a type of recurrent neural network (RNN) especially well-suited for sequence and time-series data. The pipeline, built with Keras and TensorFlow, works as follows:

1.  **Data Preprocessing & Feature Engineering:**
    -   Raw sensor data is cleaned and normalized.
    -   I transform the time-series data into a supervised learning problem by creating sequences of a fixed length (e.g., using the last 24 hours of data as one input sequence) to predict an outcome in a future time window (e.g., failure in the next 7 days).

2.  **Model Architecture:**
    -   A stacked **LSTM model** is implemented. LSTMs are used because of their ability to remember long-term dependencies in sequential data, which is crucial for identifying the subtle degradation patterns that lead to a failure.
    -   The model is trained as a binary classifier to predict the probability of failure within the target window.

3.  **Training & Evaluation:** The model is trained on a historical dataset of sensor readings and known failure events. It's evaluated on its ability to accurately predict failures while minimizing false positives.

4.  **API Deployment:** The trained LSTM model is saved and exposed via a Flask API. This API can receive a recent sequence of sensor data for a specific device and return a real-time failure probability. This allows an operations team to monitor a fleet of devices and proactively schedule maintenance for those with a high risk of failure.

## 🛠️ Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Data Processing:** Pandas, NumPy, Scikit-learn
- **API Framework:** Flask
- **Core Concepts:** Predictive Maintenance, Time-Series Analysis, LSTMs, Deep Learning

## ⚙️ Getting Started

1.  Clone the repository and install dependencies from `requirements.txt`.
2.  Run the Jupyter Notebook `01-Time-Series-Analysis.ipynb` to explore the sensor data.
3.  Execute `src/train_lstm_model.py` to train and save the predictive model.
4.  Run `src/app.py` to start the Flask API for real-time predictions.

## 📜 License

This project is licensed under the MIT License.

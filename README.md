# Weather Prediction using LSTM-RNN

## Project Overview

This project uses a Long Short-Term Memory (LSTM) Recurrent Neural Network to predict future weather conditions based on historical weather data.

The model learns patterns from past temperature values and predicts future mean temperature values.

---

## Dataset

Dataset: London Weather Dataset

Features available:

- Cloud Cover
- Sunshine
- Global Radiation
- Max Temperature
- Mean Temperature
- Min Temperature
- Precipitation
- Pressure
- Snow Depth

Target Variable:

- Mean Temperature

---

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn

---

## Model Architecture
```text
Input Sequence (7 Days)
        ↓
LSTM Layer (64 Units)
        ↓
Dense Layer (1 Unit)
        ↓
Predicted Mean Temperature
```


---

## Data Preprocessing

1. Selected mean_temp column
2. Removed missing values
3. Normalized data using MinMaxScaler
4. Created sequences of 7 previous days
5. Split into training and testing sets

---

## Training

- Optimizer: Adam
- Loss Function: Mean Squared Error (MSE)
- Metric: Mean Absolute Error (MAE)
- Epochs: 20
- Batch Size: 32

---

## Results

Model Performance :

- Mean Squared Error (MSE): 3.8650
- Mean Absolute Error (MAE): 1.5461

The predicted temperature closely follows the actual temperature trend.

---

## Output Graphs

### Loss Curve

![Loss Curve](images/loss_curve.png)

### Actual vs Predicted

![Prediction Graph](images/prediction_graph.png)

---

## Future Improvements

- Use multiple weather features
- Increase sequence length
- Use stacked LSTM layers
- Add weather forecasting for multiple days
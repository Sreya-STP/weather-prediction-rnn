from preprocess import load_data
from model import build_model

from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error

import matplotlib.pyplot as plt

X, y, scaler = load_data()

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

model = build_model()

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2
)
# loss graph
plt.figure(figsize=(8,5))

plt.plot(history.history['loss'],
         label='Training Loss')

plt.plot(history.history['val_loss'],
         label='Validation Loss')

plt.title('Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.savefig('images/loss_curve.png')
plt.show()


predictions = model.predict(X_test)

predictions = scaler.inverse_transform(predictions)

actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
)

mse = mean_squared_error(actual, predictions)
mae = mean_absolute_error(actual, predictions)

print("MSE:", mse)
print("MAE:", mae)

plt.figure(figsize=(10,5))
plt.plot(actual, label="Actual")
plt.plot(predictions, label="Predicted")
plt.legend()
plt.title("Weather Prediction using LSTM")
plt.savefig("images/prediction_graph.png")
plt.show()

model.save("models/weather_lstm.keras")
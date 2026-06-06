from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

def build_model():

    model = Sequential()

    model.add(
        LSTM(
            64,
            input_shape=(7, 1)
        )
    )

    model.add(Dense(1))

    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )

    return model
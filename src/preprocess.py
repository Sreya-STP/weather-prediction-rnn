import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_data():

    df = pd.read_csv("data/london_weather.csv")

    df = df[['mean_temp']]

    df = df.dropna()

    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(df)

    X = []
    y = []

    sequence_length = 7

    for i in range(sequence_length, len(scaled_data)):
        X.append(scaled_data[i-sequence_length:i, 0])
        y.append(scaled_data[i, 0])

    X = np.array(X)
    y = np.array(y)

    X = X.reshape(X.shape[0], X.shape[1], 1)

    return X, y, scaler
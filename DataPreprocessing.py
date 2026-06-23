import os
import pandas as pd
import numpy as np

# drop naan values
def drop_naan_values(data):
    train_data_clean = data.dropna()
    return train_data_clean

# preprocess  x data
def preprocess_x_data(data):
    X = []
    for image in data['Image']:
        arr = np.array(image.split(), dtype=np.float32)
        arr = arr.reshape(96, 96)
        X.append(arr)
    X = np.array(X)/255.0
    X = X[..., np.newaxis] 
    return X

# preprocess y data
def preprocess_y_data(data):
    feature_cols = data.columns[:-1] 
    y = data[feature_cols].to_numpy(dtype=np.float32)
    y = y / 96.0
    return y



#imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# load Data Avg. Area Income,House Age,Number of Rooms,Number of Bedrooms,Area Population,Price,Address
df = pd.read_csv("House_price.csv")

X = df[['Avg. Area Income', 'House Age', 'Number of Rooms', 'Number of Bedrooms', 'Area Population']].to_numpy()
Y = df[["Price"]].to_numpy()


# functions
def sigmoid(x: np.ndarray) -> np.ndarray:
    """A sigmoid function"""
    y = 1/(1+np.e**(-x))
    return y

def tanh(x: np.ndarray) -> np.ndarray:
    """This is a tanh function"""
    y = (np.e**(x) - np.e**(-x))/(np.e**(x)+np.e**(-x))
    return y

def loss(output: np.ndarray, Y: np.ndarray) -> int:
    mse = (sum((output - Y)**2)) / Y.shape[0]
    return mse

def forward_prop(X: np.ndarray, weights: list, biases: list, pre_acti: list, acti: list) -> tuple:
    pre_acti[1-1] = X @ weights[0] + biases[0]
    acti[1-1] = sigmoid(pre_acti[1-1])

    pre_acti[2-1] = acti[1-1] @ weights[1] + biases[1]
    acti[2-1] = sigmoid(pre_acti[2-1])

    pre_acti[3-1] = acti[2-1] @ weights[2] + biases[2]
    acti[3-1] = sigmoid(pre_acti[3-1])

    pre_acti[4-1] = acti[3-1] @ weights[3] + biases[3]
    acti[4-1] = sigmoid(pre_acti[4-1])

    pre_acti[5-1] = acti[4-1] @ weights[4] + biases[4]
    acti[5-1] = tanh(pre_acti[5-1])

    return (pre_acti, acti)

def back_prop(X: np.ndarray, weights: list, biases: list, pre_acti: list, acti: list) -> tuple:

    return (weights, biases)


# Preperation
X_mean = X.mean(axis=0)
X_std = X.std(axis=0)

Y_mean = Y.mean()
Y_std = Y.std()

X = (X - X_mean) / X_std
Y = (Y- Y_mean) / Y_std

# Initializing
m,n = X.shape
weights = [np.random.randn(n, 4), np.random.randn(4, 4), np.random.randn(4, 4), np.random.randn(4, 4), np.random.randn(4, 1)]
biases = [np.zeros((1,4)), np.zeros((1,4)), np.zeros((1,4)), np.zeros((1,4)), np.zeros((1, 1))]
pre_acti = [np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 1))]
acti = [np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 1))]

# Running
forward_prop(X, weights, biases, pre_acti, acti)
print(Y)
print(acti[-1])
print(loss(acti[-1], Y))

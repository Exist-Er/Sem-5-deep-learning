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

def loss(output: np.ndarray, Y: np.ndarray) -> float:
    mse = 2*(sum((output - Y)**2)) / Y.shape[0]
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
    acti[5-1] = np.tanh(pre_acti[5-1])

    return (pre_acti, acti)

def back_prop(X: np.ndarray, weights: list, biases: list, pre_acti: list, acti: list, eta: float) -> tuple:
    m,n = X.shape
    delta = [np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 1))]
    
    delta[-1] = (1/m)*(acti[-1]-Y) * (1-acti[-1]**2)
    delta[-2] = (delta[-1]@weights[-1].T) * acti[-2]*(1 - acti[-2])
    delta[-3] = (delta[-2]@weights[-2].T) * acti[-3]*(1 - acti[-3])
    delta[-4] = (delta[-3]@weights[-3].T) * acti[-4]*(1 - acti[-4])
    delta[-5] = (delta[-4]@weights[-4].T) * acti[-5]*(1 - acti[-5])


    weights[-1] = weights[-1] - eta * (acti[-2].T @ delta[-1])
    biases[-1] = biases[-1] - eta * (delta[-1].sum(axis=0))

    weights[-2] = weights[-2] - eta * (acti[-3].T @ delta[-2])
    biases[-2] = biases[-2] - eta * (delta[-2].sum(axis=0))

    weights[-3] = weights[-3] - eta * (acti[-4].T @ delta[-3])
    biases[-3] = biases[-3] - eta * (delta[-3].sum(axis=0))

    weights[-4] = weights[-4] - eta * (acti[-5].T @ delta[-4])
    biases[-4] = biases[-4] - eta * (delta[-4].sum(axis=0))

    weights[-5] = weights[-5] - eta * (X.T @ delta[-5])
    biases[-5] = biases[-5] - eta * (delta[-5].sum(axis=0))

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
# weights = [np.random.randn(n, 4), np.random.randn(4, 4), np.random.randn(4, 4), np.random.randn(4, 4), np.random.randn(4, 1)]
# biases = [np.zeros((1,4)), np.zeros((1,4)), np.zeros((1,4)), np.zeros((1,4)), np.zeros((1, 1))]
biases = [
    np.zeros((1,4)),
    np.zeros((1,4)),
    np.zeros((1,4)),
    np.zeros((1,4)),
    np.zeros((1,1))
]
weights = [
    np.random.randn(n, 4) * np.sqrt(2 / (n + 4)),
    np.random.randn(4, 4) * np.sqrt(2 / (4 + 4)),
    np.random.randn(4, 4) * np.sqrt(2 / (4 + 4)),
    np.random.randn(4, 4) * np.sqrt(2 / (4 + 4)),
    np.random.randn(4, 1) * np.sqrt(2 / (4 + 1))
]
pre_acti = [np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 1))]
acti = [np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 4)), np.zeros((m, 1))]
eta = 0.001

# Running
if __name__ == '__main__':

    lossLog = list()
    choice = 1
    pre_acti, acti = forward_prop(X, weights, biases, pre_acti, acti)
    lossLog.append(loss(acti[-1], Y))
    while choice:
        print("-"*64)
        print("\n1. Show Error")
        print("2. Back Propagate")
        print("3. Show Loss Plot")
        print("0. Exit")
        choice = input("\nEnter choice: ")
    
        if choice == '1':
            print("Loss =", lossLog[-1])

        elif choice == '2':
            try:
                epoch = int(input("Enter Number of epochs: "))
            except Exception:
                print("---not a valid number---")
                continue

            for i in range(epoch):
                weights, biases = back_prop(X, weights, biases, pre_acti, acti, eta)
                pre_acti, acti = forward_prop(X, weights, biases, pre_acti, acti)
                lossLog.append(loss(acti[-1], Y))

            print(f"Loss after {epoch} epochs:", lossLog[-1])

        elif choice == '3':
            plt.plot(list(range(len(lossLog))), lossLog)
            plt.xlabel("Epochs")
            plt.ylabel("loss")
            plt.title("Loss vs Iteration")
            plt.show()

        elif choice == '0':
            break
        else:
            print("---Invalid Choice---")
    
        input("\nPress Enter to continue")


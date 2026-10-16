# Logistic regresion

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# import data
df = pd.read_csv("Social_Network_Ads.csv")

df["Gender"] = df["Gender"].map(lambda x: 1 if x=="Male" else 0)


# Prepare data

X = df[["Gender", "Age", "EstimatedSalary"]].to_numpy()
Y = df ["Purchased"].to_numpy()
X[:, 1:] = (X[:, 1:] - X[:, 1:].mean(axis=0))/X[:, 1:].std(axis=0)

# define functions
def loss(w, b):
    y_pred = np.clip(sigmoid(X.dot(w) + b), eps, 1-eps)
    # Binary cross entropy loss
    loss = -np.mean( Y*np.log(y_pred) + (1-Y)*np.log(1 - y_pred))
    return loss

def sigmoid(z):
    p = 1/(1+np.e**(-z))
    
    return p

def gradient(w, b):
    p = np.clip(sigmoid(X.dot(w) + b), eps, 1-eps)

    # dL/dp * dp/dz = (-Y/p + (1-Y)/(1-p)) * p*(1-p) = p-Y
    delta = p-Y

    # dL/dz * dz/dw
    grad_w = (delta@X)/len(X)
    # dL/dz * dz/db
    grad_b = sum(delta)/len(X)

    return grad_w, grad_b


# Initialization
eps = 1e-15
w = np.zeros(3)
b = np.ones(1)
Epochs = 10000
Alpha = 1e-2


# Learning
loss_hist = list()
for i in range(Epochs):
    loss_hist.append(loss(w, b))
    grad_w, grad_b = gradient(w, b)
    w = w - Alpha*grad_w
    b = b - Alpha*grad_b


# Results

y_pred = (sigmoid(X.dot(w) + b) >= 0.5).astype(int) # as np.round() makes 0.5->0
TP = np.sum((Y==1) & (y_pred==1))
TN = np.sum((Y==0) & (y_pred==0))
FP = np.sum((Y==0) & (y_pred==1))
FN = np.sum((Y==1) & (y_pred==0))

accuracy = (TP + TN) / (TP+TN+FP+FN)
precision = TP / (TP+FP)
recall = TP / (TP+FN)
F1_score = 2*(precision*recall) / (precision+recall)

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", F1_score)

print("Confusion matrix:\n", [TN, FP],"\n",[FN, TP])


# Visualisation
plt.plot(list(range(Epochs)), loss_hist)
plt.xlabel("Epochs")
plt.ylabel("loss")
plt.title("Loss vs Iteration")
plt.show()

metrics = [accuracy, precision, recall, F1_score]
names = ["Accuracy", "Precision", "Recall", "F1"]

plt.bar(names, metrics)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Model Performance")
plt.show()

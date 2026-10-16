import numpy as np
import matplotlib.pyplot as plt

X = np.arange(0, 100)
m = len(X)
Y = X*5 + 10 + np.random.randint(-50, 50, size=m)

def error(c, b):
    return ((Y - (X*c+b))**2).sum()/m

def gradient(c, b):
    pred = X*c+b
    grad_c = (2/m)*((pred - Y)*X).sum()
    grad_b = (2/m)*(pred-Y).sum()
    return grad_c , grad_b

def gradient_descent(c, b, alpha, epoch):
    for i in range(epoch):
        print(f"Epoch {i}: error={error(c, b)}")
        grad_c, grad_b = gradient(c, b)
        c = c - alpha*grad_c
        b = b - alpha*grad_b
    return c, b

if __name__ == "__main__":
    print("Setting c=0, b=0")
    c = b = 0
    c, b = gradient_descent(c, b, 0.000001, 10000)
    print(f"final c = {c}")
    print(f"final b = {b}")
    
    plt.scatter(X, Y, c="b")
    a = np.arange(0, 100)
    y_pred = a*c + b
    plt.plot(a, y_pred, c="r")
    
    plt.show()

import numpy as np


class NeuralNetwork:

    def __init__(self):

        # 64 inputs -> 32 hidden -> 10 outputs

        self.W1 = np.random.randn(64, 32) * 0.01
        self.b1 = np.zeros((1, 32))

        self.W2 = np.random.randn(32, 10) * 0.01
        self.b2 = np.zeros((1, 10))

    def relu(self, x):
        return np.maximum(0, x)

    def softmax(self, x):

        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))

        return exp_x / np.sum(
            exp_x,
            axis=1,
            keepdims=True
        )

    def forward(self, X):

        self.Z1 = X @ self.W1 + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = self.softmax(self.Z2)

        return self.A2

    def backward(self, X, y_true):

        m = len(X)

        dZ2 = self.A2 - y_true

        dW2 = (self.A1.T @ dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        dA1 = dZ2 @ self.W2.T

        dZ1 = dA1 * (self.Z1 > 0)

        dW1 = (X.T @ dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        return dW1, db1, dW2, db2


    def update_parameters(
        self,
        dW1,
        db1,
        dW2,
        db2,
        learning_rate=0.01
    ):

        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
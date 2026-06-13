from sklearn.datasets import load_digits
from network import NeuralNetwork
import numpy as np

digits = load_digits()

X = digits.data / 16.0
y = digits.target


def one_hot(y):

    encoded = np.zeros((len(y), 10))
    encoded[np.arange(len(y)), y] = 1

    return encoded


def cross_entropy_loss(y_true, y_pred):

    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)

    return -np.sum(
        y_true * np.log(y_pred)
    ) / len(y_true)

def accuracy(y_true, predictions):

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    return np.mean(
        predicted_classes == y_true
    )

y_encoded = one_hot(y)

nn = NeuralNetwork()

epochs = 500

for epoch in range(epochs):

    predictions = nn.forward(X)

    loss = cross_entropy_loss(
        y_encoded,
        predictions
    )

    dW1, db1, dW2, db2 = nn.backward(
        X,
        y_encoded
    )

    nn.update_parameters(
        dW1,
        db1,
        dW2,
        db2,
        learning_rate=0.1
    )

    if epoch % 10 == 0:

        acc = accuracy(
            y,
            predictions
        )

        print(
            f"Epoch {epoch} | Loss: {loss:.4f} | Accuracy: {acc:.4f}"
        )
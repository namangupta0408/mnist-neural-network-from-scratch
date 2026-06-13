from sklearn.datasets import load_digits
from network import NeuralNetwork
import numpy as np

digits = load_digits()

X = digits.data / 16.0
y = digits.target

nn = NeuralNetwork()

sample_index = 0

prediction = nn.forward(
    X[sample_index:sample_index+1]
)

predicted_digit = np.argmax(
    prediction
)

print(
    f"Actual Digit: {y[sample_index]}"
)

print(
    f"Predicted Digit: {predicted_digit}"
)
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt

digits = load_digits()

plt.imshow(digits.images[0], cmap="gray")
plt.title(f"Label: {digits.target[0]}")
plt.show()
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split

def sigmoid(x):
    '''
        Compute the sigmoid activation function.
    '''
    y = 1/(1 + np.exp(-x))
    return y

class LogisticRegression:

    def __init__(self, lr:float = 0.05, n_iter:int = 1000):
        ''' 
            Initialize the Linear Regression model parameters.
            
            Args:
                lr (float): The learning rate used for gradient descent optimization. Defaults to 0.05.
                n_iterations (int): The number of iterations (epochs) to run the gradient descent. Defaults to 1000.
        '''
        self.lr = lr
        self.n_iter = n_iter
        self.bias = None
        self.weights = None

    def fit(self, X:np.ndarray, y:np.ndarray):
        """
        Trains the Logistic Regression model using Gradient Descent.

        Arguments:
            X (np.ndarray): The training features (n_samples, n_features).
            y (np.ndarray): The target labels (n_samples, 1).
        """
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iter):
            linear_model = np.dot(X, self.weights) + self.bias
            predicted = sigmoid(linear_model)

            dw = (1/n_samples) * np.dot(X.T, (predicted - y))
            db = (1/n_samples) * np.sum(predicted - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X:np.ndarray) -> np.ndarray:
        """
        Predicts the class labels for a given set of input features.

        Arguments:
            X (np.ndarray): The input features for prediction.

        Returns:
            np.ndarray: The predicted class labels (0 or 1).
        """
        linear_pred = np.dot(X, self.weights) + self.bias
        y_predicted = sigmoid(linear_pred)
        y_predicted_cls = [1 if i > 0.5 else 0 for i in y_predicted]
        
        return np.array(y_predicted_cls)

# Generate a synthetic dataset specifically for Logistic regression classification(binary).
X, y = datasets.make_classification(n_samples=1000, n_features=10,
    n_classes=2,            # Reduced to a binary classification problem
    n_informative=6,        # Increased informative features for clearer separation
    n_redundant=0,          # Eliminated redundant features
    n_clusters_per_class=1, # Reduced clusters to 1 for simpler linear boundaries
    random_state=1,
    flip_y=0.01)

# Split the dataset into training (80%) and testing (20%) sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# Function to compute the accuracy of predictions.
def accuracy(y_pred, y_true):
    acc = np.sum(y_pred == y_true) / len(y_true)
    return acc

# Initialize, train the model, and generate predictions on the test set.
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Display the final performance metrics.
accuracy_score = accuracy(y_pred, y_test)
print("Accuracy:", accuracy_score)

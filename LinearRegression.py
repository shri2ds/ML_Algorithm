import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split

class LinearRegression():

    def __init__(self, lr:float = 0.05, n_iterations:int = 1000):
        ''' 
            Initialize the Linear Regression model parameters.
            
            Args:
                lr (float): The learning rate used for gradient descent optimization. Defaults to 0.05.
                n_iterations (int): The number of iterations (epochs) to run the gradient descent. Defaults to 1000.
        '''
        self.lr = lr
        self.n_iter = n_iterations
        self.weights = None
        self.bias = None
        

    def fit(self, X, y):
        '''
            Trains the Linear Regression model using Gradient Descent.

            Initializes weights and bias, and then iteratively updates them
            to minimize the Mean Squared Error (MSE) loss function.

            Args:
                X (np.ndarray): The training feature matrix (shape: n_samples, n_features).
                y (np.ndarray): The target variable vector (shape: n_samples,).
            
            Returns:
                None: The function updates the model's self.weights and self.bias attributes.
        '''
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iter):
            y_pred = np.dot(X, self.weights) + self.bias

            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db 


    def predict(self, X):
        '''
            Predicts the target variable using the learned weights and bias.

            The prediction is calculated as: y = X * weights + bias.

            Args:
                X (np.ndarray): The feature matrix to make predictions on.

            Returns:
                np.ndarray: The approximated target values (y_approx).
        '''
        y_approx = np.dot(X, self.weights) + self.bias
        return y_approx


# Generate a synthetic dataset suitable for linear regression analysis.
X, y = datasets.make_regression(n_features=1, n_samples=1000, noise=0.2, shuffle=True)

# Split the dataset into training (80%) and testing (20%) sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# Function to compute the Mean Squared Error (MSE) loss.
def MSE(y_pred, y_true):
    mse = np.mean((y_pred - y_true)**2)
    return mse

# Function to compute the R-squared score.
def r2_score(y_pred, y_true):
    sst = np.sum((y_true - np.mean(y_true))**2)
    ssr = np.sum((y_true - y_pred)**2)
    r2_score = 1 - (ssr/sst)
    return r2_score

# Initialize, train the model, and generate predictions on the test set.
linear_regressor = LinearRegression()
linear_regressor.fit(X_train, y_train)
reg_pred = linear_regressor.predict(X_test)

# Evaluate the model's performance using MSE and R2 score.
mse_of_pred = MSE(reg_pred, y_test)
r2_score_of_pred = r2_score(reg_pred, y_test)

# Display the final performance metrics.
print(f"MSE is {mse_of_pred:.4f}")
print(f"R2 Score is {r2_score_of_pred:.4f}")

import json
import joblib
import numpy as np
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor

class UtilityModel:
    def __init__(self, json_file_path):
        self.data = self.initialize_data(json_file_path)

    def initialize_data(self, json_file_path):
        with open(json_file_path, 'r') as file:
            data = json.load(file)
        return data

    def neural_network(self, paths, model_type):
        if model_type == 0:
            model = LinearRegression()
        elif model_type == 1:
            model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
        elif model_type == 2:
            model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=5)
        elif model_type == 3:
            model = MLPRegressor(hidden_layer_sizes=(16,), max_iter=500, early_stopping=False)
        else:
            model = SVR(kernel='rbf', C=1.0, epsilon=0.1)

        y = np.array([])
        gamma = 0.95 

        for sublist in paths:
            length = len(sublist)
            if length == 0:
                continue

            exponents = np.arange(length)[::-1]
            
            val = np.power(gamma, exponents)
            y = np.append(y, val)

        flattened_paths = np.concatenate(paths)

        if len(flattened_paths) > 0:
            model.fit(flattened_paths, y)
            
        return model
    
    def save_model(self, trained_model, file_path):
        with open(file_path, 'wb') as file:
            joblib.dump(trained_model, file, protocol=5)

    def load_model(self, file_path):
        with open(file_path, 'rb') as file:
            selected_model = joblib.load(file_path)
        return selected_model
    


    


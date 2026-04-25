import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline as imbpipeline
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
# from imblearn.over_sampling import BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

from sklearn.inspection import permutation_importance
from sklearn.model_selection import learning_curve
from sklearn.metrics import accuracy_score, f1_score

class multiple_training_classification():
    def __init__(self, X_train, y_train, X_test, y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.methods = []
    
    def report(self):
        print(self.methods)
        for num, model in enumerate(self.models):
            print(self.methods[num])
            ypred = model.predict(self.X_test)

            # classification report
            print(classification_report(self.y_test, ypred))
        
            # confusion matrix
            cf_matrix = confusion_matrix(self.y_test, ypred)
            plt.figure(figsize=(5,3))
            sns.heatmap(cf_matrix, annot=True, annot_kws={"size": 15}, cmap="Spectral")
            plt.ylabel('True')
            plt.xlabel('Predicted')
            plt.show()

            # feature importance
            feature_importance = permutation_importance(model, self.X_test, self.y_test, n_repeats=5, scoring='f1_macro')
            features = np.array(self.X_train.columns)

            sorted_idx = feature_importance.importances_mean.argsort()
            plt.barh(features[sorted_idx], feature_importance.importances_mean[sorted_idx])
            plt.xlabel("Feature Importance")
            plt.tight_layout()
            plt.show()

            print("----------------------------------------------------")

    def plot_learning_curve(self):
        # Create subplots
        fig, axes = plt.subplots(1, 3, figsize=(18, 4))

        # Flatten axes for easy iteration
        axes = axes.flatten()

        # Plot learning curves for each model
        for idx, model in enumerate(self.models):
            train_sizes, train_scores, valid_scores = learning_curve(model, self.X_train, self.y_train, 
                                                            train_sizes=np.linspace(0.1, 1.0, 20), cv=2, scoring='accuracy')
            train_scores_mean = np.mean(train_scores, axis=1)
            valid_scores_mean = np.mean(valid_scores, axis=1)
            
            ax = axes[idx]  # Access subplot using a single index

            ax.plot(train_sizes, train_scores_mean, label="Train", linestyle='--')
            ax.plot(train_sizes, valid_scores_mean, label="Validation")
            ax.set_title(f"Learning Curves for Model {self.methods[idx]}")
            ax.set_xlabel("Training Examples")
            ax.set_ylabel("Accuracy")
            ax.legend()
            ax.grid(True)

        # Adjust layout
        plt.tight_layout()

        # Show plot
        plt.show()

    
    def comparison(self):

        # Initialize an empty list to collect results
        result_data = []

        for i, model in enumerate(self.models):
            y_pred = model.predict(self.X_test)

            # Compute metrics
            acc = accuracy_score(self.y_test, y_pred)
            f1_macro = f1_score(self.y_test, y_pred, average='macro')
            f1_weighted = f1_score(self.y_test, y_pred, average='weighted')

            # Append result for this model
            result_data.append([acc, f1_macro, f1_weighted])

        # Create a DataFrame with model names as index and metrics as columns
        self.df_result = pd.DataFrame(result_data, 
                                columns=['Accuracy', 'F1 Macro', 'F1 Weighted'],
                                index=self.methods)

        return self.df_result
        
    
    def model_Logistic(self):
        pipe_Logistic = imbpipeline([('down_sampling', RandomUnderSampler(random_state=2024)), 
                                  ('scaler', StandardScaler()), 
                                  ('Logistic', LogisticRegression(random_state=2024))])
        grid_params_Logistic = {'Logistic__C': [1, 2, 3, 4],
                                'Logistic__solver': ['newton-cg', 'lbfgs']}

        self.CV_Logistic = GridSearchCV(estimator = pipe_Logistic,
                                            param_grid = grid_params_Logistic,
                                            cv = 5, scoring='f1_macro', verbose=1, n_jobs=1)

        self.CV_Logistic.fit(self.X_train, self.y_train)
        print(self.CV_Logistic.best_score_)
        print(self.CV_Logistic.best_params_)
        return self.CV_Logistic
    
    def model_KNN(self):
        pipe_KNNclass = imbpipeline([('down_sampling', RandomUnderSampler(random_state=2024)),
                                  ('scaler', StandardScaler()),
                                  ('KNNclass', KNeighborsClassifier())]) 
        grid_params_KNNclass = {'KNNclass__n_neighbors': [i for i in range(1,7)]}

        self.CV_KNNclass = GridSearchCV(estimator = pipe_KNNclass,
                                            param_grid = grid_params_KNNclass,
                                            cv = 5, scoring='f1_macro', verbose=1)

        self.CV_KNNclass.fit(self.X_train, self.y_train)
        print(self.CV_KNNclass.best_score_)
        print(self.CV_KNNclass.best_params_)
        return self.CV_KNNclass

    def model_SVC(self):
        pipe_SVC = imbpipeline([('down_sampling', RandomUnderSampler(random_state=2024)),
                             ('scaler', StandardScaler()),
                             ('SVC', SVC())]) 
        grid_params_SVC = {'SVC__C': [i for i in range(1,30, 2)],
                            'SVC__kernel': ['linear', 'poly', 'rbf']}

        self.CV_SVC = GridSearchCV(estimator = pipe_SVC,
                                            param_grid = grid_params_SVC,
                                            cv = 3, scoring='f1_macro', verbose=1) # f1_macro, f1_micro, accuracy

        self.CV_SVC.fit(self.X_train, self.y_train)
        print(self.CV_SVC.best_score_)
        print(self.CV_SVC.best_params_)
        return self.CV_SVC

    
    def run(self):
        self.models = []
        
        self.methods = [method for method in dir(self) if callable(getattr(self, method)) 
                and (method.startswith("model"))] # choose all methods that start with 'model'
        print(self.methods)
        for method_name in self.methods:
            self.models += [getattr(self, method_name)()]
    
#-----------------------------------------------------------------------------------------------------------------------------------------------
from sklearn.decomposition import PCA
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error


from sklearn.preprocessing import OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin

class OneHot(BaseEstimator, TransformerMixin):
    def __init__(self, categorical_columns):
        self.categorical_columns = categorical_columns
        self.encoder = OneHotEncoder(handle_unknown='ignore') 
# handle_unknown='ignore': in fitting onehot on train, sometimes, some values exist only in train but not in test or validation
    
    def fit(self, X, y=None):
        self.encoder.fit(X[self.categorical_columns])
        return self
    
    def transform(self, X, y=None):
        encoded_columns = self.encoder.transform(X[self.categorical_columns])
        encoded_df = pd.DataFrame(encoded_columns.toarray(), columns=self.encoder.get_feature_names_out(self.categorical_columns))
        
        X = X.drop(columns=self.categorical_columns)
        X_encoded = pd.concat([X.reset_index(drop=True), encoded_df], axis=1)
        
        return X_encoded

# onehot, standard, model
# pca does not support sparse input. See TruncatedSVD for an alternative with sparse data.
# tested both pca and TruncatedSVD, not work

class multiple_training_regression():
    def __init__(self, X_train, y_train, X_test, y_test, cat_column):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.cat_column = cat_column
        self.methods = []
    
    def report(self):
        print(self.methods)
        value_table = []
        predictions_list = []
        for num, model in enumerate(self.models):
            print(self.methods[num])
            ypred = model.predict(self.X_test)

            r2 = r2_score(self.y_test, ypred)
            MAE = mean_absolute_error(self.y_test, ypred)
            MSE = mean_squared_error(self.y_test, ypred)
            RMSE = root_mean_squared_error(self.y_test, ypred)
            # print(f"R2 = {r2} \nMAE = {MAE} \nMSE = {MSE} \nRMSE = {RMSE}")
            value_table.append([round(r2, 2), round(MAE, 2), round(MSE, 2), round(RMSE, 2)])
            predictions_list.append((ypred, self.methods[num]))  # Store for later plotting
        
        # Show metrics table
        row_table = self.methods
        column_table = ['R2', 'MAE', 'MSE', 'RMSE']

        table = pd.DataFrame(value_table, columns=column_table, index=row_table)
        display(table)

        # Plot predicted vs true values
        yt = self.y_test.values.ravel()  # ensures it's a 1D NumPy array
        plt.figure(figsize=(8, 6))
        for ypred, method_name in predictions_list:
            plt.scatter(yt, ypred, alpha=0.5, label=method_name)

        plt.plot([yt.min(), yt.max()], [yt.min(), yt.max()], color='red', linestyle='--', label='Ideal')
        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
        plt.title('True vs Predicted Values')
        plt.axis('equal')  # Ensure same scale
        plt.xlim(yt.min(), yt.max())
        plt.ylim(yt.min(), yt.max())
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    def plot_learning_curve(self):
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 4))

        # Flatten axes for easy iteration
        axes = axes.flatten()

        # Plot learning curves for each model
        for idx, model in enumerate(self.models):
            train_sizes, train_scores, valid_scores = learning_curve(model, self.X_train, self.y_train, 
                                                            train_sizes=np.linspace(0.1, 1.0, 5), cv=2, scoring='r2')
            train_scores_mean = np.mean(train_scores, axis=1)
            valid_scores_mean = np.mean(valid_scores, axis=1)
            
            ax = axes[idx]  # Access subplot using a single index

            ax.plot(train_sizes, train_scores_mean, label="Train", linestyle='--')
            ax.plot(train_sizes, valid_scores_mean, label="Validation")
            ax.set_title(f"Learning Curves for Model {self.methods[idx]}")
            ax.set_xlabel("Training Examples")
            ax.set_ylabel("R2")
            ax.legend()
            ax.grid(True)

        # Adjust layout
        plt.tight_layout()

        # Show plot
        plt.show()
    
    def model_ridge(self):
        pipe_ridge = Pipeline([('one_hot_encoding', OneHot(categorical_columns=self.cat_column)),
                               ('scaler', StandardScaler()), 
                            #    ('pca', PCA()),
                            #    ('TSVD', TruncatedSVD(n_iter=7, random_state=2024)),
                               ('Ridge', Ridge(random_state=2024))])
        grid_params_ridge  = {'Ridge__alpha': [0.1, 1.0, 10.0],
                            #   'pca__n_components': [290, 300, 310, 315]
                            #   'TSVD__n_components': [290, 300, 310, 315],
                              }

        self.CV_Ridge = GridSearchCV(estimator = pipe_ridge,
                                            param_grid = grid_params_ridge,
                                            cv = 3, scoring='neg_root_mean_squared_error', verbose=1)

        self.CV_Ridge.fit(self.X_train, self.y_train)
        print(self.CV_Ridge.best_score_)
        print(self.CV_Ridge.best_params_)
        return self.CV_Ridge
    
    def model_lasso(self):
        pipe_lasso = Pipeline([('one_hot_encoding', OneHot(categorical_columns=self.cat_column)),
                               ('scaler', StandardScaler()), 
                               ('Lasso', Lasso(random_state=2024))])
        grid_params_lasso  = {'Lasso__alpha': [0.1, 1.0, 10.0]}

        self.CV_Lasso = GridSearchCV(estimator = pipe_lasso,
                                            param_grid = grid_params_lasso,
                                            cv = 3, scoring='neg_root_mean_squared_error', verbose=1)

        self.CV_Lasso.fit(self.X_train, self.y_train)
        print(self.CV_Lasso.best_score_)
        print(self.CV_Lasso.best_params_)
        return self.CV_Lasso
    
    def model_Polynomial(self):
        pipe_Polyreg = Pipeline([('one_hot_encoding', OneHot(categorical_columns=self.cat_column)),
                                 ('polyFeature', PolynomialFeatures()),
                                 ('scaler', StandardScaler()),
                                 ('Linereg', LinearRegression())])
        grid_params_Polyreg = {'polyFeature__degree': [2, 3]}

        self.CV_Polyreg = GridSearchCV(estimator = pipe_Polyreg,
                                            param_grid = grid_params_Polyreg,
                                            cv = 3, scoring='neg_root_mean_squared_error', verbose=1)

        self.CV_Polyreg.fit(self.X_train, self.y_train)
        print(self.CV_Polyreg.best_score_)
        print(self.CV_Polyreg.best_params_)
        return self.CV_Polyreg
    
    def model_KNNreg(self):
    
        pipe_KNNreg = Pipeline([('one_hot_encoding', OneHot(categorical_columns=self.cat_column)),
                                ('scaler', StandardScaler()),
                                ('knnreg', KNeighborsRegressor())])
        grid_params_KNNreg = {'knnreg__n_neighbors': [*range(1,9)]}

        self.CV_KNNreg = GridSearchCV(estimator = pipe_KNNreg,
                                            param_grid = grid_params_KNNreg, scoring='neg_root_mean_squared_error',
                                            cv = 5, verbose=1)

        self.CV_KNNreg.fit(self.X_train, self.y_train)
        print(self.CV_KNNreg.best_score_)
        print(self.CV_KNNreg.best_params_)
        return self.CV_KNNreg

    def model_SVR(self):
        pipe_SVR = Pipeline([('one_hot_encoding', OneHot(categorical_columns=self.cat_column)),
                             ('scaler', StandardScaler()),
                             ('svr', SVR())])
        grid_params_SVR = {'svr__C': [0.1, 1],
                           'svr__epsilon': [0.1, 0.5]}

        self.CV_SVR = GridSearchCV(estimator = pipe_SVR,
                                            param_grid = grid_params_SVR, scoring='neg_root_mean_squared_error',
                                            cv = 3, verbose=1)

        self.CV_SVR.fit(self.X_train, self.y_train)
        print(self.CV_SVR.best_score_)
        print(self.CV_SVR.best_params_)
        return self.CV_SVR

    
    def run(self):
        self.models = []
        self.methods = [method for method in dir(self) if callable(getattr(self, method)) 
                and (method.startswith("model"))] # choose all methods that start with 'model'
        print(self.methods)
        for method_name in self.methods:
            self.models += [getattr(self, method_name)()]
    
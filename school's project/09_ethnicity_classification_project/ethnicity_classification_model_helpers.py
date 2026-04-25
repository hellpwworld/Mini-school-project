from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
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
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from xgboost.sklearn import XGBClassifier
from lightgbm import LGBMClassifier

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

            # confusion matrix (expanded size for 23x23 class)
            cf_matrix = confusion_matrix(self.y_test, ypred)
            plt.figure(figsize=(40, 50))  # EXPANDED for large matrix
            sns.heatmap(cf_matrix, annot=True, fmt="d", annot_kws={"size": 3},
                        cmap="Spectral", cbar=True, square=True)
            plt.title(f'Confusion Matrix: {self.methods[num]}')
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.xticks(
                ticks=np.arange(cf_matrix.shape[1]),
                labels=np.arange(cf_matrix.shape[1]),
                rotation=45,
                fontsize=3
            )
            plt.yticks(
                ticks=np.arange(cf_matrix.shape[0]),
                labels=np.arange(cf_matrix.shape[0]),
                rotation=0,
                fontsize=3
            )
            plt.tight_layout()
            plt.show()

            # feature importance (improved layout)
            try:
                feature_importance = permutation_importance(
                    model, self.X_test, self.y_test,
                    n_repeats=5, scoring='f1_macro'
                )
                features = np.array(self.X_train.columns)

                sorted_idx = feature_importance.importances_mean.argsort()
                top_n = min(25, len(sorted_idx))  # Show top 25
                sorted_idx = sorted_idx[-top_n:]

                plt.figure(figsize=(20, 16))
                plt.barh(features[sorted_idx], feature_importance.importances_mean[sorted_idx])
                plt.xlabel("Feature Importance")
                plt.title(f'Feature Importance: {self.methods[num]}')
                plt.yticks(fontsize=4)
                plt.tight_layout()
                plt.show()
            except Exception as e:
                print(f"Feature importance error for {self.methods[num]}: {e}")

            print("----------------------------------------------------")


    def plot_learning_curve(self):
        # Create subplots
        fig, axes = plt.subplots(3, 3, figsize=(30, 18)) #18,12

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
    
    def model_DT(self):
        pipe_Treeclass = imbpipeline([('down_sampling', RandomUnderSampler(random_state=2024)),
                                    ('Tree', DecisionTreeClassifier(random_state=2024))]) 

        grid_params_Treeclass = {'Tree__criterion' : ['gini', 'entropy'],
                                'Tree__max_depth': [i for i in range(1, 8)]}

        self.CV_Treeclass = GridSearchCV(estimator = pipe_Treeclass,
                                            param_grid = grid_params_Treeclass,
                                            cv = 5, scoring='f1_macro', verbose=1)

        self.CV_Treeclass.fit(self.X_train, self.y_train)
        print(self.CV_Treeclass.best_score_)
        print(self.CV_Treeclass.best_params_)
        return self.CV_Treeclass
    
    def model_RF(self):
        pipe_RFclass = imbpipeline([('down_sampling', RandomUnderSampler(random_state=2024)),
                                    ('RF', RandomForestClassifier(random_state=2024))]) 

        grid_params_RFclass = {'RF__n_estimators' : [70, 100, 130],
                                'RF__criterion' : ['gini', 'entropy'],
                                'RF__max_depth': [i for i in range(1, 8)]}

        self.CV_RFclass = GridSearchCV(estimator = pipe_RFclass,
                                            param_grid = grid_params_RFclass,
                                            cv = 5, scoring='f1_macro', verbose=1)

        self.CV_RFclass.fit(self.X_train, self.y_train)
        print(self.CV_RFclass.best_score_)
        print(self.CV_RFclass.best_params_)
        return self.CV_RFclass

    def model_Gradboost(self):
        pipe_Gradclass = imbpipeline([('down_sampling', RandomUnderSampler(random_state=2024)),
                                    ('Grad', GradientBoostingClassifier(random_state=2024))]) 

        grid_params_Gradclass = {'Grad__n_estimators' : [70, 100, 130],
                                'Grad__criterion' : ['friedman_mse', 'squared_error'],
                                'Grad__max_depth': [i for i in range(1, 8)]}

        self.CV_Gradclass = GridSearchCV(estimator = pipe_Gradclass,
                                            param_grid = grid_params_Gradclass,
                                            cv = 5, scoring='f1_macro', verbose=1)

        self.CV_Gradclass.fit(self.X_train, self.y_train)
        print(self.CV_Gradclass.best_score_)
        print(self.CV_Gradclass.best_params_)
        return self.CV_Gradclass


    def model_LightGBM(self):
        pipe_LGBclass = imbpipeline([('down_sampling', RandomUnderSampler(random_state=2024)),
                                     ('LGB', LGBMClassifier(random_state=2024, verbosity=-1))]) 

        grid_params_LGBclass= {'LGB__reg_lambda' : [1, 2, 3],
                                    'LGB__max_depth' : [i for i in range(1, 8)],
                                    'LGB__learning_rate' : [0.01, 0.1, 1]}

        self.CV_LGBclass = GridSearchCV(estimator = pipe_LGBclass,
                                            param_grid = grid_params_LGBclass,
                                            cv = 5, scoring='f1_macro', verbose=1)

        self.CV_LGBclass.fit(self.X_train, self.y_train)
        print(self.CV_LGBclass.best_score_)
        print(self.CV_LGBclass.best_params_)
        return self.CV_LGBclass

    def train(self):
        self.fitted_models = []
        for name, model in self.models:
            model.fit(self.X_train, self.y_train)
            self.fitted_models.append(model)
            self.methods.append(name)
        self.models = self.fitted_models

    def run(self):
        self.models = [
            ('Naive Bayes', GaussianNB()),
            ('MLP', MLPClassifier(max_iter=500)),
            ('QDA', QuadraticDiscriminantAnalysis()),
]
        
        self.methods = [method for method in dir(self) if callable(getattr(self, method)) 
                and (method.startswith("model"))] # choose all methods that start with 'model'
        print(self.methods)
        for method_name in self.methods:
            self.models += [getattr(self, method_name)()]
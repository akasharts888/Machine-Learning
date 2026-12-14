import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score


class CategoricalNaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Smoothing factor (Laplace smoothing)
        self.classes = None
        self.class_priors = {}
        # Nested dict structure: self.likelihoods[class][feature_index][category_value] = probability
        self.likelihoods = {}
    
    def fit(self,X,y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        # print("Classes : ",self.classes)
        for c in self.classes:
            X_c = X[y == c]
            # print("Y : ",y)
            # print("c : ",c)
            n_samples_c = X_c.shape[0]
            # print(n_samples_c)
            # 1. Prior probability: P(c)
            self.class_priors[c] = n_samples_c / n_samples

            # print(self.class_priors)

            self.likelihoods[c] = {}
            for feature_idx in range(n_features):
                self.likelihoods[c][feature_idx] = {}
                
                # Get unique categories across the entire dataset for this feature
                all_categories = np.unique(X[:, feature_idx])

                # print(all_categories)
                
                # Count occurrences within this specific class
                feature_values_c = X_c[:, feature_idx]
                # print(feature_values_c, f"{feature_idx} and feature :",X_c[feature_idx])
                
                for cat in all_categories:
                    count_cat_c = np.sum(feature_values_c == cat)
                    
                    # 2. Likelihood with Laplace Smoothing: P(x_i | c)
                    # (count + alpha) / (total samples in class + alpha * number of unique categories)
                    smoothed_prob = (count_cat_c + self.alpha) / (n_samples_c + self.alpha * len(all_categories))
                    # prob = count_cat_c / n_samples_c
                    self.likelihoods[c][feature_idx][cat] = smoothed_prob
                    # self.likelihoods[c][feature_idx][cat] = prob
    
    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_single(x) for x in X])

    # def _predict_single(self, x):
    #     posteriors = {}

    #     for c in self.classes:
    #         # Start directly with the class prior probability
    #         posterior = self.class_priors[c]
            
    #         for feature_idx, cat_value in enumerate(x):
    #             # Look up the precomputed probability. If an unseen category appears, 
    #             # default to a very tiny probability so it doesn't break.
    #             prob = self.likelihoods[c][feature_idx].get(cat_value, 1e-9)
    #             # Multiply probabilities instead of adding logs
    #             posterior *= prob
                
    #         posteriors[c] = posterior

    #     # Return the class that achieved the maximum posterior score
    #     return max(posteriors, key=posteriors.get)

    def _predict_single(self, x):
        posteriors = {}

        for c in self.classes:
            # Use log probabilities to prevent numerical underflow
            log_posterior = np.log(self.class_priors[c])
            
            for feature_idx, cat_value in enumerate(x):
                # Look up the precomputed probability. If an unseen category appears, 
                # default to a very tiny probability so it doesn't break.
                prob = self.likelihoods[c][feature_idx].get(cat_value, 1e-9)
                log_posterior += np.log(prob)
                
            posteriors[c] = log_posterior

        # Return the class that achieved the maximum log-posterior score
        return max(posteriors, key=posteriors.get)


class GausianNaiveBayes:
    def __init__(self):
        self.classes = None
        self.class_priors = None
        self.means = None
        self.variances = None

    # Fit the model to the training data
    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.calculate_prior_probabilties(y)
        self.calculate_mean_variance(X, y)
    
    # Calculate Prior Probabilities
    def calculate_prior_probabilties(self, y):
        n_samples = len(y)
        self.classes, counts = np.unique(y, return_counts=True)
        self.class_priors = {c: count / n_samples for c, count in zip(self.classes, counts)}

    # Find Mean and Variance for each class
    def calculate_mean_variance(self, X, y):
        self.means = {}
        self.variances = {}
        for c in self.classes:
            X_c = X[y == c]
            self.means[c] = np.mean(X_c, axis=0)
            self.variances[c] = np.var(X_c, axis=0)


    # Calculate Gaussian Probability Density Function
    def gaussian_pdf(self, x, mean, variance):
        exponent = np.exp(-((x - mean) ** 2) / (2 * variance))
        return (1 / np.sqrt(2 * np.pi * variance)) * exponent


    # Caculate Posterior Probabilities
    def calculate_posterior_probabilities(self, x):
        posteriors = {}
        for c in self.classes:
            prior = self.class_priors[c]
            likelihood = np.prod(self.gaussian_pdf(x, self.means[c], self.variances[c]))
            posteriors[c] = prior * likelihood
        return posteriors

    # predict for given input data
    def predict(self, X):
        X = np.asarray(X)
        predictions = []
        for x in X:
            posteriors = self.calculate_posterior_probabilities(x)
            predicted_class = max(posteriors, key=posteriors.get)
            predictions.append(predicted_class)
        return np.array(predictions)
    
if __name__ == "__main__":
    
    df = pd.read_csv('/Users/akashsharma/Documents/Study/ML_Concepts/Titanic-Dataset.csv')

    columns_to_drop = ["PassengerId","Name","Ticket","Cabin","Embarked"]
    data_clean = df.drop(columns=columns_to_drop,axis=1)

    le = LabelEncoder()
    data_clean["Sex"] = le.fit_transform(data_clean["Sex"])
    data_clean = data_clean.fillna(data_clean["Age"].mean())

    X = data_clean[['Pclass','Sex','SibSp', 'Parch']]
    X_1 = data_clean[['Pclass','Sex','SibSp', 'Parch','Age','Fare']]
    # X = data_clean[['Pclass','Sex','Age','SibSp', 'Parch', 'Fare']]
    y = data_clean["Survived"]

    # using the train test split function
    X_train, X_test,y_train, y_test = train_test_split(X,y ,
                                    random_state=104, 
                                    test_size=0.25, 
                                    shuffle=True)

    # new data split according to the new features
    X_train_1, X_test_1,y_train_1, y_test_1 = train_test_split(X_1,y ,
                                    random_state=104, 
                                    test_size=0.25, 
                                    shuffle=True)

    cnb = CategoricalNaiveBayes(alpha=1.0)
    gvb = GausianNaiveBayes()

    cnb.fit(X_train, y_train)
    gvb.fit(X_train_1, y_train_1)

    y_predict = cnb.predict(X_test)
    print(confusion_matrix(y_test,y_predict))
    print(accuracy_score(y_test,y_predict))


    y_predict_gvb = gvb.predict(X_test_1)
    print(confusion_matrix(y_test_1,y_predict_gvb))
    print(accuracy_score(y_test_1,y_predict_gvb))





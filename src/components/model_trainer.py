'''all training code and alg used and etc'''




# Import os module to create directories and manage file paths
import os

# Import sys to get detailed exception information
import sys

# Import numpy for numerical operations
import numpy as np

# Import pandas to create model comparison tables
import pandas as pd

# Import joblib indirectly through our utility function
# Import train_test_split is not needed because data is already split

# Import evaluation metrics for classification
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Import different Machine Learning algorithms

# Logistic Regression
from sklearn.linear_model import LogisticRegression

# Decision Tree
from sklearn.tree import DecisionTreeClassifier

# Random Forest
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)

# K-Nearest Neighbors
from sklearn.neighbors import KNeighborsClassifier

# Support Vector Machine
from sklearn.svm import SVC

# Import custom exception class
from src.exception import CustomException

# Import logger
from src.logger import logger

# Import utility function to save the trained model
from src.utils import save_object


# --------------------------------------------------
# CLASS 1: MODEL TRAINER CONFIGURATION
# --------------------------------------------------

class ModelTrainerConfig:

    def __init__(self):

        # Define the location where the best model will be saved
        self.trained_model_file_path = os.path.join(
            "artifacts", "model.pkl"
        )


# --------------------------------------------------
# CLASS 2: MODEL TRAINER
# --------------------------------------------------

class ModelTrainer:

    def __init__(self):

        # Create configuration object
        self.model_trainer_config = ModelTrainerConfig()

    # --------------------------------------------------
    # FUNCTION 1: DEFINE MULTIPLE ML ALGORITHMS
    # --------------------------------------------------

    def get_models(self):

        # Create a dictionary containing different ML algorithms
        models = {

            # Logistic Regression
            "Logistic Regression": LogisticRegression(
                max_iter=1000
            ),

            # Decision Tree
            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            # Random Forest
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

            # Gradient Boosting
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=42
            ),

            # AdaBoost
            "AdaBoost": AdaBoostClassifier(
                random_state=42
            ),

            # K-Nearest Neighbors
            "KNN": KNeighborsClassifier(
                n_neighbors=5
            ),

            # Support Vector Machine
            "SVM": SVC(
                kernel="rbf"
            ),

            # Extra Trees
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=100,
                random_state=42
            )

        }

        # Return all ML algorithms
        return models

    # --------------------------------------------------
    # FUNCTION 2: TRAIN AND EVALUATE MODELS
    # --------------------------------------------------

    def evaluate_models(self, X_train, y_train, X_test, y_test):

        try:

            # Get all available ML algorithms
            models = self.get_models()

            # Create an empty dictionary to store model scores
            model_report = {}

            # Create a variable to store the best model
            best_model = None

            # Store the best model name
            best_model_name = None

            # Initialize the best score with zero
            best_score = 0

            # Train and evaluate each algorithm one by one
            for model_name, model in models.items():

                logger.info(f"Training started: {model_name}")

                try:

                    # Some algorithms require dense input.
                    # Convert sparse input only for Gradient Boosting.
                    if model_name == "Gradient Boosting":
                        from scipy.sparse import issparse

                        if issparse(X_train):
                            X_train_model = X_train.toarray()
                            X_test_model = X_test.toarray()
                        else:
                            X_train_model = X_train
                            X_test_model = X_test

                    else:
                        # Other selected algorithms can work with sparse input
                        X_train_model = X_train
                        X_test_model = X_test

                    # Train the current ML algorithm
                    model.fit(X_train_model, y_train)

                    # Predict results using testing data
                    y_pred = model.predict(X_test_model)

                    # Calculate accuracy score
                    accuracy = accuracy_score(y_test, y_pred)

                    # Calculate weighted F1 score
                    f1 = f1_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0
                    )

                    # Store both scores for this model
                    model_report[model_name] = {
                        "Accuracy": accuracy,
                        "F1 Score": f1
                    }

                    # Print the current model's performance
                    print(f"\nModel: {model_name}")
                    print(f"Accuracy: {accuracy:.4f}")
                    print(f"F1 Score: {f1:.4f}")

                    # Select the model with the highest F1 score
                    if f1 > best_score:

                        # Update the best score
                        best_score = f1

                        # Store the best model
                        best_model = model

                        # Store the best model name
                        best_model_name = model_name

                    logger.info(f"Training completed: {model_name}")

                except Exception as model_error:

                    # Log an error if an individual model fails
                    logger.warning(
                        f"{model_name} failed: {model_error}"
                    )

            # Check whether at least one model was trained successfully
            if best_model is None:

                raise Exception(
                    "All machine learning models failed"
                )

            # Print the final classification report
            # Use the selected model's predictions
            if best_model_name == "Gradient Boosting":
                from scipy.sparse import issparse

                if issparse(X_test):
                    X_test_best = X_test.toarray()
                else:
                    X_test_best = X_test
            else:
                X_test_best = X_test

            best_predictions = best_model.predict(X_test_best)

            print("\nBest Model Classification Report:")
            print(
                classification_report(
                    y_test,
                    best_predictions,
                    zero_division=0
                )
            )

            # Return model comparison results and best model information
            return model_report, best_model, best_model_name, best_score

        except Exception as e:

            # Raise custom exception if evaluation fails
            raise CustomException(e, sys)

    # --------------------------------------------------
    # FUNCTION 3: INITIATE MODEL TRAINING
    # --------------------------------------------------

    def initiate_model_trainer(self, train_array, test_array):

        try:

            logger.info("Model Training Started")

            # Separate input features from target column
            # All columns except the last column are input features
            X_train = train_array[:, :-1]

            # Last column contains the training target values
            y_train = train_array[:, -1]

            # Separate testing input features
            X_test = test_array[:, :-1]

            # Last column contains the testing target values
            y_test = test_array[:, -1]

            # Train and evaluate all ML algorithms
            model_report, best_model, best_model_name, best_score = (
                self.evaluate_models(
                    X_train,
                    y_train,
                    X_test,
                    y_test
                )
            )

            # Print model comparison table
            print("\nModel Comparison:")

            comparison_df = pd.DataFrame(model_report).T

            print(comparison_df)

            # Print the best model name
            print("\nBest Model:", best_model_name)

            # Print the best model's F1 score
            print("Best F1 Score:", best_score)

            # Save the best model in the artifacts folder
            save_object(
                self.model_trainer_config.trained_model_file_path,
                best_model
            )

            logger.info(
                f"Best Model Saved: {best_model_name}"
            )

            logger.info("Model Training Completed")

            # Return the best model and its performance
            return best_model, best_model_name, best_score

        except Exception as e:

            # Log the error
            logger.error("Error occurred during Model Training")

            # Raise custom exception
            raise CustomException(e, sys)


















# Import Data Ingestion component
from src.components.data_ingestion import DataIngestion

# Import Data Transformation component
from src.components.data_transformation import DataTransformation

# Import Model Trainer component
from src.components.model_trainer import ModelTrainer


if __name__ == "__main__":

    # STEP 1: DATA INGESTION
    data_ingestion = DataIngestion()

    train_path, test_path = (
        data_ingestion.initiate_data_ingestion()
    )
# ==========================
    # STEP 2: DATA TRANSFORMATION
    data_transformation = DataTransformation()

    train_arr, test_arr, preprocessor_path = (
        data_transformation.initiate_data_transformation(
            train_path,
            test_path
        )
    )
    print("Data Transformation Completed!")

    print("Training data shape:", train_arr.shape)
    print("Testing data shape:", test_arr.shape)

    print("Preprocessor saved at:", preprocessor_path)
    # --------------------------------


    # STEP 3: MODEL TRAINING
    model_trainer = ModelTrainer()

    best_model, best_model_name, best_score = (
        model_trainer.initiate_model_trainer(
            train_arr,
            test_arr
        )
    )

    # Display final results
    print("\n========== FINAL RESULTS ==========")

    print("Best Model:", best_model_name)

    print("Best F1 Score:", best_score)

    print("Model Training Completed Successfully!")

# eppudu edi run chestee motham data_ingestion,data_transformation,model_trainer ani run avutai

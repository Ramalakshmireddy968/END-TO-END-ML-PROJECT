# '''after data_ingestion the data_transformation should done it will be happen here'''
# '''main perpose of data_tranfotmation is basical to do EDA,data cleanind and feature engineering converting catogarical features to numarical'''


# Import os module to create directories and manage file paths
import os

# Import sys to get detailed exception information
import sys

# Import pandas to read and manipulate datasets
import pandas as pd

# Import numpy for numerical operations
import numpy as np

# Import ColumnTransformer to apply different preprocessing
# operations to numerical and categorical columns
from sklearn.compose import ColumnTransformer

# Import SimpleImputer to handle missing values
from sklearn.impute import SimpleImputer

# Import OneHotEncoder to convert categorical data into numbers
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Import Pipeline to combine multiple preprocessing steps
from sklearn.pipeline import Pipeline

# Import joblib to save the preprocessing object
import joblib

# Import custom exception class
from src.exception import CustomException

# Import logger to maintain execution logs
from src.logger import logger


# This class stores all the file paths required for transformation
class DataTransformationConfig:

    def __init__(self):

        # Path where the preprocessing object will be saved
        self.preprocessor_obj_file_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )


# This class performs data preprocessing and transformation
class DataTransformation:

    def __init__(self):

        # Create an object of configuration class
        self.data_transformation_config = DataTransformationConfig()

    # This method creates the preprocessing object
    def get_data_transformer_object(self, dataframe):

        try:

            # Identify numerical columns
            numerical_columns = [
                "int64", "float64"
            ]
            numerical_features = dataframe.select_dtypes(
                include=numerical_columns
            ).columns.tolist()
            categorical_features = dataframe.select_dtypes(
                exclude=numerical_columns
            ).columns.tolist()

            # Create numerical preprocessing pipeline
            numerical_pipeline = Pipeline(

                steps=[

                    # Replace missing numerical values with median
                    ("imputer", SimpleImputer(strategy="median")),

                    # Scale numerical features
                    ("scaler", StandardScaler())

                ]

            )

            # Create categorical preprocessing pipeline
            categorical_pipeline = Pipeline(

                steps=[

                    # Replace missing categorical values with most frequent value
                    ("imputer", SimpleImputer(strategy="most_frequent")),

                    # Convert categorical values into numerical columns
                    ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),

                    # Scale encoded categorical features
                    ("scaler", StandardScaler(with_mean=False))

                ]

            )

            # Apply numerical and categorical pipelines separately
            preprocessor = ColumnTransformer(

                transformers=[

                    # Apply numerical pipeline to numerical columns
                    ("num_pipeline", numerical_pipeline,
                     numerical_features),

                    # Apply categorical pipeline to categorical columns
                    ("cat_pipeline", categorical_pipeline,
                     categorical_features)

                ]

            )

            # Return the complete preprocessing object
            return preprocessor

        except Exception as e:

            # Raise custom exception if preprocessing object creation fails
            raise CustomException(e, sys)

    # This method performs the complete data transformation
    def initiate_data_transformation(self, train_path, test_path):

        try:

            # Log the starting of data transformation
            logger.info("Data Transformation Started")

            # Read training dataset
            train_df = pd.read_csv(train_path)

            # Read testing dataset
            test_df = pd.read_csv(test_path)

            # Separate input features and target variable
            # Change "target" to your actual target column name
            target_column_name = "math_score"

            # Get training input features
            input_feature_train_df = train_df.drop(
                columns=[target_column_name]
            )

            # Get training target column
            target_feature_train_df = train_df[target_column_name]

            # Get testing input features
            input_feature_test_df = test_df.drop(
                columns=[target_column_name]
            )

            # Get testing target column
            target_feature_test_df = test_df[target_column_name]

            # Create preprocessing object
            preprocessing_obj = self.get_data_transformer_object(
                input_feature_train_df
            )

            # Fit preprocessing on training data and transform it
            input_feature_train_arr = preprocessing_obj.fit_transform(
                input_feature_train_df
            )

            # Transform testing data using training preprocessing
            input_feature_test_arr = preprocessing_obj.transform(
                input_feature_test_df
            )

            # Combine transformed features and target values
            train_arr = np.c_[
                input_feature_train_arr,
                np.array(target_feature_train_df)
            ]

            test_arr = np.c_[
                input_feature_test_arr,
                np.array(target_feature_test_df)
            ]

            # Create artifacts directory if it does not exist
            os.makedirs("artifacts", exist_ok=True)

            # Save preprocessing object for future predictions
            joblib.dump(
                preprocessing_obj,
                self.data_transformation_config.preprocessor_obj_file_path
            )

            # Log successful completion
            logger.info("Data Transformation Completed")

            # Return transformed training data, testing data,
            # and the saved preprocessing object path
            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:

            # Log the error
            logger.error("Error occurred during Data Transformation")

            # Raise custom exception with detailed error information
            raise CustomException(e, sys)



# ----------------------------------------
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation

if __name__ == "__main__":

    # Step 1: Perform data ingestion
    data_ingestion = DataIngestion()

    train_path, test_path = data_ingestion.initiate_data_ingestion()

    # Step 2: Perform data transformation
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

# eppudu edi run chestee both data_ingestion,data_transformation run avutai




# Import sys to get detailed exception information
import sys

# Import pandas to create a DataFrame
import pandas as pd

# Import os to manage file paths
import os

# Import CustomException to handle errors
from src.exception import CustomException

# Import logger to maintain execution logs
from src.logger import logger

# Import load_object function to load saved model and preprocessor
from src.utils import load_object


# --------------------------------------------------
# CLASS 1: CUSTOM DATA
# --------------------------------------------------

class CustomData:

    # Initialize the class with student details
    def __init__(
        self,
        gender: str,
        race_ethnicity: str,
        parental_level_of_education: str,
        lunch: str,
        test_preparation_course: str,
        reading_score: float,
        writing_score: float
    ):

        # Store gender
        self.gender = gender

        # Store race or ethnicity group
        self.race_ethnicity = race_ethnicity

        # Store parental education level
        self.parental_level_of_education = parental_level_of_education

        # Store lunch type
        self.lunch = lunch

        # Store test preparation status
        self.test_preparation_course = test_preparation_course

        # Store reading score
        self.reading_score = reading_score

        # Store writing score
        self.writing_score = writing_score
        

    # Convert student details into a Pandas DataFrame
    def get_data_as_data_frame(self):

        try:

            # Create a dictionary containing all input values
            custom_data_input_dict = {

                "gender": [self.gender],

                "race_ethnicity": [self.race_ethnicity],

                "parental_level_of_education": [
                    self.parental_level_of_education
                ],

                "lunch": [self.lunch],

                "test_preparation_course": [
                    self.test_preparation_course
                ],

                "reading_score": [self.reading_score],

                "writing_score": [self.writing_score]

            }

            # Convert dictionary into a DataFrame
            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:

            # Raise custom exception if DataFrame creation fails
            raise CustomException(e, sys)


# --------------------------------------------------
# CLASS 2: PREDICTION PIPELINE
# --------------------------------------------------

class PredictPipeline:

    # Initialize prediction pipeline
    def __init__(self):

        # Define path of the trained model
        self.model_path = os.path.join(
            "artifacts", "model.pkl"
        )

        # Define path of the preprocessing object
        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )

    # Generate prediction for new student data
    def predict(self, features):

        try:

            # Log prediction process starting
            logger.info("Prediction Pipeline Started")

            # Load the trained ML model
            model = load_object(self.model_path)

            # Load the saved preprocessing object
            preprocessor = load_object(self.preprocessor_path)
            #scaling the data
            # Transform new student input using the preprocessor
            data_scaled = preprocessor.transform(features)

            # Predict Mathematics Score using trained model
            prediction = model.predict(data_scaled)

            # Extract the predicted score
            predicted_score = float(prediction[0])

            # Keep the predicted score within 0 to 100
            predicted_score = max(
                0,
                min(100, predicted_score)
            )

            # Log successful prediction
            logger.info(
                f"Predicted Mathematics Score: {predicted_score}"
            )

            # Return the predicted score
            return predicted_score

        except Exception as e:

            # Log prediction error
            logger.error("Error occurred in Prediction Pipeline")

            # Raise custom exception
            raise CustomException(e, sys)

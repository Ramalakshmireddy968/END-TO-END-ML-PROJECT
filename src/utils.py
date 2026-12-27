'''here in this we write common function for complete project'''
# Import os module to work with file paths and directories
import os

# Import sys to get exception details
import sys

# Import joblib to save and load machine learning objects
import joblib

# Import yaml to read configuration files
# import yaml

# Import pandas to work with DataFrames
import pandas as pd

# Import CustomException to handle errors
from src.exception import CustomException

# Import logger to record project activities
from src.logger import logger


# --------------------------------------------------
# FUNCTION 1: SAVE OBJECT
# --------------------------------------------------

def save_object(file_path, obj):

    try:

        # Get the directory name from the given file path
        dir_path = os.path.dirname(file_path)

        # Create the directory if it does not exist
        os.makedirs(dir_path, exist_ok=True)

        # Save the given object using joblib
        joblib.dump(obj, file_path)

        # Log successful saving
        logger.info(f"Object saved successfully at: {file_path}")

    except Exception as e:

        # Raise custom exception if saving fails
        raise CustomException(e, sys)
    
    
# --------------------------------------------------
# FUNCTION 2: LOAD OBJECT
# --------------------------------------------------
# this comes form predict_pipeline file
# to load all pkl files
def load_object(file_path):

    try:

        # Check whether the file exists
        if not os.path.exists(file_path):

            # Raise an error if the file is missing
            raise FileNotFoundError(f"File not found: {file_path}")

        # Load the saved object using joblib
        obj = joblib.load(file_path)

        # Log successful loading
        logger.info(f"Object loaded successfully from: {file_path}")

        # Return the loaded object
        return obj

    except Exception as e:

        # Raise custom exception if loading fails
        raise CustomException(e, sys)



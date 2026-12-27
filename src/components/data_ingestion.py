'''## this will have all the code that something related to reading the data'''

'''like about train and test data'''

import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logger
# ---------------------------------------------
# -----------------------------------------------
# to run data DataTransformation
# from src.components.data_transformation import DataTransformation
# from src.components.data_transformation import DataTransformationConfig

# to run ModelTrainer
# from src.components.model_trainer import ModelTrainerConfig
# from src.components.model_trainer import ModelTrainer
# ==================================================
# ========================================================


class DataIngestionConfig:

    def __init__(self):
        self.train_data_path = os.path.join(
            "artifacts", "train.csv"
        )

        self.test_data_path = os.path.join(
            "artifacts", "test.csv"
        )

        self.raw_data_path = os.path.join(
            "artifacts", "data.csv"
        )


class DataIngestion:

    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):

        logger.info("Data Ingestion Started")

        try:
            # Read dataset
            df = pd.read_csv("notebook\data\stud.csv")

            logger.info("Dataset loaded successfully")

            # Create artifacts directory
            os.makedirs("artifacts", exist_ok=True)

            # Save raw dataset
            df.to_csv(
                self.ingestion_config.raw_data_path,
                index=False
            )

            logger.info("Raw dataset saved successfully")

            # Split dataset into training and testing data
            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42
            )

            # Save training dataset
            train_set.to_csv(
                self.ingestion_config.train_data_path,
                index=False
            )

            # Save testing dataset
            test_set.to_csv(
                self.ingestion_config.test_data_path,
                index=False
            )

            logger.info("Train and test datasets saved successfully")

            logger.info("Data Ingestion Completed")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            logger.error("Error occurred during Data Ingestion")

            raise CustomException(e, sys)
        
        # ---------------------
        # how to execute this file to know about any errors in it

from src.components.data_ingestion import DataIngestion

if __name__ == "__main__":

    obj = DataIngestion()

    train_data, test_data = obj.initiate_data_ingestion()
    # ==============================
    # data_transformation part
    # data_transformation=DataTransformation()
    # train_arr,test_arr,_=data_transformation.initiate_data_transformation(train_data,test_data)
    
    # modeltrainer part
    # modeltrainer=ModelTrainer()
    # print(modeltrainer.initiate_model_trainer(train_arr,test_arr))
    
    # =========================

    print("Training data:", train_data)
    print("Testing data:", test_data)
# '''
# End-to-End-ML-Project/
# │
# ├── artifacts/
# │   ├── data.csv
# │   ├── train.csv
# │   └── test.csv
# │
# ├── data/
# │   └── raw/
# │       └── dataset.csv
# │
# ├── src/
# │   ├── components/
# │   │   └── data_ingestion.py
# │   ├── exception.py
# │   └── logger.py
# │
# ├── main.py
# └── requirements.txt
# here for this artifactacts will create
# to run this open terminal and execute = python src\components\data_ingestion.py
# '''




'''used to create the web application using flask'''


# Import Flask to create the web application
from flask import Flask, render_template, request

# Import pandas to convert user input into a DataFrame
import pandas as pd

# Import os to check file paths
import os

# Import sys to handle exceptions
import sys

# Import utility function to load saved objects
from src.utils import load_object

# Import custom exception class
from src.exception import CustomException

# Import logger
from src.logger import logger
# import costum data
from src.pipeline.predict_pipeline import CustomData,PredictPipeline

# --------------------------------------------------
# STEP 1: CREATE FLASK APPLICATION
# --------------------------------------------------

# Create a Flask application object
application = Flask(__name__)
app=application\
    
# --------------------------------------------------
# STEP 3: HOME PAGE
# --------------------------------------------------

# Define the home page route
@app.route("/", methods=["GET"])
def index():

    # Display the HTML home page
    return render_template("index.html")


# --------------------------------------------------
# STEP 4: PREDICTION ROUTE
# --------------------------------------------------

# Define the prediction route
@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():
    if request.method=='GET':
        return render_template('home.html')
    # in hone.html the simple input data file to take will present
    else:
        # this class created in predict pipeline
        data=CustomData(
            gender=request.form.get('gender'),
            race_ethnicity=request.form.get('race_ethnicity'),
            # race_ethnicity=request.form.get('ethnicity'),
            parental_level_of_education=request.form.get('parental_level_of_education'),
            lunch=request.form.get('lunch'),
            test_preparation_course=request.form.get('test_preparation_course'),
            reading_score=float(request.form.get('reading_score')),
            writing_score=float(request.form.get('writing_score'))
            # reading_score=float(request.form.get('writing_score')),
            # writing_score=float(request.form.get('reading_score'))

        )
        # PRISENT IN PREDICRED_PIPELINE
        pred_df=data.get_data_as_data_frame()
        print(pred_df)
        print("Before Prediction")

        predict_pipeline=PredictPipeline()
        print("Mid Prediction")
        results=predict_pipeline.predict(pred_df)
        print("after Prediction")
        return render_template('home.html', results=results)
    

if __name__=="__main__":
    app.run(host="0.0.0.0")
    
    
# python app.py =to run      
# 127.0.0.1:5000  =for index.html
# 127.0.0.1:5000/predictdata =for home.html



from flask import Flask, request, render_template
import os, sys
from mlproject.exception import CustomException
from mlproject.logger import logging
from mlproject.utils import load_object, save_obj
from mlproject.pipeline.predict_pipeline import CustomData, PredictPipeline

app = Flask(__name__)

@app.route("/")  # This is the root route
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])  # Predict route accepts GET and POST
def predict_datapoint():
    try:
        if request.method == "GET":
            return render_template("home.html")
        else:
            data = CustomData(
                gender=request.form.get("gender"),
                race_ethnicity=request.form.get("race_ethnicity"),
                parental_level_of_education=request.form.get("parental_level_of_education"),
                lunch=request.form.get("lunch"),
                test_preparation_course=request.form.get("test_preparation_course"),
                reading_score=request.form.get("reading_score"),
                writing_score=request.form.get("writing_score")
            )

            data_frame = data.get_data_as_dataframe()
            predict_pipeline = PredictPipeline()
            result = predict_pipeline.predict_data(data_frame)

            return render_template("home.html", prediction=result[0])
    except Exception as e:
        logging.info(CustomException(e, sys))
        raise CustomException(e, sys)


if __name__ == "__main__":
    app.run(debug=True, port=5001)

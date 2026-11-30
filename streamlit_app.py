import streamlit as st
import requests
from scripts import s3
import pandas as pd

# test upload image method
# FPATH = "10_11-ML_Model_Serving_Over_REST_API_for_Production/images/pandas.jpg"
# url = s3.upload_img_2S3(
#     file_name=FPATH,
# )
# print(url)

BASE_API_URL = "http://127.0.0.1:8001/api/v1/"
HEADERS = {
    'Content-Type': 'application/json'
}

st.title('ML Model run with API on Streamlit')
# to run streamlit with upload file function, run the command:
# python -m streamlit run <app.py> --server.enableXsrfProtection false 

model = st.selectbox(
    "Select Model",
    [
        'Sentiment Classifier',
        'Pose Classifier [IMAGE/URL]'
    ]
)

if model == 'Sentiment Classifier':
    text = st.text_area(label="MOVIE REVIEW", placeholder="ENTER HERE")
    uid = st.text_input("ENTER USER ID (default: guest0)", "guest0")

    data = {
        "text": [text],
        "uid": uid,
    }
    model_api = "classify_sentiment"

if model == 'Pose Classifier [IMAGE/URL]':
    select_input_option = st.radio(
        "SELECT INPUT SOURCE",
        [
            "Local",
            "URL",
        ]
    )
    if select_input_option == "Local":
        # for file upload, the method is to upload the file to S3 and retrieve temporary URL
        image = st.file_uploader("UPLOAD IMAGE", type=["jpg", "jpeg", "png"])
        if image is not None:
            url = s3.upload_imgobj_2S3(
                fileobj=image,
                obj_name=image.name,
            )
        else:
            url = None
    else:
        url = st.text_input("IMG URL", placeholder="Enter valid image URL")

    uid = uid = st.text_input("ENTER USER ID (default: guest0)", "guest0")

    data = {
        "url": [url if url is not None else ""],
        "uid": uid,
    }
    model_api = "classify_pose"

if st.button("Predict"):
    with st.spinner("Predicting..."):
        response = requests.post(
            BASE_API_URL + model_api,
            headers=HEADERS,
            json=data, # automatically get converted to JSON format
        )
        output = response.json()
    st.subheader("NLP Prediction Results")

    # Model information
    col1, col2 = st.columns(2)

    col1.metric("Model", output['model_name'])
    col2.metric("Prediction Time", f"{output['pred_time']:.4f}s")

    # Prediction results
    st.markdown("### Predictions")

    if model == 'Sentiment Classifier':
        results_df = pd.DataFrame({
            "Text": output['text'],
            "Predicted Label": output['labels'],
            "Confidence Score": output['scores'],
        })
        st.dataframe(
            results_df,
            width='stretch',
            hide_index=True,
            column_config={
                "Text": st.column_config.TextColumn("Input Text", width="large"),
                "Predicted Label": st.column_config.TextColumn("Predicted Label"),
                "Confidence Score": st.column_config.ProgressColumn(
                    "Confidence",
                    min_value=0,
                    max_value=1,
                    format="%.2f"
                )
            }
        )
    else:
        results_df = pd.DataFrame({
            "URL": output['url'],
            "Predicted Label": output['labels'],
            "Confidence Score": output['scores'],
        })
        st.dataframe(
            results_df,
            width='stretch',
            hide_index=True,
            column_config={
                "URL": st.column_config.TextColumn("Input URL", width="large"),
                "Predicted Label": st.column_config.TextColumn("Predicted Label"),
                "Confidence Score": st.column_config.ProgressColumn(
                    "Confidence",
                    min_value=0,
                    max_value=1,
                    format="%.2f"
                )
            }
        )
# Tomato Plant Disease Detection API

This repository contains a deep learning model for detecting tomato plant diseases from leaf images, along with a local FastAPI-based inference server to test the model easily using Postman or any HTTP client.

## Project Structure
├── saved_models/               # Trained model will be saved here
├── training.py                 # Model training script
├── api/
│   ├── main.py                 # FastAPI inference server
├── test_images/                # (Optional) Put sample images here for testing
└── README.md

## 1. Model Training

### Step 1: Download the Dataset
Download the dataset from the following link:  
https://data.mendeley.com/datasets/zfv4jj7855/1

### Step 2: Extract and Place the Dataset
1. Extract the downloaded ZIP file.
2. Move the extracted folder (it should contain subfolders for each class) into the root directory of this project and rename it to `dataset` (or keep the original name and update the path in `training.py` accordingly).

### Step 3: Train the Model
python training.py

## 2. Running the API Locally (Inference Server)
   Prerequisites

- Python 3.8+
- Docker (optional but recommended if you use the Docker method)
- Postman (or any API testing tool like curl, Thunder Client, etc.)

1. Option A: Run with Python (Recommended)

    a. Install the required dependencies:Bashpip install fastapi uvicorn python-multipart torch torchvision pillow
    b. Navigate to the api folder:Bashcd api
    c. Start the FastAPI server:Bashpython main.pyorBashuvicorn main:app --reload --host 0.0.0.0 --port 8000The API will be available at:
        http://localhost:8000Open http://localhost:8000/docs in your browser to see the interactive Swagger UI.

Option B: Run with Docker (Alternative)

    a. Build the Docker image:Bashcd api
    b. docker build -t plant-disease-api .
    c. Run the container:Bashdocker run -p 8000:8000 plant-disease-api

2. Testing the Model with Postman

    a. Open Postman.
    b. Create a new POST request to:
        http://localhost:8000/predict
    c. Go to the Body tab → select form-data.
    d. Add a key named file:
    e. Hover over the key field → change type from Text to File.
    f. Click Select Files and upload any leaf image (JPG/PNG).
    g. Click Send.

3. Expected Response :
JSON{
  "predicted_class": "Tomato___Healthy",
  "confidence": 0.98
}
You can test with images from the test_images/ folder or any other plant leaf image.
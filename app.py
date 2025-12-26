from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import pickle
from typing import List

app = FastAPI(title="Demand Forecasting API", docs_url=None, redoc_url=None)

model = None
metadata = None


@app.on_event("startup")
def load_model():
    global model, metadata
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('model_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")


class PredictRequest(BaseModel):
    days: int = 30


class PredictResponse(BaseModel):
    predictions: List[dict]
    model_info: dict


@app.get("/", response_class=HTMLResponse)
def root():
    return """
    <html>
        <head>
            <title>Demand Forecasting API</title>
            <style>
                body { font-family: Arial; padding: 40px; background: #f5f5f5; }
                .container { max-width: 800px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
                h1 { color: #333; }
                .btn { display: inline-block; padding: 12px 24px; margin: 10px 5px; background: #007bff; color: white; text-decoration: none; border-radius: 5px; font-weight: bold; }
                .btn:hover { background: #0056b3; }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>📊 Demand Forecasting API</h1>
                <p>Status: <strong style="color: green;">Running</strong></p>
                <h2>Forecast Options:</h2>
                <div>
                    <a href="/predict?days=7" class="btn">7 Days Forecast</a>
                    <a href="/predict?days=30" class="btn">30 Days Forecast</a>
                    <a href="/predict?days=90" class="btn">90 Days Forecast</a>
                </div>
                <br>
                <div>
                    <a href="/model-info" class="btn" style="background: #28a745;">Model Info</a>
                </div>
            </div>
        </body>
    </html>
    """


@app.get("/model-info", response_class=HTMLResponse)
def model_info():
    if metadata is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    return f"""
    <html>
        <head>
            <style>
                body {{ font-family: Arial; padding: 40px; background: #f5f5f5; }}
                .container {{ max-width: 800px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
                table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                td {{ padding: 12px; border: 1px solid #ddd; }}
                td:first-child {{ background: #f8f9fa; font-weight: bold; width: 40%; }}
                .btn {{ display: inline-block; padding: 12px 24px; margin: 20px 0; background: #6c757d; color: white; text-decoration: none; border-radius: 5px; font-weight: bold; }}
                .btn:hover {{ background: #545b62; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Model Information</h1>
                <table>
                    <tr><td>Store ID</td><td>{metadata['store_id']}</td></tr>
                    <tr><td>Item ID</td><td>{metadata['item_id']}</td></tr>
                    <tr><td>Train Period</td><td>{metadata['train_period']}</td></tr>
                    <tr><td>Test Period</td><td>{metadata['test_period']}</td></tr>
                    <tr><td>MAE</td><td>{metadata['mae']:.2f} units</td></tr>
                    <tr><td>RMSE</td><td>{metadata['rmse']:.2f}</td></tr>
                </table>
                <a href="/" class="btn">← Back to Home</a>
            </div>
        </body>
    </html>
    """


@app.post("/predict", response_model=PredictResponse)
@app.get("/predict", response_class=HTMLResponse)
def predict(days: int = 30):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Create future dates
    future = model.make_future_dataframe(periods=days)
    forecast = model.predict(future)

    # Get only future predictions
    forecast = forecast.tail(days)

    # Build HTML table
    rows = ""
    for _, row in forecast.iterrows():
        rows += f"""
        <tr>
            <td>{row['ds'].date()}</td>
            <td>{row['yhat']:.2f}</td>
            <td>{row['yhat_lower']:.2f}</td>
            <td>{row['yhat_upper']:.2f}</td>
        </tr>
        """

    return f"""
    <html>
        <head>
            <style>
                body {{ font-family: Arial; padding: 40px; background: #f5f5f5; }}
                .container {{ max-width: 1000px; margin: 0 auto; background: white; padding: 40px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
                table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                th {{ background: #007bff; color: white; padding: 12px; text-align: left; }}
                td {{ padding: 10px; border: 1px solid #ddd; }}
                tr:nth-child(even) {{ background: #f8f9fa; }}
                .info {{ background: #e7f3ff; padding: 15px; border-radius: 5px; margin: 20px 0; }}
                .btn {{ display: inline-block; padding: 10px 20px; margin: 5px; background: #007bff; color: white; text-decoration: none; border-radius: 5px; font-size: 14px; }}
                .btn:hover {{ background: #0056b3; }}
                .btn-home {{ background: #6c757d; }}
                .btn-home:hover {{ background: #545b62; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Sales Forecast - Next {days} Days</h1>

                <div class="info">
                    <strong>Model Performance:</strong> MAE = {metadata['mae']:.2f}, RMSE = {metadata['rmse']:.2f}<br>
                    <strong>Store:</strong> {metadata['store_id']} | <strong>Item:</strong> {metadata['item_id']}
                </div>

                <table>
                    <thead>
                        <tr>
                            <th>Date</th>
                            <th>Predicted Sales</th>
                            <th>Lower Bound</th>
                            <th>Upper Bound</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows}
                    </tbody>
                </table>

                <div>
                    <strong>Try different periods:</strong><br><br>
                    <a href="/predict?days=7" class="btn">7 Days</a>
                    <a href="/predict?days=30" class="btn">30 Days</a>
                    <a href="/predict?days=90" class="btn">90 Days</a>
                </div>
                <br>
                <a href="/" class="btn btn-home">← Back to Home</a>
            </div>
        </body>
    </html>
    """


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
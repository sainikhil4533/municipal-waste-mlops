from fastapi.testclient import TestClient
from api.main import app

client=TestClient(app)
GOOD={"households_served":1200,"commercial_units":80,"days_since_collection":2,"previous_fill_level":55,"footfall_index":68,"recycling_participation":35,"rainfall":6.5,"public_event":0}

def test_valid_prediction():
    r=client.post("/predict",json=GOOD)
    assert r.status_code==200, r.text
    assert isinstance(r.json()["prediction"],float) and r.json()["unit"]=="cubic metres (m³)"
    assert client.get("/health").json()["model_loaded"] is True

def test_invalid_households_rejected():
    bad={**GOOD,"households_served":-1}
    assert client.post("/predict",json=bad).status_code==422

def test_invalid_recycling_rejected():
    bad={**GOOD,"recycling_participation":81}
    assert client.post("/predict",json=bad).status_code==422

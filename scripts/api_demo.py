"""Start the real local HTTP service and capture requests/responses as evidence."""
from pathlib import Path
import json, subprocess, sys, time
import httpx
ROOT=Path(__file__).resolve().parents[1]
if __name__=="__main__":
    proc=subprocess.Popen([sys.executable,"-m","uvicorn","api.main:app","--host","127.0.0.1","--port","8765"],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    evidence=[]
    try:
        client=httpx.Client(timeout=3)
        for _ in range(50):
            try: health=client.get("http://127.0.0.1:8765/health"); break
            except httpx.HTTPError: time.sleep(.2)
        evidence.append({"request":{"method":"GET","path":"/health"},"status_code":health.status_code,"response":health.json()})
        payloads=[{"households_served":1200,"commercial_units":80,"days_since_collection":2,"previous_fill_level":55,"footfall_index":68,"recycling_participation":35,"rainfall":6.5,"public_event":0},
                  {"households_served":2200,"commercial_units":210,"days_since_collection":4,"previous_fill_level":72,"footfall_index":93,"recycling_participation":22,"rainfall":18,"public_event":1},
                  {"households_served":-1,"commercial_units":80,"days_since_collection":2,"previous_fill_level":55,"footfall_index":68,"recycling_participation":35,"rainfall":6.5,"public_event":0}]
        for p in payloads:
            response=client.post("http://127.0.0.1:8765/predict",json=p)
            evidence.append({"request":{"method":"POST","path":"/predict","json":p},"status_code":response.status_code,"response":response.json()})
        (ROOT/"reports/api_demo.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
        print(json.dumps(evidence,indent=2))
    finally:
        proc.terminate(); proc.wait(timeout=10)

# Visit with Us - Wellness Tourism Package MLOps Pipeline

End-to-end MLOps pipeline that predicts whether a customer will purchase the Wellness Tourism Package.

| Folder | Contents |
|---|---|
| `data/` | Raw dataset `tourism.csv` and the registration record |
| `model_building/` | `data_register.py`, `prep.py`, `train.py` |
| `models/` | Best model + metrics, committed automatically by GitHub Actions |
| `deployment/` | Streamlit app, its `requirements.txt`, and a smoke test |
| `.github/workflows/pipeline.yml` | CI/CD pipeline: register → prepare → train → deployment check |

Run locally: `pip install -r requirements.txt` then run the three scripts in `model_building/` in order and `streamlit run deployment/app.py`.

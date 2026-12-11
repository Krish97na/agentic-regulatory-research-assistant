.PHONY: test app api lint

test:
	python -m pytest -v

app:
	streamlit run streamlit_app.py

api:
	uvicorn app.api.main:app --reload

lint:
	python -m compileall -q app streamlit_app.py

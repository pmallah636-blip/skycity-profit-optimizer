.PHONY: setup data train reports app test all
setup: ; pip install -r requirements.txt
data:  ; python make_data.py
train: ; python train.py all
reports: ; python make_reports.py
app:   ; streamlit run app.py
test:  ; pytest -q tests
all: data train reports test

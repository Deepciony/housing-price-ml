# Housing Price ML

ทำนายราคาบ้านจากชุดข้อมูล Boston Housing เทียบ 3 แบบ: Linear Regression (Ridge, Lasso, ElasticNet), Polynomial Regression และ Neural Network

## Run

```bash
pip install -r requirements.txt
python main.py             # เทียบทุกโมเดลบน terminal
streamlit run app.py       # dashboard
```

ครั้งแรกจะโหลดชุดข้อมูลมาเก็บเป็น `boston.csv` ถ้าไม่มี TensorFlow โปรแกรมจะข้าม Neural Network

บน Google Colab ให้วางโค้ดจาก `colab_pipeline.py` ใน cell เดียว

## Files

| ไฟล์ | หน้าที่ |
| --- | --- |
| `data_preparation.py` | โหลด ทำความสะอาด และสร้าง feature |
| `model_*.py` | แต่ละโมเดล และการประเมินผล |
| `docs/lectures/` | เอกสารประกอบการเรียน |

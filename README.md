# CVAT-like MVP (Camera + Auto-collect + Auto-train)

Параметры по твоему ТЗ:
- Автосбор: **100 кадров**, каждые **700 мс**, с **анти-дубликатом**
- После каждого сохранения разметки: **обучение YOLO 10 эпох** (в очереди, без параллельных запусков)

## Run
### Backend
```bat
cd backend
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m app.main
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

UI: http://127.0.0.1:5173


### Изменение
- Автосбор сохраняет **каждый кадр** и делает **авторазметку YOLO (bbox)** в `backend/data/datasets/ds1/labels`.


### Изменение
- Разметка для автосбора: на каждый собранный кадр копируется YOLO-разметка из последнего сохранённого «замороженного кадра».
- Обучение запускается 1 раз после завершения автосбора.

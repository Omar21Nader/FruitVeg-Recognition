# 🍎🥦 Fruits and Vegetables Recognition — Custom CNN (20 Classes)

A deep learning project that classifies **20 categories** (10 fruits + 10 vegetables) using a custom CNN built from scratch. **No transfer learning used.**

---

## 📥 How to Download the Dataset (Step by Step)

### Step 1 — Create Kaggle Account
Go to https://www.kaggle.com and sign up for free.

### Step 2 — Get API Token
Profile → Settings → API → **Create New Token** → downloads `kaggle.json`

### Step 3 — Install Kaggle CLI
```bash
pip install kaggle
```

### Step 4 — Place API Key
**Windows:**
```cmd
mkdir %USERPROFILE%\.kaggle
copy kaggle.json %USERPROFILE%\.kaggle\kaggle.json
```
**Linux/Mac:**
```bash
mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
```

### Step 5 — Download Dataset
```bash
kaggle datasets download -d kritikseth/fruit-and-vegetable-image-recognition
```

### Step 6 — Unzip
```bash
unzip fruit-and-vegetable-image-recognition.zip -d dataset/
```

Your folder must look like:
```
dataset/
├── train/
│   ├── apple/
│   ├── banana/
│   └── ... (all 36 folders — we select 20 automatically)
├── validation/
└── test/
```
> ⚠️ Keep ALL 36 class folders. The script automatically selects the 20 we need!

---

## 🚀 How to Run the Project

### Step 1 — Navigate to project folder
```powershell
cd "path\to\FruitVeg_Project_v2"
```

### Step 2 — Create virtual environment
```powershell
py -3.11 -m venv venv
venv\Scripts\activate
```

### Step 3 — Install dependencies
```powershell
pip install -r requirements.txt
```

### Step 4 — Place dataset
Make sure `dataset/` folder is inside the project root.

### Step 5 — Run training
```powershell
python fruit_vegetable_cnn.py
```

### Step 6 — Run Web App (after training finishes)
```powershell
copy trained_model.h5 Fruit_veg_webapp\trained_model.h5
cd Fruit_veg_webapp
streamlit run main.py
```
Open browser at: http://localhost:8501

---

## 🍎 Selected 20 Classes

| # | Fruits | # | Vegetables |
|---|--------|---|------------|
| 1 | Apple | 11 | Beetroot |
| 2 | Banana | 12 | Cabbage |
| 3 | Grapes | 13 | Carrot |
| 4 | Kiwi | 14 | Corn |
| 5 | Mango | 15 | Cucumber |
| 6 | Orange | 16 | Garlic |
| 7 | Pear | 17 | Onion |
| 8 | Pineapple | 18 | Potato |
| 9 | Pomegranate | 19 | Spinach |
| 10 | Watermelon | 20 | Tomato |

---

## 🧠 Model Architecture

```
Input (128×128×3)
   ↓
Conv2D(32) → BatchNorm → Conv2D(32) → MaxPool → Dropout(0.25)
   ↓
Conv2D(64) → BatchNorm → Conv2D(64) → MaxPool → Dropout(0.25)
   ↓
Conv2D(128) → BatchNorm → Conv2D(128) → MaxPool → Dropout(0.30)
   ↓
Conv2D(256) → BatchNorm → Conv2D(256) → MaxPool → Dropout(0.40)
   ↓
Dense(1024) → Dropout(0.5)
Dense(512)  → Dropout(0.4)
Dense(256)  → Dropout(0.3)
Dense(20, softmax)
```

---

## 📊 Expected Results

| Metric | Expected |
|--------|----------|
| Accuracy | 75-85% |
| Training time (CPU) | ~60-90 min |
| Epochs | up to 50 (Early Stopping) |

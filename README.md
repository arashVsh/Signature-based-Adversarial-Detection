This repository contains the **official reference implementation** of our  
**signature-based adversarial example detector**.

Instead of a single monolithic detector, we use an **ensemble of lightweight classifiers**
trained on **random neuron subsets (signatures)**, combined with:

✨ Randomized inference  
✨ Signature banks  
✨ Static & continual deployment modes  
✨ Plug-and-play adversarial attacks  

Designed for **robust, scalable, and modular adversarial detection research**.

---

# ⚙️ Quick Setup

## Create environment

### Option A — venv

```bash
python -m venv .venv
.\.venv\Scripts\activate        # Windows
# source .venv/bin/activate    # Linux / macOS
pip install -r requirements.txt
```



## Option B — conda
```bash
Create environment
conda create -n sigdet python=3.10
conda activate sigdet
pip install -r requirements.txt

```
# ▶️ Run the Project

Step 1 — Prepare clean sample indices (one time)
```bash
python findConfidentIndices.py
```
Step 2 — Run full pipeline (recommended)
```bash
python main_pipeline.py
```
This automatically:

generates adversarial samples

trains signature banks

evaluates the detector

Everything runs end-to-end.

🔄 Continual Mode (optional)
Edit main_pipeline.py:

In "script_list", enable:

"test_continual.py"

and disable the other scripts:

"attack.py", "train.py", and "test_static.py"



Then run:
```bash
python main_pipeline.py
```
🧪 Manual Execution (optional)
```bash
python attack.py

python train.py

python test_static.py

python test_continual.py
```
✅ Minimal Reproduction
```bash
pip install -r requirements.txt

python findConfidentIndices.py

python main_pipeline.py
```
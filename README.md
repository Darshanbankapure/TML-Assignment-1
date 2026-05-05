# Membership Inference Attack
Trustworthy Machine Learning 2026 - Team 067

## How to reproduce best result

### 1. Download data and model
wget https://huggingface.co/datasets/SprintML/tml26_task1/resolve/main/pub.pt
wget https://huggingface.co/datasets/SprintML/tml26_task1/resolve/main/priv.pt
wget https://huggingface.co/datasets/SprintML/tml26_task1/resolve/main/model.pt
wget https://huggingface.co/datasets/SprintML/tml26_task1/resolve/main/task_template.py

### 2. Install dependencies
pip install torch torchvision pandas scikit-learn

### 3. Add your API key in task_template.py
Replace YOUR_API_KEY_HERE with your actual API key

### 4. Run the attack
python3 task_template.py

This will generate submission.csv and automatically submit to the leaderboard.

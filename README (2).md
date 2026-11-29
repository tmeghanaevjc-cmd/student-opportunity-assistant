# 🎓 Student Opportunity Assistant

An AI-powered Q&A assistant that helps Indian B.Tech students with internships, hackathons, scholarships, resumes, GitHub portfolios and **spotting fake or paid-scam opportunities**.

Built for **CodeDia 2026** (NSoC x LPU) using **Adaption AI**.

## Problem
Indian engineering students rely on scattered Telegram channels, LinkedIn posts and blogs for opportunities. Much of that advice is inconsistent, and scams (fake internships asking for "security deposits", "guaranteed placement" academies) are common.

## Solution
1. **Dataset created with Adaption AI** (*Invent a Dataset*): 1,000 single-turn instruction pairs written for 2nd to 4th year B.Tech students, with constraints for accuracy, brevity and no invented dates or stipends.
2. **Quality evaluated by Adaption AI:** Quality Score **8.2 (Grade B)**, Diversity Score 0.63, 1,000 rows.
3. **Assistant app (Streamlit):** retrieves the most relevant answers from the dataset using TF-IDF similarity search.

## How Adaption AI is used
| Step | Adaption feature | Result |
|---|---|---|
| Generate training data | Adaptive Data → Invent a Dataset | 1,000 Q&A pairs |
| Quality check | Dataset evaluation | Score 8.2, Grade B |
| Visual analysis | Charts dashboard | Domain and quality breakdown |
| Model-ready data | Enhanced prompt/completion columns | Used as the app's knowledge base |

## Run locally
```bash
pip install streamlit pandas scikit-learn
streamlit run app.py
```
Keep `indian_btech_opportunity_qa.csv` in the same folder as `app.py`.

## Features
- Ask any question about internships, hackathons, scholarships, resumes or GitHub
- Top-N matching answers with match scores
- One-click example questions
- Reminder to verify deadlines on official websites

## Future work
- Train a small model on the dataset with Adaption AutoScientist
- Add live opportunity listings
- Add Telugu and Hindi support

## Tech stack
Python · Streamlit · scikit-learn · pandas · Adaption AI

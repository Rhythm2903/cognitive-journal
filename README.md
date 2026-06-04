# MindReframer

MindReframer is a free, open-source Streamlit CBT journal that helps identify common cognitive distortions, suggests reframing prompts, tracks mood, and shows simple analytics.

## Features

- Journal entry analysis for cognitive distortions
- Browser-based speech-to-text dictation using the free Web Speech API
- Rule-based and zero-shot ML detection with Hugging Face Transformers
- Mood tracking, journaling streaks, history, and analytics charts
- Local SQLite persistence
- CSV export

## Tech Stack

- Streamlit
- Python
- SQLite
- Hugging Face Transformers
- PyTorch
- NLTK
- Matplotlib, Seaborn, and Pandas
- Browser Web Speech API for speech-to-text

All listed technologies are free to use.

## Run Locally

```bash
python -m venv coenv
coenv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux, activate the environment with:

```bash
source coenv/bin/activate
```

## Streamlit Deployment

This project is ready for Streamlit deployment. Set the app entry point to:

```text
app.py
```

The SQLite database is created automatically at runtime as `mindreframer.db`. It is intentionally excluded from Git so private local journal data is not pushed to GitHub.

In Streamlit Community Cloud, choose your Python version from the app's **Advanced settings**. The dependency ranges in `requirements.txt` are kept compatible with newer Streamlit Cloud Python runtimes, including Python 3.14.

## Speech-To-Text Note

Dictation uses the browser's built-in Web Speech API, so it works best in Chrome or other browsers that support `SpeechRecognition` / `webkitSpeechRecognition`. No paid speech service is required.

## Privacy

Journal entries are stored in the local SQLite database created by the app runtime. Do not commit database files containing personal journal data.

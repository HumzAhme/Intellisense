# Install necessary libraries
!pip install pysrt pandas transformers nltk spacy feel-it textblob vaderSentiment pysentimiento matplotlib nltk wordcloud streamlit bertopic keybert pyngrok
!python -m spacy download en_core_web_sm
!pip install fpdf2 fpdf flask-cors pyngrok
!pip install --upgrade bertopic
!pip install -U bertopic
!pip install -U kaleido
!pip install -q git+https://github.com/openai/whisper.git
!pip install git+https://github.com/openai/whisper.git
# Install necessary libraries
!pip install pysrt pandas transformers nltk spacy feel-it textblob vaderSentiment pysentimiento matplotlib nltk wordcloud streamlit bertopic keybert pyngrok
!python -m spacy download en_core_web_sm

#  SRT, VTT, TXT, JSON DOWNLOADABLE TRANSCRIPTION
#  FLAGGED WORDS WITH CORRECT CONTEXT, CORRECT START END TIME, & DOWNLOADABLE CSV
#  THE CSV FILES AND PDF REPORT ORGANIZATION & AESTHETICS
#  TXT, VTT, TSV Files must be able to be directly passed, skipping the transcription translation part (SRT DONE)
#  user must be able to cancel the processing of files
#  in percentage, a line must show progress to user so he knows time left and trusts it has not crashed
#  this extensive code must be divided into component files rather than monolithic

#Latest

#  SRT, VTT, TXT, JSON DOWNLOADABLE TRANSCRIPTION
#  FLAGGED WORDS WITH CORRECT CONTEXT, CORRECT START END TIME, & DOWNLOADABLE CSV
#  THE CSV FILES AND PDF REPORT ORGANIZATION & AESTHETICS
#  TXT, VTT, TSV Files must be able to be directly passed, skipping the transcription translation part (SRT DONE)
#  user must be able to cancel the processing of files
#  in percentage, a line must show progress to user so he knows time left and trusts it has not crashed
#  this extensive code must be divided into component files rather than monolithic

#Latest


import os
import io
import time
import torch
import whisper
import warnings
import base64
import subprocess
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
from wordcloud import WordCloud
from fpdf import FPDF
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from pysentimiento import create_analyzer
from moviepy.editor import VideoFileClip
from pyngrok import ngrok
from collections import Counter
from sklearn.preprocessing import MinMaxScaler
from nltk.tokenize import word_tokenize, sent_tokenize
import nltk
import re
import spacy
import json
from bertopic import BERTopic
from umap import UMAP
from keybert import KeyBERT
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import textwrap
from math import pi
import scipy.cluster.hierarchy as sch
import plotly.graph_objects as go # Ensure plotly is imported
import pysrt # Import pysrt for SRT handling

# Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('vader_lexicon')

# Initialize spaCy for NER
nlp_ner = spacy.load("en_core_web_sm")
nlp = spacy.load("en_core_web_sm") # Another instance for the other code

# Initialize Flask App
app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'uploads' # Ensure Flask knows the upload folder


app.config['UPLOAD_FOLDER'] = os.path.join(os.getcwd(), 'uploads')



# Ngrok Setup
NGROK_AUTH_TOKEN = "2XhNBSMNtVv14YOUHKrfZWN3jxg_4GksJ3M2hNADbdhKjRw8y"
ngrok.set_auth_token(NGROK_AUTH_TOKEN)
try:
    public_url = ngrok.connect(5000).public_url
    print(f"Public ngrok URL: {public_url}")
except Exception as e:
    print(f"Error setting up ngrok: {e}")
    public_url = "Ngrok failed to start"

# Configuration
dirs = {
    'UPLOAD_FOLDER': 'uploads',
    'ALLOWED_EXTENSIONS': {'mp3', 'wav', 'mp4', 'avi', 'mov', 'mkv', 'srt'},
}
MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB
os.makedirs(dirs['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in dirs['ALLOWED_EXTENSIONS']

# Device for models
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load Whisper model
print("Loading Whisper model...")
whisper_model = whisper.load_model("base", device=device)
whisper_model.to(dtype=torch.float32)

# Advanced Sentiment & NER Models
print("Loading RoBERTa sentiment model...")
roberta_name = "cardiffnlp/twitter-roberta-base-sentiment"
roberta_tokenizer = AutoTokenizer.from_pretrained(roberta_name)
roberta_model = AutoModelForSequenceClassification.from_pretrained(roberta_name)
roberta_analyzer = pipeline(
    "text-classification",
    model=roberta_model,
    tokenizer=roberta_tokenizer,
    truncation=True,
    max_length=512,
    return_all_scores=True
)
roberta_labels = {"LABEL_0": "Negative", "LABEL_1": "Neutral", "LABEL_2": "Positive"}

print("Loading pysentimiento sentiment model...")
pysentimiento_analyzer = create_analyzer(task="sentiment", lang="en")

print("Loading emotion detection model...")
emotion_name = "bhadresh-savani/distilbert-base-uncased-emotion"
emotion_analyzer = pipeline(
    "text-classification",
    model=emotion_name,
    tokenizer=emotion_name,
    truncation=True,
    max_length=512,
    return_all_scores=True
)
emotion_labels_list = emotion_analyzer.model.config.id2label.values() # Get emotion labels dynamically

print("Loading Feel-It sentiment model...")
feelit_name = "MilaNLProc/feel-it-italian-sentiment"
feelit_analyzer = pipeline(
    "text-classification",
    model=feelit_name,
    tokenizer=feelit_name,
    truncation=True,
    max_length=512,
    return_all_scores=True
)

# KeyBERT Model
kw_model = KeyBERT()

# BERTopic Model
custom_umap = UMAP(n_neighbors=5, n_components=5, min_dist=0.1, metric='cosine', random_state=42)
topic_model = BERTopic(umap_model=custom_umap, min_topic_size=5, nr_topics='auto', calculate_probabilities=True)

# VADER Sentiment Analyzer
vader_analyzer = SentimentIntensityAnalyzer()

# Helper to clean text for analysis
def clean_text(text: str) -> str:
    cleaned = re.sub(r"[^\x00-\x7F]+", ' ', text)
    return re.sub(r"\s+", ' ', cleaned).strip()

# Load SRT file and extract text with timing
def load_srt(file_path):
    subs = pysrt.open(file_path)
    text_data = [{'start_time': sub.start.to_time(), 'end_time': sub.end.to_time(), 'text': sub.text} for sub in subs]
    return pd.DataFrame(text_data)

# Convert video to audio
def convert_video_to_audio(video_path: str) -> str:
    audio_path = os.path.splitext(video_path)[0] + ".wav"
    try:
        clip = VideoFileClip(video_path)
        clip.audio.write_audiofile(audio_path)
        clip.close()
        if os.path.getsize(audio_path) == 0:
            print(f"Error: Audio conversion resulted in an empty file: {audio_path}")
            return "" # Or raise an exception
        return audio_path
    except Exception as e:
        print(f"Error during video to audio conversion: {e}")
        return "" # Or raise an exception

# Transcription
class TranscriptionHandler:
    @staticmethod
    def transcribe_audio(path: str) -> dict:
        return whisper_model.transcribe(path, word_timestamps=True)



# import os
# from datetime import timedelta

# def _seconds_to_srt_timestamp(seconds: float) -> str:
#     """
#     Convert float seconds (e.g. 12.345) to SRT timestamp format 'HH:MM:SS,mmm'
#     """
#     td = timedelta(seconds=seconds)
#     total_seconds = int(td.total_seconds())
#     hours, remainder = divmod(total_seconds, 3600)
#     minutes, secs = divmod(remainder, 60)
#     milliseconds = int(td.microseconds / 1000)
#     return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"

# def write_transcript_files(filename_base: str, transcript: dict):
#     """
#     Given a base path (without extension) and whisper 'transcript' dict,
#     write out .txt, .srt, and .vtt versions.
#     """
#     txt_path = f"{filename_base}.txt"
#     srt_path = f"{filename_base}.srt"
#     vtt_path = f"{filename_base}.vtt"

#     # 1️⃣ Write plain text
#     with open(txt_path, 'w', encoding='utf-8') as f:
#         f.write(transcript.get('text', ''))

#     # 2️⃣ Write SRT
#     segments = transcript.get('segments', [])
#     with open(srt_path, 'w', encoding='utf-8') as f:
#         for idx, seg in enumerate(segments, start=1):
#             start = _seconds_to_srt_timestamp(seg['start'])
#             end   = _seconds_to_srt_timestamp(seg['end'])
#             f.write(f"{idx}\n{start} --> {end}\n{seg['text'].strip()}\n\n")

#     # 3️⃣ Write WebVTT (.vtt)
#     with open(vtt_path, 'w', encoding='utf-8') as f:
#         f.write("WEBVTT\n\n")
#         for idx, seg in enumerate(segments, start=1):
#             start = _seconds_to_srt_timestamp(seg['start']).replace(',', '.')
#             end   = _seconds_to_srt_timestamp(seg['end']).replace(',', '.')
#             f.write(f"{start} --> {end}\n{seg['text'].strip()}\n\n")

import os
import io
import base64
from datetime import timedelta, time as dtime  # import the concrete time type :contentReference[oaicite:0]{index=0}

def _seconds_to_srt_timestamp(seconds: float) -> str:
    """
    Convert float seconds (e.g. 12.345) to SRT timestamp 'HH:MM:SS,mmm'
    """
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    milliseconds = int(td.microseconds / 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"

def write_transcript_files(filename_base: str, transcript: dict):
    """
    Given a base path (without extension) and whisper 'transcript' dict,
    write out .txt, .srt, and .vtt versions.
    """
    txt_path = f"{filename_base}.txt"
    srt_path = f"{filename_base}.srt"
    vtt_path = f"{filename_base}.vtt"

    # 1️⃣ Write plain text
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(transcript.get('text', ''))

    # 2️⃣ Write SRT
    segments = transcript.get('segments', [])
    with open(srt_path, 'w', encoding='utf-8') as f:
        for idx, seg in enumerate(segments, start=1):
            # 2a. grab either Whisper keys or SRT loader keys :contentReference[oaicite:1]{index=1}
            start_obj = seg.get('start', seg.get('start_time'))
            end_obj   = seg.get('end',   seg.get('end_time'))

            # 2b. normalize to seconds (float)
            def to_secs(obj):
                if isinstance(obj, (int, float)):
                    return float(obj)
                if isinstance(obj, dtime):  # datetime.time :contentReference[oaicite:2]{index=2}
                    return obj.hour * 3600 + obj.minute * 60 + obj.second + obj.microsecond/1e6
                if isinstance(obj, dict) and '__seconds__' in obj:
                    return float(obj['__seconds__'])
                # fallback: unknown type → 0
                return 0.0

            start_sec = to_secs(start_obj)
            end_sec   = to_secs(end_obj)

            start_ts = _seconds_to_srt_timestamp(start_sec)
            end_ts   = _seconds_to_srt_timestamp(end_sec)

            f.write(f"{idx}\n{start_ts} --> {end_ts}\n{seg.get('text','').strip()}\n\n")

    # 3️⃣ Write WebVTT
    with open(vtt_path, 'w', encoding='utf-8') as f:
        f.write("WEBVTT\n\n")
        for seg in segments:
            start_obj = seg.get('start', seg.get('start_time'))
            end_obj   = seg.get('end',   seg.get('end_time'))
            start_sec = to_secs(start_obj)
            end_sec   = to_secs(end_obj)
            # replace comma with dot for VTT
            start_vtt = _seconds_to_srt_timestamp(start_sec).replace(',', '.')
            end_vtt   = _seconds_to_srt_timestamp(end_sec).replace(',', '.')
            f.write(f"{start_vtt} --> {end_vtt}\n{seg.get('text','').strip()}\n\n")





# Analysis
class AnalysisEngine:
    @staticmethod
    def analyze_sentiment(text: str) -> dict:
        cleaned = clean_text(text)
        # RoBERTa
        rob_res = roberta_analyzer(cleaned)
        best_rob = max(rob_res[0], key=lambda x: x['score'])
        rob_label = roberta_labels.get(best_rob['label'], best_rob['label'])
        rob_scores = {r['label']: r['score'] for r in rob_res[0]} # Get all scores

        # Pysentimiento
        pys_res = pysentimiento_analyzer.predict(cleaned)
        pys_scores = pys_res.probas  # Use pys_res.probas directly

        # Emotion
        emo_res = emotion_analyzer(cleaned)
        best_emo = max(emo_res[0], key=lambda x: x['score'])

        # Feel-It
        feel_res = feelit_analyzer(cleaned)
        best_feel = max(feel_res[0], key=lambda x: x['score'])
        feel_scores = {f['label']: f['score'] for f in feel_res[0]} # Get all Feel-It scores

        # NER
        ents = [{'text': e.text, 'label': e.label_} for e in nlp_ner(cleaned).ents]
        return {
            'roberta': {'label': rob_label, 'score': best_rob['score'], 'all_scores': rob_scores},
            'pysentimiento': {'label': pys_res.output, 'probas': pys_scores},
            'emotion': {'label': best_emo['label'], 'score': best_emo['score'], 'all_scores': {e['label']: e['score'] for e in emo_res[0]}},
            'feelit': {'label': best_feel['label'], 'score': best_feel['score'], 'all_scores': feel_scores},
            'entities': ents
        }









    # att (@)staticmethod
    # def flag_words(transcript_data, words: list) -> dict:
    #     results = []
    #     word_counts = Counter(word.lower() for word in words if word)

    #     if isinstance(transcript_data, str):
    #         for word in words:
    #             if not word:
    #                 continue
    #             word_lower = word.lower()
    #             for m in re.finditer(re.escape(word_lower), transcript_data.lower()):
    #                 start_index = m.start()
    #                 end_index = m.end()

    #                 # Extend context to a sentence
    #                 sentences = sent_tokenize(transcript_data)
    #                 context = ""
    #                 for sent in sentences:
    #                     if start_index >= transcript_data.find(sent) and end_index <= transcript_data.find(sent) + len(sent):
    #                         context = sent
    #                         break
    #                     elif word_lower in sent.lower(): # If the word is in the sentence
    #                         context = sent
    #                         break

    #                 results.append({
    #                     "Word": word,
    #                     "Start Time": None,
    #                     "End Time": None,
    #                     "Context": context.strip()
    #                 })
    #     elif isinstance(transcript_data, list): # Assuming list of dictionaries from SRT or Whisper segments
    #         for item in transcript_data:
    #             start_time = item.get('start')
    #             end_time = item.get('end')
    #             text = item.get('text', '')

    #             if isinstance(start_time, dict) and '__seconds__' in start_time:
    #                 start_time = start_time['__seconds__']
    #             if isinstance(end_time, dict) and '__seconds__' in end_time:
    #                 end_time = end_time['__seconds__']

    #             for word in words:
    #                 if not word:
    #                     continue
    #                 word_lower = word.lower()
    #                 for m in re.finditer(re.escape(word_lower), text.lower()):
    #                     match_start = m.start()
    #                     match_end = m.end()

    #                     # Extend context to the current segment's text
    #                     context_start = max(0, match_start - 10)
    #                     context_end = min(len(text), match_end + 10)
    #                     context = text[context_start:context_end]

    #                     results.append({
    #                         "Word": word,
    #                         "Start Time": start_time,
    #                         "End Time": end_time,
    #                         "Context": context.strip()
    #                     })
    #     return {"occurrences": results, "counts": {word: sum(1 for res in results if res['Word'].lower() == word.lower()) for word in word_counts}}






    @staticmethod
    def flag_words(transcript_data, words: list) -> dict:
        results = []
        word_counts = Counter(word.lower() for word in words if word)

        if isinstance(transcript_data, str):
            for word in words:
                if not word:
                    continue
                word_lower = word.lower()
                for m in re.finditer(re.escape(word_lower), transcript_data.lower()):
                    start_index = m.start()
                    end_index   = m.end()

                    # Extend context to a sentence
                    sentences = sent_tokenize(transcript_data)
                    context = ""
                    for sent in sentences:
                        if start_index >= transcript_data.find(sent) and end_index <= transcript_data.find(sent) + len(sent):
                            context = sent
                            break
                        elif word_lower in sent.lower():
                            context = sent
                            break

                    results.append({
                        "Word":      word,
                        "Start Time": None,
                        "End Time":   None,
                        "Context":    context.strip()
                    })

        elif isinstance(transcript_data, list):
            for item in transcript_data:
                # ←— change #1: fallback to 'start_time' if 'start' not present
        #        start_time = item.get('start') or item.get('start_time')  
                # ←— change #2: fallback to 'end_time' if 'end' not present
        #        end_time   = item.get('end')   or item.get('end_time')    
                start_time = item.get('start')
                end_time   = item.get('end')

                text = item.get('text', '')
  
                if isinstance(start_time, dict) and '__seconds__' in start_time:
                    start_time = start_time['__seconds__']
                if isinstance(end_time, dict) and '__seconds__' in end_time:
                    end_time = end_time['__seconds__']





                # ─── make times JSON-serializable ─────────────────────────────
                from datetime import time as _time  # at top of file is fine too
                if isinstance(start_time, _time):
                    start_time = start_time.isoformat()  # → "HH:MM:SS"
                if isinstance(end_time, _time):
                    end_time = end_time.isoformat()
                # ────────────────────────────────────────────────────────────────



                for word in words:
                    if not word:
                        continue
                    word_lower = word.lower()
                    for m in re.finditer(re.escape(word_lower), text.lower()):
                        match_start = m.start()
                        match_end   = m.end()

                        # Extend context to the current segment's text
                        context_start = max(0, match_start - 10)
                        context_end   = min(len(text), match_end + 10)
                        context       = text[context_start:context_end]

                        results.append({
                            "Word":       word,
                            #"Start Time": start_time,
                            #"End Time":   end_time,
                            "Start Time": start_time,  # now a string: "HH:MM:SS"
                            "End Time":   end_time,    # now a string
                            "Context":    context.strip()
                        })

        return {
            "occurrences": results,
            "counts":      {
                word: sum(1 for res in results if res['Word'].lower() == word.lower())
                for word in word_counts
            }
        }













    @staticmethod
    def analyze_sentiment_vader(text: str):
        """Analyzes sentiment using VADER and returns compound score and label."""
        vs = vader_analyzer.polarity_scores(text)
        compound = vs['compound']
        if compound >= 0.05:
            sentiment = 'Positive'
        elif compound <= -0.05:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
        return sentiment, compound

    @staticmethod
    def extract_keywords(text: str, top_n=10):
        keywords = kw_model.extract_keywords(text, keyphrase_ngram_range=(1, 2), stop_words='english', top_n=top_n)
        return [{"text": kw[0], "score": kw[1]} for kw in keywords]

    @staticmethod
    def perform_topic_modeling(texts: list):
        try:
            topics, probs = topic_model.fit_transform(texts)
            top_topics = topic_model.get_topic_info()
            topic_labels = {topic_id: topic_info['name'] for topic_id, topic_info in topic_model.topic_info.set_index('Topic').to_dict('index').items() if topic_id != -1}
            return top_topics.to_dict('records'), topic_labels
        except Exception as e:
            print(f"Error during topic modeling: {e}")
            return [], {}

# Visualization helpers
from nltk.corpus import stopwords  # Import stopwords correctly

def generate_wordcloud(text: str, title: str = "Word Cloud") -> str:
    wordcloud = WordCloud(width=800, height=400, background_color='white', stopwords=set(stopwords.words('english'))).generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.title(title, fontsize=16)
    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')

# def generate_bubble_chart(entity_counts: Counter, title: str = "Bubble Chart of Entity Types") -> str:
#     df = pd.DataFrame(entity_counts.items(), columns=['Entity', 'Count']).sort_values(by='Count', ascending=False).head(20)
#     plt.figure(figsize=(10, 8))
#     palette = sns.color_palette("viridis", n_colors=len(df))
#     plt.scatter(df['Entity'], df['Count'], s=df['Count'] * 50, alpha=0.6, c=palette) # 's' controls the size based on 'Count'
#     plt.xlabel("Entity Types") # X-axis label
#     plt.ylabel("Frequency")   # Y-axis label
#     plt.title(title)
#     plt.xticks(rotation=45, ha='right')
#     plt.tight_layout()
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png')
#     plt.close()
#     return base64.b64encode(buf.getvalue()).decode('utf-8')


import io
import base64
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MaxNLocator

def generate_bubble_chart(entity_counts: Counter,
                          title: str = "Bubble Chart of Entity Types") -> str:
    # Convert Counter to DataFrame
    df = (
        pd.DataFrame.from_dict(entity_counts, orient='index', columns=['Count'])
          .reset_index()
          .rename(columns={'index': 'EntityType'})
          .sort_values(by='Count', ascending=False)
    )

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    palette = sns.color_palette("viridis", n_colors=len(df))
    ax.scatter(
        df['EntityType'],
        df['Count'],
        s=df['Count'] * 50,    # bubble size ∝ frequency
        alpha=0.6,
        c=palette
    )

    # Labels & Title
    ax.set_xlabel("Entity Types")
    ax.set_ylabel("Frequency")
    ax.set_title(title)

    # Rotate x labels
    plt.xticks(rotation=45, ha='right')

    # Force integer y-axis ticks only :contentReference[oaicite:1]{index=1}
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()

    # Encode as PNG
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')








def generate_named_entity_wordcloud(text: str) -> str:
    doc = nlp(text)
    entities = [ent.text for ent in doc.ents]
    entity_counts = Counter(entities)
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(entity_counts)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.title("Named Entity Word Cloud", fontsize=16)
    plt.tight_layout(pad=0)
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def generate_named_entity_frequency(text: str, top_n=10) -> str:
    doc = nlp(text)
    entities = [ent.text for ent in doc.ents]
    entity_counts = Counter(entities).most_common(top_n)
    df = pd.DataFrame(entity_counts, columns=['Entity', 'Count'])
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Count', y='Entity', data=df, palette='viridis')
    plt.title(f"Top {top_n} Named Entity Frequencies")
    plt.xlabel("Frequency")
    plt.ylabel("Entity")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')

# def generate_emotion_heatmap(text: str) -> str:
#     cleaned = clean_text(text)
#     emo_res = emotion_analyzer(cleaned)
#     emotion_scores = {item['label']: item['score'] for item in emo_res[0]}
#     df = pd.DataFrame([emotion_scores])
#     plt.figure(figsize=(8, 6))
#     sns.heatmap(df, annot=True, cmap='YlGnBu', fmt=".2f", cbar=True, xticklabels=emotion_scores.keys(), yticklabels=['Emotion Score'])
#     plt.title("Emotion Score Heatmap")
#     plt.tight_layout()
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png')
#     plt.close()
#     return base64.b64encode(buf.getvalue()).decode('utf-8')

import io
import base64
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def generate_emotion_heatmap(text: str) -> str:
    # 1. Clean input
    cleaned = clean_text(text)

    # 2. Inference
    roberta_res = roberta_analyzer(cleaned)
    emotion_res = emotion_analyzer(cleaned)

    # 3. Extract labels & scores
    sentiment_labels = [roberta_labels[r['label']] for r in roberta_res[0]]
    sentiment_scores = [r['score'] for r in roberta_res[0]]
    emotion_labels   = [e['label'] for e in emotion_res[0]]
    emotion_scores   = [e['score'] for e in emotion_res[0]]

    # 4. Build outer-product matrix
    heatmap_matrix = np.outer(sentiment_scores, emotion_scores)

    # 5. Draw heatmap FIGURE
    fig, ax = plt.subplots(figsize=(12, 8))                          # create a dedicated Figure/Axes :contentReference[oaicite:2]{index=2}
    sns.heatmap(
        heatmap_matrix,
        annot=True, fmt=".2f",
        cmap="coolwarm",
        xticklabels=emotion_labels,
        yticklabels=sentiment_labels,
        ax=ax
    )                                                                 # render onto the Axes :contentReference[oaicite:3]{index=3}
    ax.set_title("Sentiment–Emotion Heatmap")
    ax.set_xlabel("Emotions")
    ax.set_ylabel("Sentiments")
    fig.tight_layout()                                                 # adjust padding :contentReference[oaicite:4]{index=4}

    # 6. Save heatmap to buffer BEFORE any new figure
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)                                                     # close this Figure to free memory :contentReference[oaicite:5]{index=5}

    # 7. (Optional) create a small blank spacer – but DO NOT overwrite buf
    # spacer_fig = plt.figure(figsize=(8, 1))
    # spacer_fig.tight_layout()
    # plt.close(spacer_fig)

    # 8. Return Base64-encoded PNG of the HEATMAP
    return base64.b64encode(buf.getvalue()).decode("utf-8")








def generate_ner_sentiment_sankey(text: str) -> str:
    doc = nlp(text)
    links = []
    nodes = set()
    entity_sentiments = []

    for ent in doc.ents:
        sentiment_result = AnalysisEngine.analyze_sentiment(ent.text)['roberta']
        entity_sentiments.append({'entity': ent.text, 'sentiment': sentiment_result['label']})
        nodes.add(ent.text)
        nodes.add(sentiment_result['label'])

    entity_list = list(nodes)
    entity_indices = {entity: i for i, entity in enumerate(entity_list)}
    for es in entity_sentiments:
        if es['entity'] in entity_indices and es['sentiment'] in entity_indices:
            links.append(dict(source=entity_indices[es['entity']], target=entity_indices[es['sentiment']], value=1))

    data = dict(
        type='sankey',
        node=dict(pad=15, thickness=20, line=dict(color='black', width=0.5), label=entity_list),
        link=dict(source=[l['source'] for l in links], target=[l['target'] for l in links], value=[l['value'] for l in links])
    )
    layout = dict(title_text="NER Sentiment Sankey Diagram", font_size=10)
    fig = go.Figure(data=[data], layout=layout)
    buf = io.BytesIO()
    fig.write_image(buf, format='png')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def generate_sentiment_over_time(text: str, chunk_size=500) -> str:
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    sentiments = [AnalysisEngine.analyze_sentiment(chunk)['roberta']['score'] for chunk in chunks]
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(sentiments)), sentiments, marker='o', linestyle='-', color='skyblue')
    plt.title("Sentiment Score Over Text Progression")
    plt.xlabel("Text Chunk")
    plt.ylabel("Sentiment Score (RoBERTa)")
    plt.grid(True)
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')












# def generate_emotion_over_time(text: str, chunk_size=500) -> str:
#     chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
#     emotion_data = {label: [] for label in emotion_analyzer.model.config.id2label.values()}
#     for chunk in chunks:
#         emo_res = emotion_analyzer(chunk)
#         for item in emo_res[0]:
#             emotion_data[item['label']].append(item['score'])

#     plt.figure(figsize=(12, 6))
#     for label, scores in emotion_data.items():
#         plt.plot(range(len(scores)), scores, label=label)
#     plt.title("Emotion Intensity Over Text Progression")
#     plt.xlabel("Text Chunk")
#     plt.ylabel("Emotion Intensity")
#     plt.legend()
#     plt.grid(True)
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png')
#     plt.close()
#     return base64.b64encode(buf.getvalue()).decode('utf-8')



# import io
# import base64
# import matplotlib.pyplot as plt
# import seaborn as sns

  # FOR ONLY ONE UPPER ONE GRAPH

# def generate_emotion_over_time(text: str, chunk_size: int = 500) -> str:
#     # 1️⃣ Split text into chunks
#     chunks = [text[i:i + chunk_size] 
#               for i in range(0, len(text), chunk_size)]

#     # 2️⃣ Collect emotion scores per chunk
#     emotion_labels = list(emotion_analyzer.model.config.id2label.values())
#     emotion_data = {label: [] for label in emotion_labels}
#     for chunk in chunks:
#         emo_res = emotion_analyzer(chunk)[0]
#         for item in emo_res:
#             emotion_data[item['label']].append(item['score'])

#     # 3️⃣ Prepare plotting
#     plt.figure(figsize=(12, 6))
    

#     # 4️⃣ Fetch a Set2 palette with one color per emotion
#     palette = sns.color_palette("Set2", n_colors=len(emotion_data))  # from matplotlib colormaps :contentReference[oaicite:0]{index=0}

#     # 5️⃣ Plot each emotion time series with its assigned color
#     for (label, scores), color in zip(emotion_data.items(), palette):
#         plt.plot(
#             range(len(scores)), 
#             scores, 
#             label=label, 
#             color=color, 
#             linewidth=2
#         )

#     # 6️⃣ Finalize aesthetics
#     plt.title("Emotion Intensity Over Text Progression")
#     plt.xlabel("Text Chunk")
#     plt.ylabel("Emotion Intensity")
#     plt.legend(title="Emotion")
#     plt.grid(True)

#     # 7️⃣ Encode to Base64 PNG
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png', bbox_inches='tight')
#     plt.close()
#     return base64.b64encode(buf.getvalue()).decode('utf-8')




import io
import base64
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def generate_emotion_over_time(text: str, chunk_size: int = 500) -> str:
    # 1️⃣ Split into chunks
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    emotion_labels = list(emotion_analyzer.model.config.id2label.values())

    # 2️⃣ Collect scores per chunk
    emotion_data = {lbl: [] for lbl in emotion_labels}
    for chunk in chunks:
        for item in emotion_analyzer(chunk)[0]:
            emotion_data[item['label']].append(item['score'])

    # 3️⃣ Build DataFrame for area plot
    df = pd.DataFrame(emotion_data, index=range(1, len(chunks) + 1))

    # 4️⃣ Create a single figure with 2 subplots
    fig, (ax_line, ax_area) = plt.subplots(
        nrows=2, ncols=1,
        figsize=(12, 12),             # enough height for both plots
        constrained_layout=True       # automatically adjusts spacing :contentReference[oaicite:1]{index=1}
    )

    # ─── Line plot (top) ─────────────────────────────────────────────────────
    palette = sns.color_palette("Set2", n_colors=len(emotion_data))  # Set2 palette 
    for (lbl, scores), color in zip(emotion_data.items(), palette):
        ax_line.plot(
            range(len(scores)), scores,
            label=lbl,
            color=color,
            linewidth=2
        )
    ax_line.set_title("Emotion Intensity Over Text Progression")
    ax_line.set_xlabel("Text Chunk")
    ax_line.set_ylabel("Emotion Intensity")
    ax_line.legend(title="Emotion")
    ax_line.grid(True)

    # ─── Stacked area chart (bottom) ─────────────────────────────────────────
    df.plot.area(
        ax=ax_area,
        alpha=0.6,
        stacked=True,
        colormap="Set2"               # same Set2 for consistency :contentReference[oaicite:2]{index=2}
    )
    ax_area.set_title("Emotion Over Time (Stacked Area)")
    ax_area.set_xlabel("Text Chunk")
    ax_area.set_ylabel("Emotion Intensity")

    # 5️⃣ Save entire figure to buffer
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)

    # 6️⃣ Return Base64 PNG
    return base64.b64encode(buf.getvalue()).decode("utf-8")















# def generate_sentiment_pie_chart(sentiment_scores: dict) -> str:
#     labels = sentiment_scores.keys()
#     sizes = sentiment_scores.values()
#     colors = ['lightgreen', 'gold', 'salmon']
#     plt.figure(figsize=(8, 6))
#     plt.pie(sizes, labels=roberta_labels, autopct='%1.1f%%', startangle=140, colors=colors)
#     plt.title("Sentiment Distribution (RoBERTa)")
#     plt.axis('equal')
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png')
#     plt.close()
#     return base64.b64encode(buf.getvalue()).decode('utf-8')




def generate_sentiment_pie_chart(sentiment_scores: dict) -> str:
    # 1. Define the fixed order of sentiments
    ordered_labels = ["Positive", "Neutral", "Negative"]
    # 2. Map each ordered label back to its raw key
    raw_to_human = roberta_labels   # e.g. {"LABEL_0":"Negative", ...}
    human_to_raw = {v:k for k,v in raw_to_human.items()}
    
    # 3. Build lists of sizes in the desired order
    sizes = [ sentiment_scores.get(human_to_raw[label], 0) 
              for label in ordered_labels ]
    
    # 4. Assign custom colors matching the ordered labels
    colors = ["lightgreen", "gold", "salmon"]  # Positive, Neutral, Negative
    
    # 5. Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(
        sizes,
        labels=ordered_labels,    # human‐readable names
        colors=colors,            # fixed mapping by position :contentReference[oaicite:1]{index=1}
        autopct='%1.1f%%',
        startangle=140
    )
    ax.set_title("Sentiment Distribution (RoBERTa)")
    ax.axis('equal')             # keep circular
    
    # 6. Encode as Base64 PNG
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')







# def generate_emotion_radar_chart(emotion_scores: dict) -> str:
#     labels = list(emotion_scores.keys())
#     values = list(emotion_scores.values())
#     num_vars = len(labels)
#     angles = [n / float(num_vars) * 2 * pi for n in range(num_vars)]
#     values += values[:1]
#     angles += angles[:1]

#     ax = plt.subplot(111, polar=True)
#     ax.plot(angles, values, linewidth=2, linestyle='solid')
#     ax.fill(angles, values, 'skyblue', alpha=0.4)
#     ax.set_xticks(angles[:-1])
#     ax.set_xticklabels(labels)
#     ax.set_yticks(np.arange(0, 1.1, 0.2))
#     plt.title("Emotion Radar Chart")
#     buf = io.BytesIO()
#     plt.savefig(buf, format='png')
#     plt.close()
#     return base64.b64encode(buf.getvalue()).decode('utf-8')



import io
import base64
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

def generate_emotion_radar_chart(text: str) -> str:
    # 1️⃣ Clean and split text into ~10 chunks
    cleaned = clean_text(text)
    total_len = len(cleaned)
    chunk_size = max(1, total_len // 10)
    chunks = [cleaned[i:i + chunk_size] for i in range(0, total_len, chunk_size)]

    # 2️⃣ Initialize emotion data storage
    #    Use the same labels as your emotion pipeline (e.g., 'joy', 'sadness', etc.)
    emotion_labels = [item['label'] for item in emotion_analyzer(cleaned)[0]]
    emotion_data = {label: [] for label in emotion_labels}

    # 3️⃣ Collect scores per chunk
    for chunk in chunks:
        chunk_res = emotion_analyzer(chunk)[0]
        for item in chunk_res:
            emotion_data[item['label']].append(item['score'])

    # 4️⃣ Compute average scores (0 if no data)
    avg_scores = {label: (sum(scores) / len(scores) if scores else 0)
                  for label, scores in emotion_data.items()}

    # 5️⃣ Scale scores to [0,1] for uniform radial axis
    scaler = MinMaxScaler()                                 # scale each emotion to [0,1] :contentReference[oaicite:3]{index=3}
    scores = np.array(list(avg_scores.values())).reshape(-1, 1)
    scaled = scaler.fit_transform(scores).flatten()         # 1D array of scaled scores

    # 6️⃣ Build angle array and close the loop
    num_vars = len(emotion_labels)
    angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
    angles += angles[:1]                                    # repeat first angle at end :contentReference[oaicite:4]{index=4}
    values = np.concatenate([scaled, [scaled[0]]])          # close the values loop

    # 7️⃣ Create the polar radar chart
    fig, ax = plt.subplots(
        figsize=(8, 8),
        subplot_kw=dict(projection='polar')                # create a polar subplot :contentReference[oaicite:5]{index=5}
    )
    ax.set_theta_offset(np.pi / 2)                          # start from top :contentReference[oaicite:6]{index=6}
    ax.set_theta_direction(-1)                              # clockwise

    ax.plot(angles, values, linewidth=2, linestyle='solid')
    ax.fill(angles, values, color='skyblue', alpha=0.4)

    # 8️⃣ Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(emotion_labels, fontsize=12)
    ax.set_yticks(np.linspace(0, 1, 6))                     # radial gridlines at 0,0.2,...1
    ax.set_title("Emotion Radar Chart (Avg Intensity)", pad=20)  # pad > default for clarity

    fig.tight_layout(pad=3.0)                               # adjust padding :contentReference[oaicite:7]{index=7}

    # 9️⃣ Encode figure as Base64 PNG
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)                                          # free resources :contentReference[oaicite:8]{index=8}
    return base64.b64encode(buf.getvalue()).decode('utf-8') # return PNG string :contentReference[oaicite:9]{index=9}










def generate_hierarchical_dendrogram(emotion_scores: dict) -> str:
    labels = list(emotion_scores.keys())
    values = np.array(list(emotion_scores.values())).reshape(-1, 1)
    linked = sch.linkage(values, 'ward')
    plt.figure(figsize=(10, 7))
    sch.dendrogram(linked, orientation='top', labels=labels)
    plt.title("Hierarchical Dendrogram of Emotions")
    plt.ylabel("Distance")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def split_text_for_bertopic(text: str, max_length=500):
    sentences = re.split(r'(?<=[.!?]) +', text)
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk.split()) + len(sentence.split()) <= max_length:
            current_chunk += " " + sentence
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

# PDF generation
class ReportGenerator:
    @staticmethod
    def generate_pdf(transcription: str, analysis: dict, flagged_occurrences: list, flagged_counts: dict, keywords: list, topics: list, topic_labels: dict, **charts) -> str:
        pdf = FPDF()
        pdf.set_auto_page_break(True, margin=15)
        pdf.add_page()
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(0, 10, "Analysis Report", ln=True, align='C')
        pdf.ln(10)
        pdf.set_font("Arial", '', 12)
        if transcription:
            pdf.multi_cell(0, 8, f"Transcription:\n{transcription}")
            pdf.ln(5)
        pdf.multi_cell(0, 8, f"Sentiment Analysis:\nRoBERTa: {analysis['roberta']['label']} ({analysis['roberta']['score']:.2f})\nPysentimiento: {analysis['pysentimiento']['label']} ({analysis['pysentimiento']['probas'].get(analysis['pysentimiento']['label'], 0):.2f})\nFeel-It: {analysis['feelit']['label']} ({analysis['feelit']['all_scores'].get(analysis['feelit']['label'], 0):.2f})")
        pdf.ln(5)
        if flagged_counts:
            pdf.multi_cell(0, 8, f"Flagged Word Counts:\n{json.dumps(flagged_counts, indent=4)}")
            pdf.ln(5)
        if flagged_occurrences:
            pdf.set_font("Arial", 'B', 12)
            pdf.cell(0, 8, "Flagged Word Occurrences:", ln=True)
            pdf.set_font("Arial", '', 10)
            for occurrence in flagged_occurrences:
                pdf.multi_cell(0, 6, f"Word: {occurrence['Word']}, Start Time: {occurrence.get('Start Time', 'N/A')}, End Time: {occurrence.get('End Time', 'N/A')}, Context: {occurrence['Context']}")
            pdf.ln(5)
        if keywords:
            pdf.multi_cell(0, 8, f"Keywords:\n{json.dumps(keywords, indent=4)}")
            pdf.ln(5)
        if topics and topic_labels:
            pdf.multi_cell(0, 8, f"Topics:\n{json.dumps(topics, indent=4)}\nTopic Labels: {json.dumps(topic_labels, indent=4)}")
            pdf.ln(5)

        for title, img_b64 in charts.items():
            if img_b64:
                img_file = f"{title}.png"
                try:
                    with open(img_file, 'wb') as imgf:
                        imgf.write(base64.b64decode(img_b64))
                    pdf.set_font("Arial", 'B', 12)
                    pdf.cell(0, 8, title.replace('_',' ').title(), ln=True)
                    pdf.image(img_file, x=10, w=180)
                    pdf.ln(60)
                    os.remove(img_file) # Clean up image file
                except Exception as e:
                    pdf.multi_cell(0, 8, f"Error displaying chart {title}: {e}")
                    pdf.ln(5)

        out = os.path.join(dirs['UPLOAD_FOLDER'], 'analysis_report.pdf')
        pdf.output(out)
        return out

# Routes
@app.route('/', methods=['GET'])
def home():
    return jsonify(status="active", url=public_url)










# @app.route('/upload', methods=['POST'])
# def upload_file():
#     try:
#         if 'file' not in request.files:
#             return jsonify(error="No file uploaded"), 400
#         f = request.files['file']
#         if f.filename == '' or not allowed_file(f.filename):
#             return jsonify(error="Invalid file"), 400
#         path = os.path.join(dirs['UPLOAD_FOLDER'], f.filename)
#         f.save(path)
#         transcript_text = ""
#         transcript_data_for_flagging = ""

#         if path.lower().endswith(tuple(dirs['ALLOWED_EXTENSIONS'] - {'mp3','wav'})):
#             if path.lower().endswith('.srt'):
#                 srt_df = load_srt(path)
#                 transcript_text = " ".join(srt_df['text'])
#                 transcript_data_for_flagging = srt_df.to_dict('records')
#                 transcript = {'text': transcript_text, 'segments': srt_df.to_dict('records')}
#             else:
#                 audio_path = convert_video_to_audio(path)
#                 transcript = TranscriptionHandler.transcribe_audio(audio_path)
#                 transcript_text = transcript.get('text', '')
#                 transcript_data_for_flagging = transcript.get('segments', [])


#                 # After saving f to `path`, and after transcription:
#                 base, _ = os.path.splitext(path)
#                 write_transcript_files(base, transcript)




#         else:
#             transcript = TranscriptionHandler.transcribe_audio(path)
#             transcript_text = transcript.get('text', '')
#             transcript_data_for_flagging = transcript.get('segments', [])


#             # After saving f to `path`, and after transcription:
#             base, _ = os.path.splitext(path)
#             write_transcript_files(base, transcript)



#         analysis = AnalysisEngine.analyze_sentiment(transcript_text)
#         flagged_data = AnalysisEngine.flag_words(transcript_data_for_flagging, request.form.get('flagged_words','').split(','))
#         flagged_occurrences = flagged_data['occurrences']
#         flagged_counts = flagged_data['counts']
#         keywords_with_scores = AnalysisEngine.extract_keywords(transcript_text)
#         keywords = [kw['text'] for kw in keywords_with_scores]

#         topics_data = []
#         topic_labels = {}
#         if transcript_text:
#             topic_chunks = split_text_for_bertopic(transcript_text)
#             if topic_chunks:
#                 topics_data, topic_labels = AnalysisEngine.perform_topic_modeling(topic_chunks)
#             else:
#                 print("Warning: No valid text chunks for topic modeling.")
#         else:
#             print("Warning: Empty transcription, skipping topic modeling.")





#         # 1️⃣ Define allowed spaCy entity types
#         allowed_types = {
#             "NORP","CARDINAL","ORG","PERSON","ORDINAL",
#             "DATE","LOC","GPE","MONEY","PRODUCT"
#         }  # spaCy’s standard entity labels include these types :contentReference[oaicite:0]{index=0}

#            # 2️⃣ Extract only allowed labels
#         entity_labels = [
#             ent['label'] 
#             for ent in analysis['entities'] 
#             if ent['label'] in allowed_types
#         ]

#         # 3️⃣ Count the occurrences of each type
#         entity_counts = Counter(entity_labels)
        
        
        
        
#         entity_counts2 = Counter([ent['text'] for ent in analysis['entities']]) #for if someone wants named entities unclassified into NERs (i.e, NOT into NERs)
#         # Define a mapping for RoBERTa sentiment labels
#         roberta_label_map = {
#           "LABEL_0": "Negative",
#           "LABEL_1": "Neutral",
#           "LABEL_2": "Positive"  
#         }
#         charts = {
#             'general_wordcloud': generate_wordcloud(transcript_text),
#             'bubble_chart': generate_bubble_chart(entity_counts),
#             'sentiment_over_time': generate_sentiment_over_time(transcript_text),
#             'named_entity_wordcloud': generate_named_entity_wordcloud(transcript_text),
#             'named_entity_frequency': generate_named_entity_frequency(transcript_text),
#             'emotion_heatmap': generate_emotion_heatmap(transcript_text),
#             'ner_sankey': generate_ner_sentiment_sankey(transcript_text),
#             'emotion_over_time': generate_emotion_over_time(transcript_text),
#             'sentiment_pie_chart': generate_sentiment_pie_chart(analysis['roberta'].get('all_scores', {})),
#             # ▶ Pass the transcript text, not the emotion_scores dict
#             'emotion_radar_chart': generate_emotion_radar_chart(transcript_text), #'emotion_radar_chart': generate_emotion_radar_chart(analysis['emotion'].get('all_scores', {})),
#             'hierarchical_dendrogram': generate_hierarchical_dendrogram(analysis['emotion'].get('all_scores', {}))
#         }

#         xls_path = os.path.join(dirs['UPLOAD_FOLDER'], 'analysis.xlsx')
#         keywords_df = pd.DataFrame(keywords_with_scores)
#         topics_df = pd.DataFrame(topics_data)
#         flagged_df = pd.DataFrame(flagged_occurrences)

#         with pd.ExcelWriter(xls_path) as writer:
#             keywords_df.to_excel(writer, sheet_name='Keywords', index=False)
#             topics_df.to_excel(writer, sheet_name='Topics', index=False)
#             if not flagged_df.empty:
#                 flagged_df.to_excel(writer, sheet_name='Flagged Word Occurrences', index=False)

#         pdf_path = ReportGenerator.generate_pdf(transcript_text, analysis, flagged_occurrences, flagged_counts, keywords_with_scores, topics_data, topic_labels, **charts)

#         return jsonify(
#             transcription=transcript_text,
#             sentiment={
#                 'roberta': analysis['roberta'],
#                 'pysentimiento': analysis['pysentimiento'],
#                 'feelit': analysis['feelit']
#             },
#             flagged_words={'counts': flagged_counts, 'occurrences': flagged_occurrences},
#             keywords=keywords_with_scores,
#             topics=topics_data,
#             topic_labels=topic_labels,
#             wordcloud=charts.get('general_wordcloud', ''),
#             bubble_chart=charts.get('bubble_chart', ''),
#             sentiment_time=charts.get('sentiment_over_time', ''),
#             named_entity_wordcloud=charts.get('named_entity_wordcloud', ''),
#             named_entity_frequency=charts.get('named_entity_frequency', ''),
#             emotion_heatmap=charts.get('emotion_heatmap', ''),
#             ner_sankey=charts.get('ner_sankey', ''),
#             emotion_over_time=charts.get('emotion_over_time', ''),
#             sentiment_pie_chart=charts.get('sentiment_pie_chart', ''),
#             emotion_radar_chart=charts.get('emotion_radar_chart', ''),
#             hierarchical_dendrogram=charts.get('hierarchical_dendrogram', ''),
#             downloads={'pdf': public_url + '/download', 'xls': public_url + '/download/xls', 'txt':  public_url + f"/files/{os.path.basename(base)}.txt", 'srt':  public_url + f"/files/{os.path.basename(base)}.srt", 'vtt':  public_url + f"/files/{os.path.basename(base)}.vtt",}
#         )
#     except Exception as e:
#         print(f"ERROR IN /upload ROUTE: {e}")
#         import traceback
#         traceback.print_exc()
#         return jsonify(error=f"Backend error during upload: {str(e)}"), 500










@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        # 1️⃣ Validate there is an uploaded file
        if 'file' not in request.files:
            return jsonify(error="No file uploaded"), 400
        f = request.files['file']
        if f.filename == '' or not allowed_file(f.filename):
            return jsonify(error="Invalid file"), 400

        # 2️⃣ Save to uploads folder
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        path = os.path.join(app.config['UPLOAD_FOLDER'], f.filename)
        f.save(path)








        # # Prepare transcript placeholders
        # transcript_text = ""
        # transcript_data_for_flagging = []

        # # 3️⃣ If the upload is already subtitles/plaintext, read it directly
        # ext = path.rsplit('.', 1)[1].lower()
        # if ext in ('srt', 'vtt', 'txt'):
        #     if ext == 'srt':
        #         srt_df = load_srt(path)
        #         transcript_text = " ".join(srt_df['text'])
        #         transcript_data_for_flagging = srt_df.to_dict('records')
        #     elif ext == 'vtt':
        #         # Basic VTT reader: skip timestamp lines
        #         with open(path, 'r', encoding='utf-8') as vf:
        #             lines = [
        #                 line.strip()
        #                 for line in vf
        #                 if line.strip()
        #                 and '-->' not in line
        #                 and re.match(r'\d{2}:\d{2}:\d{2}\.\d{3}', line)
        #             ]
        #         transcript_text = " ".join(lines)
        #         transcript_data_for_flagging = []
        #     else:  # .txt
        #         with open(path, 'r', encoding='utf-8') as tf:
        #             transcript_text = tf.read()
        #         transcript_data_for_flagging = []

        #     transcript = {
        #         'text': transcript_text,
        #         'segments': transcript_data_for_flagging
        #     }

        # else:
        #     # 4️⃣ Otherwise convert video→audio (if needed) and run Whisper
        #     if path.lower().endswith(tuple(dirs['ALLOWED_EXTENSIONS'] - {'mp3','wav'})):
        #         audio_path = convert_video_to_audio(path)
        #     else:
        #         audio_path = path
        #     transcript = TranscriptionHandler.transcribe_audio(audio_path)
        #     transcript_text = transcript.get('text', '')
        #     transcript_data_for_flagging = transcript.get('segments', [])

        # # 5️⃣ Regenerate all 3 downloadable formats (.txt, .srt, .vtt)
        # # After saving f to `path`, and after transcription:
        # base, _ = os.path.splitext(path)
        # write_transcript_files(base, transcript)

        # # 6️⃣ Run sentiment, NER, keyword, topic‐modeling, etc.
        # analysis = AnalysisEngine.analyze_sentiment(transcript_text)
        # flagged_data = AnalysisEngine.flag_words(
        #     transcript_data_for_flagging,
        #     request.form.get('flagged_words', '').split(',')
        # )
        # flagged_occurrences = flagged_data['occurrences']
        # flagged_counts      = flagged_data['counts']











        # Prepare transcript placeholders
        transcript_text = ""
        transcript_data_for_flagging = []

        # 3️⃣ If the upload is already subtitles/plaintext, read it directly
        ext = path.rsplit('.', 1)[1].lower()
        if ext in ('srt', 'vtt', 'txt'):
            if ext == 'srt':
                srt_df = load_srt(path)
                transcript_text = " ".join(srt_df['text'])
                transcript_data_for_flagging = srt_df.to_dict('records')

                # ── Normalize pysrt segment times into plain seconds for flagging ──
                from datetime import time as dtime
                normalized_segments = []
                for seg in transcript_data_for_flagging:
                    st = seg.get('start_time')
                    et = seg.get('end_time')
                    if isinstance(st, dtime):
                        st = st.hour * 3600 + st.minute * 60 + st.second + st.microsecond / 1e6
                    if isinstance(et, dtime):
                        et = et.hour * 3600 + et.minute * 60 + et.second + et.microsecond / 1e6
                    normalized_segments.append({
                        'start': st,
                        'end': et,
                        'text': seg.get('text', '')
                    })
                transcript_data_for_flagging = normalized_segments
                # ────────────────────────────────────────────────────────────────

            elif ext == 'vtt':
                # Basic VTT reader: skip timestamp lines
                with open(path, 'r', encoding='utf-8') as vf:
                    lines = [
                        line.strip()
                        for line in vf
                        if line.strip()
                        and '-->' not in line
                        and re.match(r'\d{2}:\d{2}:\d{2}\.\d{3}', line)
                    ]
                transcript_text = " ".join(lines)
                transcript_data_for_flagging = []
            else:  # .txt
                with open(path, 'r', encoding='utf-8') as tf:
                    transcript_text = tf.read()
                transcript_data_for_flagging = []

            transcript = {
                'text': transcript_text,
                'segments': transcript_data_for_flagging
            }

        else:
            # 4️⃣ Otherwise convert video→audio (if needed) and run Whisper
            if path.lower().endswith(tuple(dirs['ALLOWED_EXTENSIONS'] - {'mp3','wav'})):
                audio_path = convert_video_to_audio(path)
            else:
                audio_path = path
            transcript = TranscriptionHandler.transcribe_audio(audio_path)
            transcript_text = transcript.get('text', '')
            transcript_data_for_flagging = transcript.get('segments', [])

        # 5️⃣ Regenerate all 3 downloadable formats (.txt, .srt, .vtt)
        # After saving f to `path`, and after transcription:
        base, _ = os.path.splitext(path)
        write_transcript_files(base, transcript)

        # 6️⃣ Run sentiment, NER, keyword, topic‐modeling, etc.
        analysis = AnalysisEngine.analyze_sentiment(transcript_text)
        flagged_data = AnalysisEngine.flag_words(
            transcript_data_for_flagging,
            request.form.get('flagged_words', '').split(',')
        )
        flagged_occurrences = flagged_data['occurrences']
        flagged_counts      = flagged_data['counts']









        keywords_with_scores = AnalysisEngine.extract_keywords(transcript_text)
        keywords = [kw['text'] for kw in keywords_with_scores]

        topics_data  = []
        topic_labels = {}
        if transcript_text:
            chunks = split_text_for_bertopic(transcript_text)
            if chunks:
                topics_data, topic_labels = AnalysisEngine.perform_topic_modeling(chunks)
            else:
                print("Warning: No valid text chunks for topic modeling.")
        else:
            print("Warning: Empty transcription, skipping topic modeling.")

        # 7️⃣ Count only the standard spaCy entity TYPES for your bubble chart
        allowed_types = {
            "NORP","CARDINAL","ORG","PERSON","ORDINAL",
            "DATE","LOC","GPE","MONEY","PRODUCT"
        } ## spaCy’s standard entity labels include these types :contentReference[oaicite:0]{index=0}
        entity_labels = [
            ent['label']
            for ent in analysis['entities']
            if ent['label'] in allowed_types
        ]
        entity_counts = Counter(entity_labels)



        #        # 7️⃣ Build a comma-separated list of "EntityText (LABEL)" for display
        # named_entities = ", ".join(
        #     f"{ent['text']} ({ent['label']})"
        #     for ent in analysis['entities']
        # )
               # CORRECT: return a real list of dicts
        named_entities = [
            {"text": ent["text"], "label": ent["label"]}
            for ent in analysis["entities"]
            if ent["label"] in allowed_types
        ]




        # (Optional) also keep raw‐text counts if you ever need them
        entity_counts2 = Counter([ent['text'] for ent in analysis['entities']])

        # 8️⃣ Build all your chart images
        charts = {
            'general_wordcloud':         generate_wordcloud(transcript_text),
            'bubble_chart':              generate_bubble_chart(entity_counts),
            'sentiment_over_time':       generate_sentiment_over_time(transcript_text),
            'named_entity_wordcloud':    generate_named_entity_wordcloud(transcript_text),
            'named_entity_frequency':    generate_named_entity_frequency(transcript_text),
            'emotion_heatmap':           generate_emotion_heatmap(transcript_text),
            'ner_sankey':                generate_ner_sentiment_sankey(transcript_text),
            'emotion_over_time':         generate_emotion_over_time(transcript_text),
            'sentiment_pie_chart':       generate_sentiment_pie_chart(analysis['roberta'].get('all_scores', {})),
            # Use transcript_text so your updated radar‐chart logic sees full text
            # ▶ Pass the transcript text, not the emotion_scores dict
            'emotion_radar_chart': generate_emotion_radar_chart(transcript_text), #'emotion_radar_chart': generate_emotion_radar_chart(analysis['emotion'].get('all_scores', {})),
            'hierarchical_dendrogram':   generate_hierarchical_dendrogram(analysis['emotion'].get('all_scores', {}))
        }

        # 9️⃣ Export XLS
        xls_path = os.path.join(app.config['UPLOAD_FOLDER'], 'analysis.xlsx')
        with pd.ExcelWriter(xls_path) as writer:
            pd.DataFrame(keywords_with_scores).to_excel(writer, 'Keywords', index=False)
            pd.DataFrame(topics_data).to_excel(writer, 'Topics', index=False)
            if flagged_occurrences:
                pd.DataFrame(flagged_occurrences).to_excel(
                    writer, 'Flagged Word Occurrences', index=False
                )

        # ⓾ Generate PDF
        pdf_path = ReportGenerator.generate_pdf(
            transcript_text, analysis,
            flagged_occurrences, flagged_counts,
            keywords_with_scores, topics_data, topic_labels,
            **charts
        )

        # 11️⃣ Return everything, including download links for all formats
        return jsonify(
            transcription=transcript_text,
            sentiment={
                'roberta':       analysis['roberta'],
                'pysentimiento': analysis['pysentimiento'],
                'feelit':        analysis['feelit']
            },
            flagged_words={'counts': flagged_counts, 'occurrences': flagged_occurrences},
            keywords=keywords_with_scores,
            topics=topics_data,
            topic_labels=topic_labels,
            wordcloud=charts['general_wordcloud'],
            bubble_chart=charts['bubble_chart'],
            sentiment_time=charts['sentiment_over_time'],
            named_entity_wordcloud=charts['named_entity_wordcloud'],
            named_entity_frequency=charts['named_entity_frequency'],
            emotion_heatmap=charts['emotion_heatmap'],
            ner_sankey=charts['ner_sankey'],
            emotion_over_time=charts['emotion_over_time'],
            sentiment_pie_chart=charts['sentiment_pie_chart'],
            emotion_radar_chart=charts['emotion_radar_chart'],
            hierarchical_dendrogram=charts['hierarchical_dendrogram'],
            named_entities=named_entities,

            downloads={
                'pdf': f"{public_url}/download/report.pdf",
                'xls': f"{public_url}/download/analysis.xlsx",
                'txt': f"{public_url}/files/{os.path.basename(base)}.txt",
                'srt': f"{public_url}/files/{os.path.basename(base)}.srt",
                'vtt': f"{public_url}/files/{os.path.basename(base)}.vtt",
            }
        ), 200

    except Exception as e:
        print(f"ERROR IN /upload ROUTE: {e}")
        traceback.print_exc()
        return jsonify(error=f"Backend error during upload: {e}"), 500





        







@app.route('/download', methods=['GET'])
def download_pdf():
    pdf_path = os.path.join(dirs['UPLOAD_FOLDER'], 'analysis_report.pdf')
    if os.path.exists(pdf_path):
        return send_file(pdf_path, as_attachment=True)
    else:
        return jsonify(error="PDF report not found."), 404

@app.route('/download/xls', methods=['GET'])
def download_xls():
    xls_path = os.path.join(dirs['UPLOAD_FOLDER'], 'analysis.xlsx')
    if os.path.exists(xls_path):
        return send_file(xls_path, as_attachment=True)
    else:
        return jsonify(error="XLS report not found."), 404





from flask import send_from_directory, abort

@app.route('/files/<path:filename>', methods=['GET'])
def download_transcript(filename):
    """
    Serve .txt, .srt, or .vtt from uploads folder.
    """
    uploads = app.config['UPLOAD_FOLDER']
    # Security: only allow .txt/.srt/.vtt
    if not filename.lower().endswith(('.txt','.srt','.vtt')):
        abort(404)
    return send_from_directory(uploads, filename, as_attachment=True)


if __name__ == '__main__':
    app.run(port=5000)

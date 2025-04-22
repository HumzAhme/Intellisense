# Intelligent Media Analysis Platform

## Overview

This project is a comprehensive platform designed for intelligent analysis of various media files, including audio, video, and subtitle (SRT) files. Leveraging state-of-the-art Natural Language Processing (NLP) and Machine Learning (ML) models, the platform offers a wide range of analytical features, including transcription, sentiment analysis, named entity recognition, keyword extraction, topic modeling, and flagged word detection. It provides both a user-friendly web frontend and a robust Flask backend API.

The backend, built with Python and Flask, handles file uploads, media processing, data analysis, and report generation. The frontend, likely built with a JavaScript framework like React, Vue, or Angular (though not explicitly specified, the interaction implies a web-based UI), consumes the backend API to display analysis results and provide download options.

## Key Features

* **Media File Upload:** Supports a variety of media formats including MP3, WAV, MP4, AVI, MOV, MKV, and SRT.
* **Transcription:** Utilizes the Whisper model for accurate audio and video transcription.
* **Sentiment Analysis:** Employs multiple sentiment analysis models (RoBERTa, Pysentimiento, Feel-It, and VADER) to provide a nuanced understanding of the text's emotional tone.
* **Named Entity Recognition (NER):** Identifies and categorizes entities within the transcribed text using spaCy.
* **Keyword Extraction:** Extracts relevant keywords and keyphrases using KeyBERT.
* **Topic Modeling:** Discovers underlying topics within the text using BERTopic.
* **Flagged Word Detection:** Allows users to specify words of interest and highlights their occurrences with timestamps and surrounding context.
* **Data Visualization:** Generates various insightful charts, including:
    * Word Clouds (general and named entities)
    * Bubble Charts (entity frequencies)
    * Sentiment Over Time graphs
    * Named Entity Frequency bar charts
    * Emotion Heatmaps
    * NER Sentiment Sankey Diagrams
    * Emotion Intensity Over Time graphs
    * Sentiment Pie Charts
    * Emotion Radar Charts
    * Hierarchical Dendrogram of Emotions
* **Report Generation:** Creates comprehensive PDF and XLSX reports containing the analysis results, flagged word occurrences, keywords, topics, and embedded visualizations.
* **Download Options:** Provides download links for the analysis report (PDF, XLSX) and individual analysis components (Flagged Words in TSV, VTT, JSON, TXT; Processed Transcript in SRT).
* **Asynchronous Processing:** While not explicitly stated, the loading of various ML models suggests that the backend is designed to handle potentially time-consuming analysis tasks.
* **Web Frontend Integration:** The Flask backend exposes an API that can be readily consumed by a web frontend to display results and offer user interaction.

## Backend Architecture (Flask API)

The backend is structured around a Flask application (`app`) with the following key components:

* **File Handling:**
    * `UPLOAD_FOLDER`: Specifies the directory for storing uploaded files.
    * `ALLOWED_EXTENSIONS`: Defines the allowed media file types.
    * `upload_file` route (`/upload`): Handles file uploads, performs transcription (if necessary), and initiates the analysis pipeline.
    * `download_pdf` route (`/download`): Serves the generated PDF report.
    * `download_xls` route (`/download/xls`): Serves the generated XLSX report.
    * `download_flagged` route (`/download/flagged/<file_type>`): Serves the flagged word occurrences in TSV, VTT, JSON, or TXT format.
    * `download_transcript_srt` route (`/download/transcript/srt`): Serves the processed transcript in SRT format.
* **Media Processing:**
    * `convert_video_to_audio`: Extracts audio from video files using `moviepy`.
    * `load_srt`: Parses SRT files using `pysrt`.
    * `TranscriptionHandler`: A class with a `transcribe_audio` static method that uses the Whisper model for transcription.
* **Analysis Engine (`AnalysisEngine` class):**
    * `analyze_sentiment`: Performs sentiment analysis using RoBERTa, Pysentimiento, Feel-It, and NER using spaCy.
    * `flag_words`: Identifies occurrences of user-specified words, providing start and end times (if available) and surrounding context. Handles both dictionary-based (SRT) and float-based (Whisper) timestamps.
    * `analyze_sentiment_vader`: Performs sentiment analysis using VADER.
    * `extract_keywords`: Extracts keywords using KeyBERT.
    * `perform_topic_modeling`: Performs topic modeling using BERTopic and UMAP.
    * `format_timestamp`: A utility function to format timestamps from different sources (SRT dictionaries or Whisper floats) into a consistent `HH:MM:SS.ms` format.
* **Visualization Helpers:** A collection of functions (`generate_wordcloud`, `generate_bubble_chart`, etc.) that use `matplotlib`, `seaborn`, and `plotly` to create various data visualizations and encode them as base64 strings for embedding in the frontend or PDF reports.
* **Report Generation (`ReportGenerator` class):**
    * `generate_pdf`: Creates a PDF report using `fpdf`, embedding the transcription, analysis results, flagged word occurrences, keywords, topics, and generated charts.
* **Utility Functions:**
    * `allowed_file`: Checks if the uploaded file has an allowed extension.
    * `clean_text`: Cleans text by removing non-ASCII characters and extra whitespace.
    * `split_text_for_bertopic`: Splits text into chunks suitable for BERTopic.
    * `save_flagged_words`: Saves flagged word occurrences to TSV, VTT, JSON, and TXT files.
    * `save_srt_file`: Saves processed transcript segments to an SRT file.
* **Ngrok Integration:** Optionally uses `pyngrok` to expose the local Flask development server to a public URL, facilitating easier testing and sharing.
* **CORS Handling:** Uses `flask_cors` to enable Cross-Origin Resource Sharing, allowing the frontend to make requests to the backend running on a different origin.
* **Model Loading:** Loads pre-trained NLP/ML models (Whisper, RoBERTa, Pysentimiento, Emotion, Feel-It, KeyBERT, BERTopic, spaCy, VADER) at the application startup.

## Frontend Architecture (Implied)

Based on the functionality, the frontend likely provides the following:

* **File Upload Interface:** Allows users to select and upload media files.
* **Flagged Words Input:** Provides a mechanism for users to enter a comma-separated list of words to be flagged.
* **Progress Indication:** May display progress during file upload and analysis.
* **Display of Analysis Results:** Presents the transcription, sentiment analysis scores, named entities, keywords, topics, and flagged word occurrences in a clear and organized manner.
* **Visualization Display:** Renders the base64 encoded images received from the backend as charts within the user interface.
* **Download Links:** Provides buttons or links to download the generated PDF and XLSX reports, as well as the flagged words and transcript in various formats.

The frontend would use HTTP requests (likely POST for upload and GET for retrieving data and downloads) to interact with the Flask backend API endpoints.

## Setup and Installation

**Backend:**

1.  **Prerequisites:**
    * Python 3.x
    * pip (Python package installer)

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    
    ```
    *(Note: You might need to create a `requirements.txt` file listing all the Python packages used in the backend, such as Flask, Flask-CORS, torch, whisper, transformers, pysentimiento, moviepy, pyngrok, matplotlib, seaborn, pandas, numpy, WordCloud, fpdf, spacy, bertopic, umap-learn, keybert, nltk, pysrt, scipy, plotly)*

3.  **Download NLTK and spaCy Data:**
    ```python
    import nltk
    import spacy

    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    nltk.download('vader_lexicon')

    try:
        nlp_ner = spacy.load("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("Downloading en_core_web_sm language model for spaCy...")
        spacy.cli.download("en_core_web_sm")
        nlp_ner = spacy.load("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")
    ```
    *(Run this Python code snippet once after installing dependencies)*

4.  **Ngrok Configuration (Optional):**
    * Obtain an authentication token from the Ngrok website ([https://ngrok.com/](https://ngrok.com/)).
    * Replace the placeholder `NGROK_AUTH_TOKEN` in the backend code with your actual token.

5.  **Run the Backend:**
    ```bash
    python intellisense.py
    ```
    *(Replace `intellisense.py` with the actual name of your Python Flask script)*

    You should see output indicating the Flask development server is running and the public Ngrok URL (if configured).

**Frontend:**

1.  **Prerequisites:**
    * Node.js and npm (or yarn) if using React, Vue, or Angular.

2.  **Installation:**
    * Navigate to your frontend directory in the terminal.
    * Install dependencies using `npm install` or `yarn install`.

3.  **Configuration:**
    * Configure the frontend to communicate with the backend API endpoint (the local Flask URL or the public Ngrok URL). This usually involves setting an API base URL in your frontend's configuration files.

4.  **Run the Frontend:**
    * Start the frontend development server using `npm start`, `yarn start`, or the appropriate command for your chosen framework.


0.    **FROM 0**

   * (a). Replace the NGROK Token in backend.py with yours.


   * (b). Run the 'backend.py' file.


   * (c). Copy the NGROK URL that is generated and baste in App.jsx in 'src' folder as 'Backend_Url'.


   * (d). run the `npm install` and `npm run dev` commands after traversing into 'intellisense' directory.


   * (e). Interact with the UI.






## Usage

1.  **Access the Web Frontend:** Open the URL of your frontend application in a web browser.
2.  **Upload Media File:** Use the file upload interface to select and upload an audio, video, or SRT file.
3.  **Enter Flagged Words (Optional):** If you want to flag specific words, enter them in the designated input field, separated by commas.
4.  **Initiate Analysis:** Click the "Analyze" or similar button to submit the file and flagged words to the backend.
5.  **View Results:** The frontend will display the analysis results, including the transcription, sentiment scores, identified entities, keywords, topics, flagged word occurrences with context and timestamps, and various generated charts.
6.  **Download Reports:** Use the provided download links to download the full analysis report in PDF and XLSX formats.
7.  **Download Individual Components:** Download the flagged word occurrences in TSV, VTT, JSON, or TXT formats, and the processed transcript in SRT format using the respective download links.

## Further Development and Considerations

* **Frontend Implementation:** Implement a user-friendly frontend with clear presentation of results and interactive elements.
* **Error Handling:** Implement robust error handling on both the frontend and backend to gracefully manage file processing issues, API errors, and model inference failures.
* **Scalability:** For production environments, consider using a more scalable backend architecture (e.g., containerization with Docker and orchestration with Kubernetes, message queues for task processing).
* **User Authentication and Authorization:** Implement user accounts and access control if the platform needs to handle sensitive data or multiple users.
* **Advanced Analysis Features:** Explore integrating more advanced NLP/ML techniques, such as speaker diarization, emotion recognition from audio/video, summarization, and translation.
* **Customization:** Allow users to customize analysis parameters, such as the number of keywords to extract, the topic modeling parameters, and the context window for flagged words.
* **Performance Optimization:** Optimize the backend for faster processing, especially for large media files. This might involve techniques like asynchronous processing with Celery or using more efficient data structures and algorithms.
* **Testing:** Implement comprehensive unit and integration tests for both the frontend and backend to ensure the platform's reliability and correctness.
* **Deployment:** Choose a suitable deployment platform (e.g., cloud providers like AWS, Google Cloud, Azure) and configure the necessary infrastructure.
* **Logging:** Implement proper logging to track application behavior, monitor performance, and debug issues.
* **Feedback Mechanism:** Provide a way for users to provide feedback on the analysis results.
* **Language Support:** Extend the platform to support multiple languages for transcription and analysis.

This README provides a comprehensive overview of the intelligent media analysis platform based on the backend and frontend functionalities discussed. Remember to create a `requirements.txt` file for your backend and implement a user-friendly frontend to fully realize the potential of this project.


For connectivity:
run the collab file (backend) having the ngrok token replaced with your own ngrok token,
after that Ngrok tunnel active. Public URL: "**********"  will be given at the output section of collab,
that url needs to be pasted in the frontend's Apps.jsx at (const BACKEND_URL ="**************")
after that the command "npm run dev" can be used to execute the frontend too with the connectivity of backend, 
a response like 
(> intellisense@0.0.0 dev
> vite


  VITE v6.2.6  ready in 884 ms

  ➜  Local:   http://localhost:5173/
  ➜  Network: use --host to expose
  ➜  press h + enter to show help)

  will be shown and the local: link will open a webpage of the Project

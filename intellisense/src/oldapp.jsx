import React, { useState } from "react"; 
import axios from "axios";

const BACKEND_URL = "https://f5e8-34-169-133-255.ngrok-free.app"; // Update with your ngrok URL

const App = () => {
  // Original states
  const [file, setFile] = useState(null);
  const [transcription, setTranscription] = useState("");
  const [sentiment, setSentiment] = useState("");
  const [wordcloud, setWordcloud] = useState("");
  const [bubbleChart, setBubbleChart] = useState("");
  const [sentimentTime, setSentimentTime] = useState("");
  const [pdfUrl, setPdfUrl] = useState("");
  // New visualization states
  const [namedEntityWordCloud, setNamedEntityWordCloud] = useState("");
  const [namedEntityFrequency, setNamedEntityFrequency] = useState("");
  const [emotionHeatmap, setEmotionHeatmap] = useState("");
  const [nerSankey, setNerSankey] = useState("");
  const [emotionOverTime, setEmotionOverTime] = useState("");
  const [loading, setLoading] = useState(false);

  const handleFileChange = (event) => {
    const selectedFile = event.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
    }
  };

  const handleUpload = async () => {
    if (!file) {
      alert("Please select a file first!");
      return;
    }

    setLoading(true);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await axios.post(${BACKEND_URL}/upload, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      setTranscription(response.data.transcription || "No transcription available");
      setSentiment(
        response.data.sentiment
          ? ${response.data.sentiment.label} (Confidence: ${response.data.sentiment.score.toFixed(2)})
          : "Sentiment not found"
      );
      setWordcloud(response.data.wordcloud ? data:image/png;base64,${response.data.wordcloud} : "");
      setBubbleChart(response.data.bubble_chart ? data:image/png;base64,${response.data.bubble_chart} : "");
      setSentimentTime(response.data.sentiment_time ? data:image/png;base64,${response.data.sentiment_time} : "");
      setNamedEntityWordCloud(response.data.named_entity_wordcloud ? data:image/png;base64,${response.data.named_entity_wordcloud} : "");
      setNamedEntityFrequency(response.data.named_entity_frequency ? data:image/png;base64,${response.data.named_entity_frequency} : "");
      setEmotionHeatmap(response.data.emotion_heatmap ? data:image/png;base64,${response.data.emotion_heatmap} : "");
      setNerSankey(response.data.ner_sankey ? data:image/png;base64,${response.data.ner_sankey} : "");
      setEmotionOverTime(response.data.emotion_over_time ? data:image/png;base64,${response.data.emotion_over_time} : "");
      setPdfUrl(${BACKEND_URL}/download);
    } 
    catch (error) {
      console.error("Error uploading file:", error);
      alert("File upload failed. Please check the backend and try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      {/* Hero Section */}
      <section className="hero">
        <div className="hero-content">
          <h1 className="hero-title">IntelliSense</h1>
          <h3 className="hero-title">AI-Powered File Analysis</h3>
          <p className="hero-subtitle">Upload. Analyze. Visualize.</p>
          <a href="#upload" id="getStartedBtn" className="hero-button">Get Started</a>
        </div>
      </section>

      {/* File Upload Section */}
      <section id="upload" className="upload-section">
        <h2>Upload Your File</h2>
        <div className="drag-drop" onClick={() => document.getElementById("fileInput").click()}>
          <p>Drag and drop your file here or click to upload</p>
          <input type="file" id="fileInput" onChange={handleFileChange} style={{ display: 'none' }} />
        </div>

        {file && (
          <div className="selected-file">
            📄 {file.name}
          </div>
        )}

        <button className="process-btn" onClick={handleUpload} disabled={loading}>
          {loading ? (
            <div className="processing-animation">
              <div className="spinner"></div>
              Processing...
            </div>
          ) : "Process File"}
        </button>
      </section>

      {/* Results Section */}
      {transcription && (
        <section className="results-section">
          <h2>Results</h2>
          
          <div className="result-item">
            <h3>Transcription</h3>
            <div className="transcription-box">{transcription}</div>
          </div>

          <div className="result-item">
            <h3>Sentiment Analysis</h3>
            <div className="sentiment-box">{sentiment}</div>
          </div>

          {wordcloud && (
            <div className="result-item">
              <h3>General Word Cloud</h3>
              <img src={wordcloud} alt="Wordcloud" className="wordcloud-img" />
            </div>
          )}

          {bubbleChart && (
            <div className="result-item">
              <h3>Bubble Chart</h3>
              <img src={bubbleChart} alt="Bubble Chart" className="wordcloud-img" />
            </div>
          )}

          {sentimentTime && (
            <div className="result-item">
              <h3>Sentiment Over Time</h3>
              <img src={sentimentTime} alt="Sentiment Over Time" className="wordcloud-img" />
            </div>
          )}

          {namedEntityWordCloud && (
            <div className="result-item">
              <h3>Named Entity Word Cloud</h3>
              <img src={namedEntityWordCloud} alt="Named Entity Word Cloud" className="wordcloud-img" />
            </div>
          )}

          {namedEntityFrequency && (
            <div className="result-item">
              <h3>Named Entity Frequency</h3>
              <img src={namedEntityFrequency} alt="Named Entity Frequency" className="wordcloud-img" />
            </div>
          )}

          {emotionHeatmap && (
            <div className="result-item">
              <h3>Sentiment Emotion Heatmap</h3>
              <img src={emotionHeatmap} alt="Emotion Heatmap" className="wordcloud-img" />
            </div>
          )}

          {nerSankey && (
            <div className="result-item">
              <h3>NER Sentiment Sankey Diagram</h3>
              <img src={nerSankey} alt="NER Sankey Diagram" className="wordcloud-img" />
            </div>
          )}

          {emotionOverTime && (
            <div className="result-item">
              <h3>Emotion Over Time</h3>
              <img src={emotionOverTime} alt="Emotion Over Time" className="wordcloud-img" />
            </div>
          )}

          <a href={pdfUrl} className="download-report-btn" download>
            Download PDF Report
          </a>
        </section>
      )}

      {/* About Section */}
      <section className="about-section">
        <h2>Why IntelliSense?</h2>
        <p>
          Experience seamless transcription, translation, and sentiment analysis powered by state-of-the-art AI.
        </p>
      </section>

      {/* Footer */}
      <footer className="footer">
        <p>&copy; Humama Khan & Humza Asrar</p>
      </footer>

      {/* CSS Styles */}
      <style jsx>{
        /* General Styles */
        body {
            margin: 0;
            font-family: 'Poppins', sans-serif;
            color: #fff;
            background: #000;
            scroll-behavior: smooth;
        }
        /* Hero Section */
        .hero {
            height: 100vh;
            width: 100%;
            display: flex;
            justify-content: center;
            align-items: center;
            text-align: center;
            background: linear-gradient(145deg, #1a1a1a, #333);
        }
        .hero-title {
            font-size: 4rem;
            font-weight: bold;
            margin: 0;
            text-transform: uppercase;
        }
        .hero-subtitle {
            font-size: 1.5rem;
            margin: 20px 0;
        }
        .hero-button {
            padding: 15px 30px;
            background: #0f0;
            color: #000;
            text-transform: uppercase;
            text-decoration: none;
            border-radius: 5px;
            font-weight: bold;
            transition: background 0.3s;
        }
        .hero-button:hover {
            background: #0c0;
        }
        /* File Upload Section */
        .upload-section {
            padding: 50px 20px;
            text-align: center;
            background: #111;
        }
        .upload-section h2 {
            font-size: 2.5rem;
            margin-bottom: 20px;
        }
        .drag-drop {
            border: 2px dashed #0f0;
            padding: 50px;
            border-radius: 10px;
            background: #222;
            cursor: pointer;
            transition: background 0.3s;
        }
        .drag-drop:hover {
            background: #333;
        }
        .drag-drop p {
            margin: 0;
            font-size: 1.2rem;
            color: #0f0;
        }
        .selected-file {
          margin-top: 15px;
          padding: 10px;
          background: #333;
          border: 1px solid #0f0;
          border-radius: 5px;
          display: inline-block;
          color: #0f0;
        }
        .process-btn {
            margin-top: 20px;
            padding: 10px 30px;
            background: #0f0;
            border: none;
            color: #000;
            font-size: 1rem;
            text-transform: uppercase;
            border-radius: 5px;
            cursor: pointer;
            transition: all 0.3s;
            min-width: 150px;
        }
        .process-btn:hover:not(:disabled) {
            background: #0c0;
        }
        .process-btn:disabled {
            background: #444;
            color: #666;
            cursor: not-allowed;
        }
        .processing-animation {
          display: flex;
          align-items: center;
          gap: 10px;
          justify-content: center;
        }
        .spinner {
          width: 20px;
          height: 20px;
          border: 3px solid #0f0;
          border-radius: 50%;
          border-top-color: transparent;
          animation: spin 1s linear infinite;
        }
        @keyframes spin {
          0% { transform: rotate(0deg); }
          100% { transform: rotate(360deg); }
        }
        /* Results Section */
        .results-section {
            padding: 50px 20px;
            background: #111;
            color: #fff;
            text-align: center;
        }
        .results-section h2 {
            font-size: 2.5rem;
            color: #0f0;
            margin-bottom: 30px;
        }
        .result-item {
            margin: 30px 0;
            padding: 20px;
            background: #222;
            border-radius: 10px;
            border: 1px solid #0f0;
            max-width: 800px;
            margin-left: auto;
            margin-right: auto;
        }
        .result-item h3 {
            color: #0f0;
            margin-top: 0;
            font-size: 1.5rem;
        }
        .transcription-box, .sentiment-box {
            background: #333;
            padding: 15px;
            border-radius: 5px;
            margin: 15px 0;
            text-align: left;
            white-space: pre-wrap;
        }
        .wordcloud-img {
            max-width: 100%;
            height: auto;
            border-radius: 10px;
            box-shadow: 0 0 15px rgba(0, 255, 0, 0.2);
        }
        .download-report-btn {
            display: inline-block;
            padding: 15px 30px;
            background: #0f0;
            color: #000;
            text-decoration: none;
            border-radius: 5px;
            font-weight: bold;
            text-transform: uppercase;
            margin: 20px 0;
            transition: all 0.3s ease;
        }
        .download-report-btn:hover {
            background: #0c0;
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0, 255, 0, 0.3);
        }
        /* About Section */
        .about-section {
            padding: 50px 20px;
            text-align: center;
            background: #111;
        }
        .about-section h2 {
            font-size: 2.5rem;
            margin-bottom: 20px;
        }
        /* Footer */
        .footer {
            padding: 20px;
            text-align: center;
            background: #111;
            border-top: 1px solid #0f0;
        }
      }</style>
    </div>
  );
};

export default App;
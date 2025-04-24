import React, { useState } from "react";
import axios from "axios";
import "./App.css";

const BACKEND_URL = "https://c451-35-201-189-28.ngrok-free.app/"; // Update with your ngrok URL

const App = () => {
  const [file, setFile] = useState(null);
  const [flaggedWordsInput, setFlaggedWordsInput] = useState("");
  const [transcription, setTranscription] = useState("");
  const [sentiment, setSentiment] = useState({});
  const [flaggedWords, setFlaggedWords] = useState({ counts: {}, occurrences: [] });
  const [keywords, setKeywords] = useState([]);
  const [topics, setTopics] = useState([]);
  const [topicLabels, setTopicLabels] = useState({});
  const [wordcloud, setWordcloud] = useState("");
  const [bubbleChart, setBubbleChart] = useState("");
  const [sentimentTime, setSentimentTime] = useState("");
  const [namedEntityWordCloud, setNamedEntityWordCloud] = useState("");
  const [namedEntityFrequency, setNamedEntityFrequency] = useState("");
  const [emotionHeatmap, setEmotionHeatmap] = useState("");
  const [nerSankey, setNerSankey] = useState("");
  const [emotionOverTime, setEmotionOverTime] = useState("");
  const [sentimentPieChart, setSentimentPieChart] = useState("");
  const [emotionRadarChart, setEmotionRadarChart] = useState("");
  const [hierarchicalDendrogram, setHierarchicalDendrogram] = useState("");
  const [pdfUrl, setPdfUrl] = useState("");
  const [xlsUrl, setXlsUrl] = useState("");
  const [loading, setLoading] = useState(false);
  // New: holds array of { text: "...", label: "PERSON" } from API
  //const [namedEntitiesList, setNamedEntitiesList] = useState([]);
  const [namedEntities, setNamedEntities] = useState([]); // for displaying "Entity (TYPE)"


  const handleFileChange = (event) => {
    const selectedFile = event.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
    }
  };

  const handleFlaggedWordsInputChange = (event) => {
    setFlaggedWordsInput(event.target.value);
  };

  const handleUpload = async () => {
    if (!file) {
      alert("Please select a file first!");
      return;
    }

    setLoading(true);
    const formData = new FormData();
    formData.append("file", file);
    formData.append("flagged_words", flaggedWordsInput); // Send flagged words

    try {
      const response = await axios.post(`${BACKEND_URL}/upload`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });


      console.log("🚀 /upload returned named_entities →", response.data.named_entities);


      setTranscription(response.data.transcription || "No transcription available");
      setSentiment(response.data.sentiment || {});
      setFlaggedWords(response.data.flagged_words || { counts: {}, occurrences: [] });
      setKeywords(response.data.keywords || []);
      setTopics(response.data.topics || []);
      setTopicLabels(response.data.topic_labels || {});
      setWordcloud(response.data.wordcloud ? `data:image/png;base64,${response.data.wordcloud}` : "");
      setBubbleChart(response.data.bubble_chart ? `data:image/png;base64,${response.data.bubble_chart}` : "");
      setSentimentTime(response.data.sentiment_time ? `data:image/png;base64,${response.data.sentiment_time}` : "");
      setNamedEntityWordCloud(response.data.named_entity_wordcloud ? `data:image/png;base64,${response.data.named_entity_wordcloud}` : "");
      setNamedEntityFrequency(response.data.named_entity_frequency ? `data:image/png;base64,${response.data.named_entity_frequency}` : "");
      setEmotionHeatmap(response.data.emotion_heatmap ? `data:image/png;base64,${response.data.emotion_heatmap}` : "");
      setNerSankey(response.data.ner_sankey ? `data:image/png;base64,${response.data.ner_sankey}` : "");
      setEmotionOverTime(response.data.emotion_over_time ? `data:image/png;base64,${response.data.emotion_over_time}` : "");
      setSentimentPieChart(response.data.sentiment_pie_chart ? `data:image/png;base64,${response.data.sentiment_pie_chart}` : "");
      setEmotionRadarChart(response.data.emotion_radar_chart ? `data:image/png;base64,${response.data.emotion_radar_chart}` : "");
      setHierarchicalDendrogram(response.data.hierarchical_dendrogram ? `data:image/png;base64,${response.data.hierarchical_dendrogram}` : "");
      // 👇 NEW: pull in the named entities array from the response
      setNamedEntities(response.data.named_entities || []);
      setPdfUrl(response.data.downloads?.pdf || "");
      setXlsUrl(response.data.downloads?.xls || "");

    } catch (error) {
      console.error("Error uploading file:", error);
      alert("File upload failed. Please check the backend and try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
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

        <div className="flagged-words-input">
          <label htmlFor="flaggedWords">Words to Flag (comma-separated):</label>
          <input
            type="text"
            id="flaggedWords"
            value={flaggedWordsInput}
            onChange={handleFlaggedWordsInputChange}
            placeholder="e.g., important, issue, problem"
          />
        </div>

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

          <div className="result-item wide">
            <h3>Transcription</h3>
            <div className="transcription-box">{transcription}</div>
          </div>

{/* 
          <div className="result-item wide">
    <h3>Named Entities</h3>
    <div className="named-entities-list">
      {namedEntities.length > 0 ? (
        namedEntities.map((ent, idx) => (
          <span key={idx} className="named-entities-list">
            {ent.text} ({ent.label})
            {idx < namedEntities.length - 1 && ', '}
          </span>
        ))
      ) : (
        <p>No entities found.</p>
      )}
    </div>
  </div> */}

  

          <div className="result-item wide">
            <h3>Named Entities</h3>

            {namedEntities.length > 0 ? (
              <ul className="named-entities-list">
                {namedEntities.map((ent, idx) => (
                  <li key={idx}>
                    {ent.text} ({ent.label})
                  </li>
                ))}
              </ul>
            ) : (
              <p>No named entities detected.</p>
            )}
          </div>




          <div className="result-item wide">
            <h3>Sentiment Analysis</h3>
            <div className="sentiment-box">
              {sentiment.roberta && (
                <p>
                  <strong>RoBERTa:</strong> {sentiment.roberta.label} (Confidence:{" "}
                  {sentiment.roberta.score ? sentiment.roberta.score.toFixed(2) : "N/A"})
                </p>
              )}
              {sentiment.pysentimiento && (
                <p>
                  <strong>Pysentimiento:</strong> {sentiment.pysentimiento.label} (Confidence:{" "}
                  {sentiment.pysentimiento.probas?.[sentiment.pysentimiento.label]?.toFixed(2) || "N/A"})
                </p>
              )}
              {sentiment.feelit && (
                <p>
                  <strong>Feel-It:</strong> {sentiment.feelit.label} (Confidence:{" "}
                  {sentiment.feelit.all_scores?.[sentiment.feelit.label]?.toFixed(2) || "N/A"})
                </p>
              )}
            </div>
          </div>

          {flaggedWords.occurrences.length > 0 && (
            <div className="result-item wide">
              <h3>Flagged Word Occurrences</h3>
              <div className="flagged-words-box">
                {flaggedWords.occurrences.map((occurrence, index) => (
                  <div key={index} className="flagged-occurrence">
                    <p>
                      <strong>Word:</strong> {occurrence.Word}
                    </p>
                    <p>
                      <strong>Start Time:</strong> {occurrence["Start Time"] !== null ? occurrence["Start Time"].toFixed(2) : "N/A"}
                    </p>
                    <p>
                      <strong>End Time:</strong> {occurrence["End Time"] !== null ? occurrence["End Time"].toFixed(2) : "N/A"}
                    </p>
                    <p>
                      <strong>Context:</strong> {occurrence.Context}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {keywords.length > 0 && (
            <div className="result-item wide">
              <h3>Keywords and Their Scores</h3>
              <ul className="keywords-list">
                {keywords.map((keyword) => (
                  <li key={keyword.text}>
                    {keyword.text}: {keyword.score.toFixed(2)}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {topics.length > 0 && topicLabels && Object.keys(topicLabels).length > 0 && (
            <div className="result-item wide">
              <h3>Topics</h3>
              <ul className="topics-list">
                {topics.map((topic) => (
                  <li key={topic.Topic}>
                    <strong>Topic {topic.Topic}:</strong> {topicLabels[topic.Topic] || "Unnamed Topic"} (Count: {topic.Count})
                  </li>
                ))}
              </ul>
            </div>
          )}

          {wordcloud && (
            <div className="result-item wide">
              <h3>General Word Cloud</h3>
              <img src={wordcloud} alt="Wordcloud" className="visualization-img" />
            </div>
          )}

          {bubbleChart && (
            <div className="result-item wide">
              <h3>Bubble Chart of Entity Types</h3>
              <img src={bubbleChart} alt="Bubble Chart" className="visualization-img" />
            </div>
          )}

          {sentimentTime && (
            <div className="result-item wide">
              <h3>Sentiment Over Time (RoBERTa)</h3>
              <img src={sentimentTime} alt="Sentiment Over Time" className="visualization-img" />
            </div>
          )}

          {namedEntityWordCloud && (
            <div className="result-item wide">
              <h3>Named Entity Word Cloud</h3>
              <img src={namedEntityWordCloud} alt="Named Entity Word Cloud" className="visualization-img" />
            </div>
          )}

          {namedEntityFrequency && (
            <div className="result-item wide">
              <h3>Top 10 Named Entity Frequencies</h3>
              <img src={namedEntityFrequency} alt="Named Entity Frequency" className="visualization-img" />
            </div>
          )}

          {emotionHeatmap && (
            <div className="result-item wide">
              <h3>Emotion Score Heatmap</h3>
              <img src={emotionHeatmap} alt="Emotion Heatmap" className="visualization-img" />
            </div>
          )}

          {nerSankey && (
            <div className="result-item wide">
              <h3>NER Sentiment Sankey Diagram</h3>
              <img src={nerSankey} alt="NER Sankey Diagram" className="visualization-img" />
            </div>
          )}

          {emotionOverTime && (
            <div className="result-item wide">
              <h3>Emotion Intensity Over Text Progression</h3>
              <img src={emotionOverTime} alt="Emotion Over Time" className="visualization-img" />
            </div>
          )}

          {sentimentPieChart && (
            <div className="result-item wide">
              <h3>Sentiment Distribution (RoBERTa)</h3>
              <img src={sentimentPieChart} alt="Sentiment Pie Chart" className="visualization-img" />
            </div>
          )}

          {emotionRadarChart && (
            <div className="result-item wide">
              <h3>Emotion Radar Chart</h3>
              <img src={emotionRadarChart} alt="Emotion Radar Chart" className="visualization-img" />
            </div>
          )}

          {hierarchicalDendrogram && (
            <div className="result-item wide">
              <h3>Hierarchical Dendrogram of Emotions</h3>
              <img src={hierarchicalDendrogram} alt="Hierarchical Dendrogram" className="visualization-img" />
            </div>
          )}

          <div className="download-buttons wide">
            {pdfUrl && (
              <a href={pdfUrl} className="download-report-btn" download>
                Download PDF Report
              </a>
            )}

            
            {xlsUrl && (
              <a href={xlsUrl} className="download-report-btn" download>
                Download XLS Report
              </a>
            )}
          </div>
        </section>
      )}

      {/* About Section */}
      <section className="about-section wide">
        <h2>Why IntelliSense?</h2>
        <p>
          Experience seamless transcription, translation, and sentiment analysis powered by state-of-the-art AI.
        </p>
      </section>

      {/* Footer */}
      <footer className="footer wide">
        <p>&copy; Humama Khan & Humza Asrar</p>
      </footer>
    </div>
  );
};

export default App;
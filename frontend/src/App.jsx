
import { useState, useEffect } from "react";
import axios from "axios";
import {
  Activity,
  UploadCloud,
  Brain,
  ShieldAlert,
  Microscope,
  BarChart3,
  ScanLine,
  LoaderCircle,
  X
} from "lucide-react";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer
} from "recharts";

import "./App.css";

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [model, setModel] = useState("cnn");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const performance = [
    { metric: "Accuracy", RF: 93.26, CNN: 95.91 },
    { metric: "Precision", RF: 9.56, CNN: 17.53 },
    { metric: "Recall", RF: 25, CNN: 24.11 },
    { metric: "Balanced Acc.", RF: 59.89, CNN: 60.80 }
  ];

  useEffect(() => {
    if (!image) {
      setPreview(null);
      return;
    }

    const url = URL.createObjectURL(image);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [image]);

  const selectImage = (file) => {
    if (!file) return;

    setError("");
    setResult(null);

    if (!["image/jpeg", "image/png"].includes(file.type)) {
      setError("Please select a JPG or PNG image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Image size must be less than 10 MB.");
      return;
    }

    setImage(file);
  };

  const analyzeImage = async () => {
    if (!image) {
      setError("Please upload an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();

    formData.append("image", image);
    formData.append("model", model);

    try {
      const response = await axios.post(
        "http://127.0.0.1:5000/predict",
        formData
      );

      setResult(response.data);
    } catch (err) {
      setError(
        err.response?.data?.error ||
        "Unable to connect to the Flask backend."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="website">

      <nav className="navbar">
        <a className="logo" href="#home">
          <Activity size={30} />
          DermaScan <span>AI</span>
        </a>

        <div className="nav-links">
          <a href="#home">Home</a>
          <a href="#analysis">Analysis</a>
          <a href="#performance">Performance</a>
          <a href="#about">About</a>
        </div>

        <span className="nav-tag">
          Research Project
        </span>
      </nav>

      <main className="container">

        <section className="hero" id="home">
          <div className="hero-content">
            <span className="hero-tag">
              ARTIFICIAL INTELLIGENCE & DERMATOLOGY
            </span>

            <h1>
              Intelligent Skin <br />
              <span>Lesion Analysis</span>
            </h1>

            <p>
              Exploring artificial intelligence for skin
              lesion classification using Machine Learning
              and Deep Learning.
            </p>

            <a className="primary-btn" href="#analysis">
              <ScanLine size={20} />
              Start Analysis
            </a>
          </div>

          <div className="hero-visual">
            <div className="circle outer-circle">
              <div className="circle inner-circle">
                <Microscope size={100} />
              </div>
            </div>
          </div>
        </section>

        <section className="stats">

          <div className="stat-card">
            <Brain />
            <h2>95.91%</h2>
            <p>CNN Test Accuracy</p>
          </div>

          <div className="stat-card">
            <BarChart3 />
            <h2>93.26%</h2>
            <p>Random Forest Accuracy</p>
          </div>

          <div className="stat-card">
            <Microscope />
            <h2>33,126</h2>
            <p>Dataset Images</p>
          </div>

          <div className="stat-card">
            <Activity />
            <h2>2</h2>
            <p>Trained AI Models</p>
          </div>

        </section>

        <div className="warning">
          <ShieldAlert size={28} />
          <p>
            <strong>Academic research only.</strong>
            {" "}These models have low cancer detection
            recall and cannot diagnose or rule out cancer.
            Consult a qualified dermatologist.
          </p>
        </div>

        <section id="analysis" className="section">

          <div className="section-heading">
            <span>AI ANALYSIS</span>
            <h2>Analyze a Skin Lesion</h2>
            <p>
              Upload a sample image and select an AI model.
            </p>
          </div>

          <div className="analysis-grid">

            <div className="panel">

              <h3>Upload Image</h3>

              <div
                className="upload-area"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  if (!loading) {
                    selectImage(e.dataTransfer.files[0]);
                  }
                }}
              >

                {preview ? (
                  <div className="preview-box">

                    <img
                      src={preview}
                      alt="Uploaded skin lesion"
                    />

                    <button
                      className="remove-btn"
                      disabled={loading}
                      onClick={() => {
                        setImage(null);
                        setResult(null);
                        setError("");
                      }}
                    >
                      <X size={18} />
                    </button>

                  </div>
                ) : (
                  <>
                    <UploadCloud size={55} />

                    <h3>Drag and drop your image</h3>

                    <p>or browse from your computer</p>

                    <label className="browse-btn">
                      Browse Image

                      <input
                        type="file"
                        accept="image/jpeg,image/png"
                        hidden
                        onChange={(e) =>
                          selectImage(e.target.files[0])
                        }
                      />
                    </label>

                    <small>JPG, PNG — Maximum 10 MB</small>
                  </>
                )}

              </div>

              {image && (
                <p className="filename">{image.name}</p>
              )}

            </div>

            <div className="panel">

              <h3>Select AI Model</h3>

              <label className="model-option">
                <input
                  type="radio"
                  name="model"
                  value="cnn"
                  checked={model === "cnn"}
                  disabled={loading}
                  onChange={() => {
                    setModel("cnn");
                    setResult(null);
                  }}
                />

                <div>
                  <strong>CNN MobileNetV2</strong>
                  <p>Deep Learning Model</p>
                  <small>95.91% Test Accuracy</small>
                </div>
              </label>

              <label className="model-option">
                <input
                  type="radio"
                  name="model"
                  value="random_forest"
                  checked={model === "random_forest"}
                  disabled={loading}
                  onChange={() => {
                    setModel("random_forest");
                    setResult(null);
                  }}
                />

                <div>
                  <strong>Random Forest</strong>
                  <p>Machine Learning Model</p>
                  <small>93.26% Test Accuracy</small>
                </div>
              </label>

              <button
                className="analyze-btn"
                onClick={analyzeImage}
                disabled={loading || !image}
              >
                {loading ? (
                  <>
                    <LoaderCircle className="spinner" />
                    Analyzing Image...
                  </>
                ) : (
                  <>
                    <ScanLine size={22} />
                    Analyze Image
                  </>
                )}
              </button>

              {error && (
                <p className="error-message">{error}</p>
              )}

            </div>
          </div>

          {result && (
            <div className="result-panel">

              <h2>Experimental Model Result</h2>

              <div className="prediction">
                Predicted class: {result.prediction}
              </div>

              <div className="result-details">
                <p>
                  Model: <strong>{result.model}</strong>
                </p>

                <p>
                  Malignant model score:
                  {" "}{result.malignant_score}%
                </p>

                <p>
                  Decision threshold:
                  {" "}{result.threshold}
                </p>

                <p>
                  Dataset test accuracy:
                  {" "}{result.test_accuracy}%
                </p>
              </div>

              <div className="warning">
                <ShieldAlert />

                <p>
                  This experimental prediction is not a
                  diagnosis. The model score is not a
                  verified probability of cancer.
                  A benign prediction does not rule
                  out cancer.
                </p>
              </div>

            </div>
          )}

        </section>

        <section id="performance" className="section">

          <div className="section-heading">
            <span>MODEL EVALUATION</span>
            <h2>Performance Comparison</h2>
            <p>
              Results from 5,180 held-out testing images.
            </p>
          </div>

          <div className="panel chart-panel">

            <ResponsiveContainer width="100%" height={350}>
              <BarChart data={performance}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="metric" />
                <YAxis domain={[0, 100]} unit="%" />
                <Tooltip />
                <Legend />

                <Bar
                  dataKey="RF"
                  name="Random Forest"
                  fill="#64748b"
                  radius={[5, 5, 0, 0]}
                />

                <Bar
                  dataKey="CNN"
                  name="CNN MobileNetV2"
                  fill="#0d9488"
                  radius={[5, 5, 0, 0]}
                />

              </BarChart>
            </ResponsiveContainer>

          </div>

          <div className="panel table-panel">
            <table>
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Random Forest</th>
                  <th>CNN</th>
                </tr>
              </thead>

              <tbody>
                <tr>
                  <td>Accuracy</td>
                  <td>93.26%</td>
                  <td>95.91%</td>
                </tr>

                <tr>
                  <td>Precision</td>
                  <td>9.56%</td>
                  <td>17.53%</td>
                </tr>

                <tr>
                  <td>Recall</td>
                  <td>25.00%</td>
                  <td>24.11%</td>
                </tr>

                <tr>
                  <td>F1 Score</td>
                  <td>0.1383</td>
                  <td>0.2030</td>
                </tr>

                <tr>
                  <td>Balanced Accuracy</td>
                  <td>59.89%</td>
                  <td>60.80%</td>
                </tr>

                <tr>
                  <td>ROC-AUC</td>
                  <td>0.8431</td>
                  <td>0.8286</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="warning">
            <ShieldAlert />
            <p>
              The CNN missed 85 of 112 malignant test
              images. High overall accuracy is influenced
              by dataset imbalance and does not establish
              clinical reliability.
            </p>
          </div>

        </section>

        <section id="about" className="section">

          <div className="section-heading">
            <span>OUR RESEARCH</span>
            <h2>About the Project</h2>
          </div>

          <div className="about-grid">

            <div className="panel">
              <Brain size={35} />
              <h3>Artificial Intelligence</h3>
              <p>
                Random Forest and MobileNetV2 are used
                to explore binary skin lesion
                classification.
              </p>
            </div>

            <div className="panel">
              <Microscope size={35} />
              <h3>ISIC 2020 Dataset</h3>
              <p>
                The project uses 33,126 skin lesion
                images for dataset preparation,
                training and evaluation.
              </p>
            </div>

            <div className="panel">
              <Activity size={35} />
              <h3>Project Objective</h3>
              <p>
                To compare machine learning and deep
                learning techniques and understand
                their performance and limitations.
              </p>
            </div>

          </div>

        </section>

      </main>

      <footer>
        <h3>DermaScan AI</h3>
        <p>Skin Cancer Detection — AI Academic Project</p>
        <p>For educational and research purposes only.</p>
      </footer>

    </div>
  );
}

export default App;

# **Native Language Identification & Accent-Aware Cuisine Recommendation**

## **Project Overview**

This project develops a system to identify the native language (L1) of Indian speakers speaking English by analyzing accent patterns. It leverages **HuBERT**, a self-supervised speech model, combined with a **BiLSTM (Bidirectional Long Short-Term Memory)** network and an **Attention Mechanism** to classify accents.

The system is designed to:

1. **Identify Accents:** Classify speakers into native language groups (e.g., Hindi, Tamil, Telugu, Malayalam, Kannada).  
2. **Analyze Layers:** Perform a layer-wise analysis of HuBERT to determine which layers best capture accent information.  
3. **Real-world Application:** An "Accent-Aware Cuisine Recommendation System" that suggests regional dishes based on the detected accent.

## **Features**

* **Advanced Audio Classification:** Uses state-of-the-art HuBERT embeddings.  
* **Attention Mechanism:** Focuses on the most relevant parts of the audio sequence for classification.  
* **Layer-wise Analysis:** Automated script to train and evaluate models on different HuBERT layers.  
* **Web Application Evolution:** The project initially utilized **Gradio** for rapid prototyping and has since switched to **FastAPI** to provide a robust, high-performance web backend.  
* **Cuisine Recommendation:** Demonstrates a practical use case for accent detection.

## **Model Architecture**

The model consists of three main stages:

1. **Feature Extraction:** Raw audio is processed by a pre-trained facebook/hubert-base-ls960 model. We extract hidden states from specific transformer layers (e.g., Layer 7 or all layers for analysis).  
2. **Sequence Modeling:** A **BiLSTM** (2 layers, 384 hidden units) processes the sequence of HuBERT embeddings to capture temporal dependencies.  
3. **Attention & Classification:** An **Attention Layer** computes a weighted sum of the LSTM outputs to create a context vector, which is passed to a generic **Linear Layer** for final classification into 6 native language classes.

**Dataset:** IIIT-H Indic Accent DB (Indian English speech recordings).

## **Dataset & Preprocessing**

To prepare the data for the HuBERT model, the following preprocessing steps were applied to the **labeled audio dataset**:

* **Resampling:** All original audio files were resampled to **16kHz**. This is a strict requirement for the pre-trained HuBERT model to function correctly.  
* **Storage:** The resampled audio files were saved in a dedicated folder named resampled\_audio.  
* **Indexing:** The paths to these resampled files and their corresponding labels were processed and saved as .pt files (filepaths.pt and labels.pt) to streamline the training process.

## **Installation Guide**

This project requires **Python 3.8+** and uses **Miniconda** for environment management.

### **Step 1: Install Miniconda**

If you do not have Miniconda installed:

1. Download the Miniconda installer for your operating system (Windows, macOS, or Linux) from the [official website](https://docs.conda.io/en/latest/miniconda.html).  
2. Run the installer and follow the on-screen instructions.  
3. Open the **Anaconda Prompt** (Windows) or **Terminal** (macOS/Linux).

### **Step 2: Create a Virtual Environment**

Run the following command to create a clean environment named accent\_recognition:

conda create \-n accent\_recognition python=3.9 \-y

Activate the environment:

conda activate accent\_recognition

### **Step 3: Install PyTorch**

Install PyTorch. The command depends on whether you have a GPU (NVIDIA CUDA) or use CPU.

**For CPU only (Safe default):**

pip install torch torchvision torchaudio \--index-url \[https://download.pytorch.org/whl/cpu\](https://download.pytorch.org/whl/cpu)

**For GPU (CUDA 11.8):**

pip install torch torchvision torchaudio \--index-url \[https://download.pytorch.org/whl/cu118\](https://download.pytorch.org/whl/cu118)

*(Check [pytorch.org](https://pytorch.org/get-started/locally/) if you need a different CUDA version)*

### **Step 4: Install Dependencies**

Install the remaining required Python libraries (including both Gradio and FastAPI):

pip install transformers librosa soundfile scikit-learn matplotlib seaborn gradio fastapi uvicorn tqdm

**Required Packages:**

* transformers: For loading the HuBERT model.  
* librosa & soundfile: For audio loading and processing.  
* fastapi & uvicorn: For the production web application.  
* gradio: For the initial prototype interface.  
* scikit-learn: For metrics (F1 score, confusion matrix) and data splitting.  
* tqdm: For progress bars.  
* matplotlib & seaborn: For plotting confusion matrices.

## **Usage (Core Project)**

### **1\. Feature Extraction**

First, you must extract features from your dataset. This script processes the audio files from the resampled\_audio folder through the HuBERT model and saves the tensors.

python extract\_all\_layers.py

*Note: Ensure you have filepaths.pt and labels.pt (pointing to your resampled\_audio files) in the root directory before running this.*

### **2\. Layer Analysis (Optional)**

To find out which HuBERT layer performs best for accent detection, run the analysis script. This will train a separate model for each layer (0-12) and report the F1 scores.

python run\_layer\_analysis.py

### **3\. Train the Final Model**

Once you have selected the best features (or if you are using the default sequence), train the final classifier:

python train\_model.py

* This trains the model for 30 epochs.  
* Saves the best model to accent\_classifier\_advanced.pth.  
* Generates a confusion\_matrix.png.

### **4\. Run the Web Application**

You can run the initial prototype (Gradio) using the command below.

python web\_app.py

*Note: The project has evolved to use **FastAPI** for better performance and scalability. While web\_app.py contains the Gradio prototype, the architecture supports serving the model via FastAPI endpoints.*

## **File Structure (Core Project)**

| File Name | Description |
| :---- | :---- |
| extract\_all\_layers.py | Loads audio files from resampled\_audio, passes them through HuBERT, and saves the hidden states for all 12 layers to disk (.pt files). |
| run\_layer\_analysis.py | Iterates through extracted layer features, trains a classifier for each, and prints a comparative performance report. |
| train\_model.py | The main training script. Loads features, splits data (stratified), trains the BiLSTM+Attention model, and evaluates performance. |
| web\_app.py | A Gradio-based web interface prototype. It loads the trained model, processes user input audio, and displays the predicted native language. |
| confusion\_matrixnew.png | An example output showing the classification performance of the model across different classes. |
| Project\_description.pdf | The original project problem statement and scope. |

## **Example Directory Layout**

Ensure your folder looks like this before running:

/project\_root  
│  
├── resampled\_audio/      \<-- Folder containing 16kHz .wav files  
├── extract\_all\_layers.py  
├── run\_layer\_analysis.py  
├── train\_model.py  
├── web\_app.py  
├── filepaths.pt          \<-- List of paths to files in resampled\_audio/  
├── labels.pt             \<-- Corresponding labels (0-5)  
└── README.md

# **Accent-Aware Cuisine Recommendation — Model & Demo**

## **Module Overview**

This module implements the real-world application of the Native Language Identification project: an **Accent-Aware Cuisine Recommendation System**.

The system analyzes a user's spoken English to detect their specific Indian accent (e.g., Malayalam-English, Punjabi-English). Based on the detected accent, it infers the user's probable regional background and provides personalized cuisine recommendations.

**Live Demo:** [Click here to view the deployed App on Hugging Face Spaces](https://huggingface.co/spaces/SreeKrishnanM/HuBERT-accent)

## **Features**

* **Real-Time Accent Detection:** Uses a trained HuBERT \+ BiLSTM model to classify speech into 6 Indian regional accents.  
* **Contextual Recommendation:** Maps the detected region to specific cultural cuisine suggestions (e.g., "Kerala" accent → "Appam, Puttu").  
* **Dual Input Modes:** Supports both real-time microphone recording and audio file uploads (.wav, .mp3).  
* **FastAPI Backend:** Built on FastAPI for high-performance, asynchronous inference.  
* **Interactive UI:** A clean, responsive HTML/JS interface with audio visualization.

## **Architecture & Logic**

How the system transforms speech into a recommendation:

1. **Input Processing (index.html):**  
   * The frontend captures audio (via MediaRecorder API) or accepts a file upload.  
   * The audio is sent as a FormData object to the /predict/ endpoint of the API.  
2. **Inference Pipeline (api.py):**  
   * **Preprocessing:** The backend uses librosa to load the audio, resample it to **16kHz**, and trim silence. It pads or truncates the audio to a fixed length (80,000 samples).  
   * **Feature Extraction:** The pre-trained **HuBERT Base** model extracts hidden states from the audio. We specifically use **Layer 1**, as our layer-wise analysis demonstrated that this early layer captures phonetic nuances of accent better than the deeper, semantic layers.  
   * **Classification:** These features are passed to our custom **BiLSTM \+ Attention Classifier**. The model outputs a probability distribution over the 6 accent classes.  
3. **Recommendation Engine:**  
   * The system identifies the class with the highest confidence score.  
   * It looks up the corresponding cuisine in a predefined dictionary:  
     recommendations \= {  
         'kerala': "Appam, Puttu, or Avial",  
         'tamil': "Dosa, Idli, or Sambar",  
         \# ... other mappings  
     }

   * The result is returned as a JSON response containing the detected accent, confidence score, and food recommendation.

## **Installation (App Module)**

### **Prerequisites**

* Python 3.10+  
* ffmpeg (Required for audio processing)

### **Option 1: Standard Pip Installation**

1. Navigate to the web app directory:  
   cd web\_app

2. Install the required dependencies:  
   pip install \-r requirements.txt

### **Option 2: Using Miniconda (Recommended)**

Miniconda is highly recommended as it handles non-Python dependencies (like ffmpeg) more reliably.

1. **Create and Activate Environment:**  
   conda create \-n accent\_app python=3.10 \-y  
   conda activate accent\_app

2. **Install FFmpeg and Dependencies:**  
   conda install \-c conda-forge ffmpeg  
   pip install \-r requirements.txt

## **Usage (Running Locally)**

You can run the application directly using Python. This method utilizes the uvicorn server embedded within the script.

1. Start the Server:  
   Ensure your environment is activated (conda activate accent\_app), then run:  
   python api.py

2. **Access the App:**  
   * Look at your terminal output. You should see a message like: INFO: Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)  
   * **Hold Ctrl (or Cmd on Mac) and click the link** http://127.0.0.1:8000 in your terminal to open it in your default browser.  
3. **Test:**  
   * Click the **Microphone** button to record 5 seconds of speech.  
   * Or click **Upload File** to test with an existing audio clip.  
   * The system will display the detected accent and the suggested dish.

## **File Structure (App Module)**

| File Name | Description |
| :---- | :---- |
| api.py | The **FastAPI backend**. Initializes the PyTorch models, defines the prediction logic, and handles API requests. Contains the if \_\_name\_\_ \== "\_\_main\_\_": block to run the server. |
| index.html | The **Frontend**. A self-contained HTML file containing the UI structure, styling (CSS), and logic (JavaScript) to record audio and communicate with the API. |
| requirements.txt | Lists all Python dependencies required to run the app (e.g., fastapi, torch, transformers). |
| Dockerfile | Configuration for containerizing the application. Used for deploying to platforms like Hugging Face Spaces. |
| .gitattributes | Configures Git Large File Storage (LFS) to handle large model files. |

## **Deployment**

This application is designed to be easily deployed using Docker. The included Dockerfile sets up a Python 3.10 environment, installs system-level dependencies like ffmpeg, and launches the Uvicorn server.

To build and run with Docker locally:

docker build \-t accent-app .  
docker run \-p 7860:7860 accent-app

Then access at http://localhost:7860.

# **Word-Level vs. Sentence-Level Accent Detection**

## **Module Overview**

This module conducts a comparative analysis to determine how the duration of speech input affects accent identification performance.

The core objective is to analyze whether the model performs better when trained on **short clips** (approx. 2 seconds, representing "Word-Level" or short phrase data) versus **longer clips** (approx. 5 seconds, representing "Sentence-Level" data). This helps understand if the model relies more on immediate phonetic cues (vowel quality) or longer-term prosodic features (rhythm and intonation).

## **Experiment Details**

Both experiments utilize the same underlying architecture (**HuBERT Layer 7 \+ BiLSTM \+ Attention**) to ensure a fair comparison. The only variable is the input length and preprocessing strategy.

### **1\. Sentence-Level (Baseline)**

* **Duration:** \~5 seconds  
* **Sample Length:** 80,000 samples (at 16kHz)  
* **Focus:** Captures prosody, stress patterns, and flow of speech.

### **2\. Word-Level (Experimental)**

* **Duration:** \~2 seconds  
* **Sample Length:** 32,000 samples (at 16kHz)  
* **Focus:** Captures phonetic nuances, vowel quality, and specific pronunciation.

## **Comparative Results**

Experiments were conducted to compare model performance when trained on these two distinct timescales. The results are summarized below:

| Comparison Criteria | Word-Level (2s) | Sentence-Level (5s) |
| :---- | :---- | :---- |
| **Accuracy (F1)** | 0.9883 | 0.9914 |
| **Robustness** | Moderate; sensitive to limited phonetic context. | High; captures rhythm and intonation patterns over time. |
| **Interpretability** | Focused on vowel quality/pronunciation. | Focused on prosody, stress patterns, and flow. |

### **Conclusion**

**Sentence-level speech provides stronger and more stable accent cues, resulting in higher accuracy.** While the word-level model performs surprisingly well (indicating that phonetic cues are strong), the sentence-level model benefits from the additional context provided by prosody and rhythm.

## **File Structure (Word vs Sentence)**

| File Name | Description |
| :---- | :---- |
| extract\_features\_sequence.py | **Sentence-Level Extraction:** Processes audio to 5 seconds (80k samples) and extracts HuBERT features. |
| feature\_extraction\_WORD.py | **Word-Level Extraction:** Processes audio to 2 seconds (32k samples) and extracts HuBERT features. |
| train\_advanced\_model.py | **Sentence-Level Training:** Trains the classifier on the 5-second feature set. |
| training\_WORD.py | **Word-Level Training:** Trains the classifier on the 2-second feature set. |
| confusion\_matrix.png | Confusion matrix for the Sentence-Level model. |
| confusion\_matrix\_WORD.png | Confusion matrix for the Word-Level model. |

## **Step-by-Step Reproduction Guide (For Evaluators)**

Follow these instructions to run the experiments from scratch.

### **1\. Environment Setup**

First, ensure you have **Miniconda** installed. If not, download it from [conda.io](https://docs.conda.io/en/latest/miniconda.html).

1. **Open your terminal** (Anaconda Prompt on Windows).  
2. **Create a new environment** with Python 3.9:  
   conda create \-n accent\_experiment python=3.9 \-y

3. **Activate the environment:**  
   conda activate accent\_experiment

### **2\. Install Dependencies**

Install the required libraries using pip.

**For systems with NVIDIA GPU (Recommended):**

pip install torch torchvision torchaudio \--index-url \[https://download.pytorch.org/whl/cu118\](https://download.pytorch.org/whl/cu118)  
pip install transformers librosa soundfile scikit-learn matplotlib seaborn tqdm

**For CPU-only systems:**

pip install torch torchvision torchaudio  
pip install transformers librosa soundfile scikit-learn matplotlib seaborn tqdm

### **3\. Data Prerequisites**

Ensure the following files are present in your root directory before running the scripts:

* filepaths.pt: A list of file paths to your raw audio files.  
* labels.pt: A list of corresponding integer labels (0-5).

*(Note: These files are typically generated during the initial data preprocessing stage of the main project).*

### **4\. Running Scenario A: Sentence-Level (5s)**

Step 1: Extract Features  
Run the extraction script to process audio into 5-second chunks and pass them through HuBERT.  
python extract\_features\_sequence.py

* **Output:** Creates hubert\_features\_sequence.pt (a large tensor file) and labels.pt.

Step 2: Train Model  
Train the BiLSTM classifier on the extracted 5-second features.  
python train\_advanced\_model.py

* **Output:**  
  * Prints training logs (Loss, Acc, F1) for 30 epochs.  
  * Saves the best model to accent\_classifier\_advanced.pth.  
  * Generates confusion\_matrix.png.

### **5\. Running Scenario B: Word-Level (2s)**

Step 1: Extract Features  
Run the word-level extraction script to process audio into shorter 2-second chunks.  
python feature\_extraction\_WORD.py

* **Output:** Creates hubert\_features\_sequence\_WORD.pt (a large tensor file).

Step 2: Train Model  
Train the BiLSTM classifier on the extracted 2-second features.  
python training\_WORD.py

* **Output:**  
  * Prints training logs (Loss, Acc, F1) for 25 epochs.  
  * Saves the best model to accent\_classifier\_advanced\_WORD.pth.  
  * Generates confusion\_matrix\_WORD.png.

### **6\. Comparing Results**

After running both scenarios, you can compare the final F1 scores printed in the terminal and visually compare confusion\_matrix.png (Sentence-Level) vs confusion\_matrix\_WORD.png (Word-Level) to see which model performed better.

# **HuBERT vs. MFCC: A Comparative Analysis for Accent Identification**

## **Module Overview**

This module focuses on evaluating the effectiveness of modern **Self-Supervised Learning (SSL)** representations against traditional **Handcrafted Acoustic Features** for the task of Native Language Identification (NLI).

Specifically, we compare:

1. **HuBERT (Hidden-Unit BERT):** A state-of-the-art self-supervised speech model.  
2. **MFCC (Mel-Frequency Cepstral Coefficients):** The traditional standard for speech processing features.

## **Performance Comparison**

Our experiments demonstrate a clear superiority of the self-supervised approach for this complex classification task.

| Feature Type | Model Architecture | F1 Score | Accuracy |
| :---- | :---- | :---- | :---- |
| **HuBERT (Layer 1\)** | BiLSTM \+ Attention | **0.99** | **99.1%** |
| **MFCC** | BiLSTM | 0.96 | 96.0% |

### **Why HuBERT Outperforms MFCC**

While MFCCs are excellent at capturing the spectral envelope of speech (the "shape" of the sound), they have limitations that HuBERT overcomes:

1. **Contextual Awareness:**  
   * **MFCCs** are local features calculated on small frames (typically 20-30ms) independent of the surrounding context. They lack long-range temporal information.  
   * **HuBERT** uses a Transformer architecture with self-attention mechanism. This allows it to learn representations that are contextually aware of the entire utterance, capturing how phonemes influence each other (co-articulation), which is crucial for accent detection.  
2. **Learning vs. Engineering:**  
   * **MFCCs** are "handcrafted" based on human auditory perception theory (Mel scale). They are fixed and cannot adapt to the specific nuances of the dataset.  
   * **HuBERT** is "learned" from thousands of hours of speech data. It discovers hidden acoustic units and patterns that may not be obvious to human engineers but are highly discriminative for distinguishing accents.  
3. **Robustness:**  
   * **HuBERT** representations are generally more robust to speaker variation and noise compared to raw spectral features like MFCCs.

## **File Structure for Comparison**

| File Name | Description |
| :---- | :---- |
| extract\_features\_mfcc.py | Extracts 20-dimensional MFCC features from the audio dataset using librosa. |
| train\_advanced\_model\_mfcc.py | Trains a BiLSTM classifier specifically designed for MFCC input dimensions. |
| save\_advanced\_model\_mfcc.py | Retrains the MFCC model on the full dataset and saves the final .pth file for deployment/testing. |
| extract\_all\_layers.py | *(From main project)* Used to generate the HuBERT features for the comparison baseline. |

## **Step-by-Step Reproduction Guide (MFCC vs HuBERT)**

To validate these results, you can train the MFCC model from scratch using the provided scripts.

### **1\. Environment Setup**

First, ensure you are using the correct Conda environment. If you haven't set it up yet, see the main README.

conda activate accent\_recognition

Install Required Libraries:  
Run the following command to install the specific packages needed for MFCC extraction and classification (if not already installed):  
pip install torch librosa scikit-learn tqdm numpy

### **2\. Feature Extraction (MFCC)**

Run the extraction script to generate standard MFCC tensors from your audio files.

python extract\_features\_mfcc.py

* **Input:** Reads filepaths.pt (created in the main project setup).  
* **Process:** Loads audio, resamples to 16kHz, trims silence, and computes 20 MFCCs.  
* **Output:** Saves mfcc\_features\_clean.pt.

### **3\. Train MFCC Classifier**

Train the baseline BiLSTM model using the extracted MFCCs.

python train\_advanced\_model\_mfcc.py

* **Process:** Splits data (80/20), trains for 20 epochs.  
* **Output:** Prints validation metrics (Accuracy, F1) for comparison.

### **4\. Save Final MFCC Model (Optional)**

If you wish to save the trained MFCC model for future use:

python save\_advanced\_model\_mfcc.py

* **Output:** Saves the model state dictionary to accent\_classifier\_advanced\_mfcc.pth.

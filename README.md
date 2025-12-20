---

# Silent Speech Recognition (SSR) Project 🎤🤐

---

## 1. Introduction 📝

Silent Speech Recognition (SSR) enables communication **without audible speech** by interpreting signals such as **ultrasound tongue movements, EMG muscle activity, and lip videos**.

**Goal:** Develop models that **accurately convert silent articulatory signals into text or synthesized speech**, useful in noisy environments or for individuals with speech impairments.

**Objectives:**

* 🧩 Develop robust pipelines for multiple data modalities (ultrasound, EMG, and video)
* 🤖 Train neural networks to map signals to text using sequence modeling
* 📊 Evaluate performance using **Character Error Rate (CER)** and **Word Error Rate (WER)**
* 🎧 Generate synthetic speech from predicted text using TTS systems

---

## 2. Data and Preprocessing 📊

### 2.1 TaL80 Ultrasound Dataset 🖼️

* Ultrasound recordings (.ult) paired with text transcripts
* Each sequence truncated to **maximum 5 seconds** (~300 frames) for memory efficiency
* Preprocessing: **resizing, normalization, padding** for uniform input

### 2.2 EMG Dataset ⚡

* EMG features (.npy) with labels (.json)
* Loaded, normalized, padded to match maximum sequence length
* Signals aligned with labels for supervised training

### 2.3 SSR70000 Video Dataset 🎥

* Lip videos processed into frames and optionally converted to MFCC features
* Frames normalized and padded for sequence input to neural networks


## 3. Modeling Approaches 🤖

### 3.1 Ultrasound to Text (TaL80)

* **Architecture:** CNN → BiLSTM → CTC
* CNN: extract spatial features
* BiLSTM: capture temporal dependencies
* CTC: sequence alignment without pre-segmented data
* **Output:** Predicted character sequence

### 3.2 EMG to Text and Speech

* **Architecture:** LSTM → Dense → Softmax
* LSTM models sequential EMG signals → predicts text
* Text converted to audio via **gTTS**
* Enables **silent muscle movement → audible speech**

### 3.3 Video to Text/Audio (SSR70000)

* **Architecture:** CNN-LSTM → CTC for text prediction
* Frame-level CNN features + temporal LSTM patterns
* Output text sequences can be converted to speech



## 4. Evaluation 📈

* **Metrics:**

  * Character Error Rate (CER)
  * Word Error Rate (WER)
  * CTC loss for sequence modeling

**Example Table:**

| Ground Truth | Prediction  | CER | WER |
| ------------ | ----------- | --- | --- |
| hello world  | hello world | 0.0 | 0.0 |

* Both **quantitative metrics** and **sample predictions** included

---

## 5. Implementation Highlights ⚡

* Memory-efficient data loading (ultrasound & EMG)
* Flexible **collate functions** for variable-length batches
* Gradient accumulation for large sequences with limited GPU memory
* Checkpointing to resume interrupted training
* Optional TTS synthesis for predicted text

---

## 6. Installation and Setup 💻

```bash
git clone <repo_url>
cd <repo_folder>
pip install -r requirements.txt
```

**Dependencies:** Python ≥ 3.8, PyTorch, TensorFlow/Keras, NumPy, OpenCV, librosa, soundfile, gTTS, jiwer

---

## 7. Usage ▶️

1. Preprocess datasets using notebooks:

   * `SavingTal80_Dataset.ipynb`
   * `emg LSTM.ipynb`
   * `SSR70000_pipeline.ipynb`
2. Train models via respective notebooks
3. Evaluate models using evaluation scripts
4. Generate predictions and optional TTS output

---

## 8. Future Work 🚀

* Multi-modal fusion: EMG + video + ultrasound
* Transformer-based sequence modeling for improved accuracy
* Neural vocoder synthesis for realistic audio
* Speaker-independent SSR models

---

## 9. References 📚

* [TaL Corpus](https://www.phon.ox.ac.uk/ultraspeech.html)
* Goodfellow et al., *Deep Learning*, 2016
* Graves et al., *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data*, 2006
---
## 10. Acknowledgements

*TAL80 & SSR70000 datasets from Ultrasuite / Zenodo proxies

*EMG dataset contributors

*Libraries: PyTorch, TensorFlow/Keras, librosa, gTTS
---


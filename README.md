<div align="center">

# 🛡️ ArogyaSahayak-RAG

**Evidence-Grounded Healthcare Navigation & Patient Protection Assistant for Ayushman Bharat PM-JAY & PMBJP (Jan Aushadhi)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/Orchestration-LangChain-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-FF6F00)](https://www.trychroma.com/)
[![Gemini API](https://img.shields.io/badge/LLM-Google%20Gemini%20Flash-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)

</div>

---

## 📌 Overview

**ArogyaSahayak-RAG** is a local-first Retrieval-Augmented Generation (RAG) decision-support application built to help Indian citizens navigate public healthcare entitlements accurately and without hallucination. 

By grounding Google Gemini Flash responses strictly in structured government catalogs and official policy circulars stored in a local ChromaDB vector database, the system provides verifiable answers on **PM-JAY cashless hospital rights**, **surgical package codes and tariffs**, **grievance escalation timelines**, and **Jan Aushadhi generic medicine savings**.

---

## 🏗️ System Architecture

```text
User Query (Chat Input / Scenario Dropdown)
        │
        ▼
Local CPU Embedding (all-MiniLM-L6-v2)
        │
        ▼
ChromaDB Vector Store (Semantic Search, Top-k = 6)
  ├── jan_aushadhi_catalog.csv       (60 generic molecules)
  ├── pmjay_packages.csv             (40 surgical packages)
  ├── pmjay_guidelines.txt           (Eligibility & exclusions)
  └── nha_cgrms_official_circular.txt (SLA & grievance rules)
        │
        ▼
LangChain Prompt Assembly (System Guardrails + Retrieved Context)
        │
        ▼
Google Gemini Flash (temperature = 0.1, automatic fallback chain)
        │
        ▼
Streamlit UI (Grounded Answer + Latency Telemetry + Expandable Source Chunks)
```
## 🖼️ App Preview

<table>
  <tr>
    <td><img src="assets/1.jpg" alt="App Screenshot 1" width="420"></td>
    <td><img src="assets/2.jpg" alt="App Screenshot 2" width="420"></td>
  </tr>
  <tr>
    <td><img src="assets/3.jpg" alt="App Screenshot 3" width="420"></td>
    <td><img src="assets/4.jpg" alt="App Screenshot 4" width="420"></td>
  </tr>
</table>

## ⚠️ Disclaimer

> This project is built for **educational, portfolio, and informational decision-support purposes**  
> using publicly available policy guidelines and indicative catalog data.  
>  
> It does not constitute medical, legal, or insurance advice—please verify final treatment rates,  
> eligibility, and grievances with an authorized healthcare provider or on-duty Ayushman Mitra.

---

## 👨‍💻 Author

**Vishal Katiyar**  
MBA (Business Analytics), University of Hyderabad  

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/vishalkatiyar500)


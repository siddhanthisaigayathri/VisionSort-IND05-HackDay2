# VisionSort — IND05 Visual Defect Sorting

**Hackathon:** DECODEP HACKDAY 2.0  
**Official challenge ID:** IND05 — High-Speed Visual Defect Sorting on Automated Conveyor Assemblies

## What it does
VisionSort is a software-only proof-of-concept for inspecting component images and simulating conveyor accept/reject sorting. It provides:
- Image upload and four built-in synthetic sample images
- Explainable computer-vision anomaly score based on texture activity and edge density
- GOOD / DEFECTIVE decision and heatmap-style visualization
- Four-part conveyor batch simulation and downloadable CSV report

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Launch:
   ```bash
   streamlit run app.py
   ```

## Important technical note
This version deliberately uses a transparent computer-vision baseline, **not a trained CNN**. The demo score/threshold is for controlled sample images only. Do not claim industrial-grade accuracy or report a fabricated model accuracy. For a stronger final submission, collect/authorize a labeled dataset, split it into train/validation/test sets, train and evaluate a classifier, and report precision, recall, F1 and false-positive rate.

## Folder structure
```text
VisionSort/
├── app.py
├── requirements.txt
├── README.md
├── PPT/
│   └── VisionSort_HackDay2_IND05.pptx
└── samples/
    ├── sample_good.png
    ├── sample_scratch.png
    ├── sample_crack.png
    └── sample_dent.png
```
🚀 Live Demo

Try VisionSort online:
"Open VisionSort – Streamlit App" (https://siddhanthisaigayathri-visionsort-ind05-hackday2-app-8pp0nx.streamlit.app/)

GitHub Source Code:
"VisionSort – IND05 Repository" (https://github.com/siddhanthisaigayathri/VisionSort-IND05-HackDay2)

## Suggested GitHub repository description
A software-based visual inspection and conveyor sorting simulation for DECODEP HACKDAY 2.0 challenge IND05.

## Before submission
- Add participant/team names and contact details where required by the official form.
- Test the app on the machine/network you will use for the demo.
- Add screenshots or a short demo video.
- Verify the official submission form and deadline in the DECODEP WhatsApp channel.
- Clearly label the prototype as a simulation and explain the limitations.

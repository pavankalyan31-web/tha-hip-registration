# CT-to-Fluoroscopy Registration for Total Hip Arthroplasty (THA)

Fully automatic alignment of a pre-operative **CT** to an intra-operative
**C-arm fluoroscopy** image of the pelvis. A residual U-Net segments six bones
and detects 14 anatomical landmarks; a landmark-initialized **PnP + DRR**
refinement recovers the 6-DOF pelvis pose. Reproduction and extension of
Grupp et al. (*Int. J. CARS* 15(5):759–769, 2020) on the public
**DeepFluoro / IPCAI 2020** cadaver dataset.

**Validated results (paper, 5 held-out specimens, 318 images):** hemipelvis Dice
0.87 / 0.89, landmark error 5.4 mm, projection geometry < 0.001 px, median
registration **1.5 mm / 0.41°**, 73 % within 10 mm (82 % with ≥6 landmarks).

> ⚠️ Research / educational demo — **not for clinical use.** Built on offline
> cadaver data without implants. The in-app perturbation self-test checks
> algorithm convergence, not clinical accuracy. Quote the paper's numbers.

## Live demo
Deployed on Streamlit Community Cloud. The model weights are downloaded on first
run from a free Hugging Face model repo (`HF_MODELS_REPO`).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
On a server, set the model source (and optionally fewer folds for low RAM):
```bash
export HF_MODELS_REPO="pavankalyan3105/tha-hip-models"
export THA_MAX_FOLDS=3
```

See **DEPLOY_STREAMLIT.md** for full deployment steps.

Authors: Nattala Pavan Kalyan, V. Moram, P. Jagadeesh, A. Srivardhan,
G. Subhan Basha — K.S.R.M. College of Engineering, Kadapa.

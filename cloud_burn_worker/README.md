# Sinhala Studio — Free Cloud GPU Burner (Google Colab + Google Drive Queue)

This folder contains the **Bring Your Own Google Account** cloud rendering worker for **Sinhala Studio Mobile**. Every user burns videos using their own free Google account (zero shared server cost, 100% private in their own Google Drive).

## Files
- `Sinhala_Studio_Cloud_Burner.ipynb` — 1-click **Google Colab Free T4 GPU** notebook (zero Google Cloud setup required).
- `burner.py` — GPU FFmpeg (`h264_nvenc` / `h264_qsv` / `h264_amf` / `libx264`) + Pillow/HarfBuzz (`RAQM`) Sinhala overlay compositor supporting background video editing (crop, trim, split, speed, rotate, flip, volume/mute), multi-video PIP overlays, color grades, Audio Studio tracks, custom `.ttf`/`.otf` fonts, shapes, captions, visual FX, MP4, and Animated GIF.
- `drive_queue_worker.py` — Watches `My Drive / SinhalaStudio_CloudRender/jobs/`, updates `worker_heartbeat.json` & `status.json` in real time, and saves finished exports directly to `My Drive / SinhalaStudio_Exports/`.
- `run_pc_cloud_worker.py` — Optional runner to use your own Windows/Mac/Linux PC as a private Drive Queue burn server (can also be packaged into an `.exe` via PyInstaller).

## How Everyday Users Run It (100% Free, No Credit Card)
1. Push `cloud_burn_worker/` to your GitHub repo (`DMadushanka/Sinhala_studio` branch `main`).
2. In **Sinhala Studio Mobile → Export** (or **Export & Cloud AI** tab):
   - Tap **Open Colab Notebook ▶** (opens `Sinhala_Studio_Cloud_Burner.ipynb` in Chrome).
   - Tap **▶ Play** in Colab and allow Google Drive access.
   - Scan the **QR Code** (or copy/paste the `SSCLOUD:...` pairing code if using Chrome on the same phone) into Sinhala Studio.
3. Choose where to save your cloud-burned video:
   - **Save to Google Drive Only (No Download)** — saves directly to `My Drive / SinhalaStudio_Exports/` (0 MB phone storage/download).
   - **Save to Phone Gallery** — burns in Cloud GPU and downloads straight to your Phone Gallery.
   - **Save to Both (Drive + Gallery)** — keeps a Drive backup AND saves to Gallery.
4. During that Colab session, you can burn **unlimited videos in a row** without touching Colab again!

## Optional: Permanent Google Sign-In (Works Even When Colab Is Sleeping)
To let users stay signed into Google Drive permanently across days (for Batch Queueing while Colab is off, or 1-tap Drive upload after on-device burns):
1. Create a free OAuth 2.0 **Desktop App** Client ID in Google Cloud Console with the Google Drive API enabled.
2. Enter the Client ID (and optional Client Secret) under **Export & Cloud AI → Free Cloud GPU → Permanent Google Sign-In**.
3. Tap **Sign in with Google** once — refresh tokens are stored locally on the phone.

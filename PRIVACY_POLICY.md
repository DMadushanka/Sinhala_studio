# Privacy Policy — Sinhala Studio (Chrome Extension & Companion Engine)

*Last updated: December 2, 2026*

This Privacy Policy explains how **Sinhala Studio - Voice Typing, Fonts, Translate & AI Captions** ("Sinhala Studio", "the Extension", "we", "our") handles user information.

## 1. Core Privacy Commitment
**We do NOT collect, sell, rent, monetize, or track your personal data, browsing history, keystrokes, audio recordings, or documents on any developer-owned analytics or advertising server.**

All core features operate locally within your browser (and optionally with your local Desktop Companion Engine on `127.0.0.1`).

---

## 2. How Each Feature Handles Data

### A. Sinhala Voice Typing (`si-LK`)
- Voice input is processed directly by your browser's built-in **Web Speech API** (`SpeechRecognition`).
- Spoken audio and typed text are never recorded, logged, or stored by us.

### B. 20+ Sinhala Font Converter & Canva Integration
- Conversions between Sinhala Unicode and FM / DL / custom font encodings run **100% offline** in client-side JavaScript.
- The Extension only inserts text or captions into Canva, Google Docs, or web inputs when you explicitly click an insert/send button or use active voice typing.

### C. Video & Audio Downloader (`downloads` & `cookies` permissions)
- When you explicitly click a Download or Save button on a supported media page, session cookies for that target media domain may be passed solely to your local Desktop Companion Engine (`http://127.0.0.1:58855`) to fetch streams you already have access to in your browser.
- Cookies are never transmitted to third parties or stored permanently.
- Downloaded files are saved directly to your own computer's `Downloads` folder.

### D. Personal Google Drive Upload (`identity` permission)
- If you choose **Save to Google Drive**, Google OAuth2 (`chrome.identity.getAuthToken`) authenticates solely with the minimal `drive.file` and `userinfo.email` scopes so the file you selected can be uploaded into your own personal Google Drive (`Saved Web Videos` folder).
- We cannot read, modify, or access any other files in your Google Drive, and your OAuth token is never shared with third parties.

### E. Smart Ad Blocker (`declarativeNetRequest` permission)
- Network ad/tracker blocking uses Chrome's privacy-preserving `declarativeNetRequest` rules locally inside the browser without inspecting or exfiltrating your browsing history.

### F. Live English–Sinhala Translator, Study Dictionary & PDF Reader (`storage` & `unlimitedStorage` permissions)
- Saved vocabulary words, custom fonts, extension preferences, and optional API keys are stored locally on your device using `chrome.storage.local`.
- Word lookups and TTS pronunciation requests are sent directly from your browser to public dictionary / Google Translate endpoints only when triggered by you.

### G. Optional Google Gemini AI Captions & Grammar Polish
- If you enter your own Google Gemini API key, transcription and grammar-polish requests are sent directly from your browser to `https://generativelanguage.googleapis.com` using your key.

---

## 3. Data Sharing & Chrome Web Store Limited Use Disclosure
- We do **not** sell or transfer user data to third parties.
- We do **not** use or transfer user data for purposes unrelated to the Extension's single productivity purpose.
- We do **not** use or transfer user data to determine creditworthiness or for lending purposes.
- Our use of information received from Google APIs adheres strictly to the **Chrome Web Store User Data Policy**, including the **Limited Use** requirements.

---

## 4. Contact & Support
If you have questions or concerns about this Privacy Policy, please open an issue on our official GitHub repository:
- https://github.com/DMadushanka/Sinhala_studio/issues

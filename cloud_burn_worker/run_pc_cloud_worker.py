#!/usr/bin/env python3
"""
Sinhala Studio - Personal PC Cloud Burn Worker (Google Drive Queue)
===================================================================
Lets any user run the exact same Google Drive Cloud Burn Queue on their own
Windows / macOS / Linux PC (with NVIDIA NVENC / Intel QSV / AMD AMF / CPU FFmpeg)
and trigger renders remotely from the Sinhala Studio Android app!

Usage:
  1. Place a Google OAuth Desktop Client JSON as `client_secret.json` beside this script
     (or set GOOGLE_OAUTH_CLIENT_ID / GOOGLE_OAUTH_CLIENT_SECRET env vars).
  2. Run: python run_pc_cloud_worker.py
  3. Sign in once in your browser -> token is cached locally -> leave running!
"""

import json
import os
import sys

from drive_queue_worker import CloudDriveQueueWorker, DriveRestClient

APP_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "SinhalaStudioCloudWorker")
os.makedirs(APP_DIR, exist_ok=True)
TOKEN_PATH = os.path.join(APP_DIR, "google_drive_token.json")
SCOPES = ["https://www.googleapis.com/auth/drive"]


def load_pc_credentials():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        print("Install Google OAuth packages first:")
        print("  pip install google-auth google-auth-oauthlib requests Pillow qrcode[pil]")
        sys.exit(1)

    creds = None
    if os.path.exists(TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(TOKEN_PATH, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            secret_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "client_secret.json")
            if os.path.exists(secret_file):
                flow = InstalledAppFlow.from_client_secrets_file(secret_file, SCOPES)
            else:
                cid = os.environ.get("GOOGLE_OAUTH_CLIENT_ID", "").strip()
                csec = os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip()
                if not cid:
                    print("Missing client_secret.json or GOOGLE_OAUTH_CLIENT_ID env var.")
                    print("See cloud_burn_worker/README.md for 2-minute setup.")
                    sys.exit(1)
                flow = InstalledAppFlow.from_client_config(
                    {
                        "installed": {
                            "client_id": cid,
                            "client_secret": csec,
                            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                            "token_uri": "https://oauth2.googleapis.com/token",
                            "redirect_uris": ["http://localhost"],
                        }
                    },
                    SCOPES,
                )
            creds = flow.run_local_server(port=0)

        with open(TOKEN_PATH, "w", encoding="utf-8") as f:
            f.write(creds.to_json())

    def get_token() -> str:
        if not creds.valid or creds.expired:
            creds.refresh(Request())
            with open(TOKEN_PATH, "w", encoding="utf-8") as f:
                f.write(creds.to_json())
        return creds.token

    return get_token


def main() -> None:
    print("=======================================================")
    print("  Sinhala Studio — Personal PC Cloud GPU Burner")
    print("=======================================================")
    get_token = load_pc_credentials()
    drive = DriveRestClient(get_token)
    worker = CloudDriveQueueWorker(drive=drive, worker_type="pc")
    worker.write_heartbeat(online=True)

    print("\nPairing Code (optional — paste into Sinhala Studio mobile app):")
    print(worker.build_pairing_code(get_token(), expires_in=3300))
    print("")
    worker.run_forever()


if __name__ == "__main__":
    main()

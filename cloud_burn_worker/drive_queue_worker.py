#!/usr/bin/env python3
"""
Sinhala Studio - Google Drive Cloud Burn Queue Worker
=====================================================
Watches the user's OWN Google Drive folder (`SinhalaStudio_CloudRender/jobs/`)
using Google Drive API v3 (works on Google Colab Free T4 GPU OR on a user's own PC!).

Key properties:
  - 100% Free using the user's own Google Account (zero shared third-party server).
  - Instant Pairing QR Code + Copyable `SSCLOUD:...` code in Colab (zero GCP Console setup!).
  - Updates `worker_heartbeat.json` every 25s so the mobile app shows live GPU status.
  - Updates `status.json` & overwrites the mobile app's reserved `outputDriveFileId` in
    `My Drive / SinhalaStudio_Exports/` in-place so strict `drive.file` scope works seamlessly!
  - Local SSD cache of SHA-256 assets so repeated renders of the same media are near-instant.
"""

import base64
import glob
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from burner import burn_manifest, detect_gpu_and_encoder

ROOT_FOLDER_NAME = "SinhalaStudio_CloudRender"
EXPORTS_FOLDER_NAME = "SinhalaStudio_Exports"
JOBS_FOLDER_NAME = "jobs"
CACHE_FOLDER_NAME = "cache"
HEARTBEAT_FILE_NAME = "worker_heartbeat.json"
WORKER_VERSION = "1.0.0"


class DriveRestClient:
    """Lightweight Google Drive v3 REST client using an auto-refreshing token provider."""

    def __init__(self, get_token_fn):
        self._get_token = get_token_fn
        self.session = requests.Session()

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {"Authorization": f"Bearer {self._get_token()}"}
        if extra:
            h.update(extra)
        return h

    def get_about_user(self) -> Dict[str, Any]:
        r = self.session.get(
            "https://www.googleapis.com/drive/v3/about",
            params={"fields": "user(displayName,emailAddress)"},
            headers=self._headers(),
            timeout=25,
        )
        r.raise_for_status()
        return r.json().get("user") or {}

    def find_item(self, name: str, parent_id: Optional[str] = None, mime_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
        safe = name.replace("'", r"\'")
        parts = [f"name = '{safe}'", "trashed = false"]
        if parent_id:
            parts.append(f"'{parent_id}' in parents")
        else:
            parts.append("'root' in parents")
        if mime_type:
            parts.append(f"mimeType = '{mime_type}'")
        r = self.session.get(
            "https://www.googleapis.com/drive/v3/files",
            params={
                "q": " and ".join(parts),
                "fields": "files(id,name,mimeType,webViewLink,size,modifiedTime)",
                "pageSize": 5,
                "orderBy": "modifiedTime desc",
            },
            headers=self._headers(),
            timeout=25,
        )
        r.raise_for_status()
        files = r.json().get("files") or []
        return files[0] if files else None

    def list_children(self, parent_id: str, mime_type: Optional[str] = None, order_by: str = "createdTime asc") -> List[Dict[str, Any]]:
        parts = [f"'{parent_id}' in parents", "trashed = false"]
        if mime_type:
            parts.append(f"mimeType = '{mime_type}'")
        r = self.session.get(
            "https://www.googleapis.com/drive/v3/files",
            params={
                "q": " and ".join(parts),
                "fields": "files(id,name,mimeType,webViewLink,size,createdTime,modifiedTime)",
                "pageSize": 50,
                "orderBy": order_by,
            },
            headers=self._headers(),
            timeout=25,
        )
        r.raise_for_status()
        return r.json().get("files") or []

    def create_folder(self, name: str, parent_id: Optional[str] = None) -> str:
        body: Dict[str, Any] = {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        if parent_id:
            body["parents"] = [parent_id]
        r = self.session.post(
            "https://www.googleapis.com/drive/v3/files",
            params={"fields": "id"},
            headers=self._headers({"Content-Type": "application/json"}),
            json=body,
            timeout=25,
        )
        r.raise_for_status()
        return r.json()["id"]

    def find_or_create_folder(self, name: str, parent_id: Optional[str] = None) -> str:
        item = self.find_item(name, parent_id=parent_id, mime_type="application/vnd.google-apps.folder")
        if item:
            return item["id"]
        return self.create_folder(name, parent_id=parent_id)

    def read_json(self, file_id: str) -> Optional[Dict[str, Any]]:
        if not file_id:
            return None
        r = self.session.get(
            f"https://www.googleapis.com/drive/v3/files/{file_id}",
            params={"alt": "media"},
            headers=self._headers(),
            timeout=30,
        )
        if r.status_code != 200 or not r.text.strip():
            return None
        try:
            return r.json()
        except Exception:
            return None

    def write_json(self, name: str, parent_id: str, data: Dict[str, Any], file_id: Optional[str] = None) -> str:
        payload = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
        if file_id:
            r = self.session.patch(
                f"https://www.googleapis.com/upload/drive/v3/files/{file_id}",
                params={"uploadType": "media", "fields": "id"},
                headers=self._headers({"Content-Type": "application/json; charset=UTF-8"}),
                data=payload,
                timeout=30,
            )
            if r.ok:
                return r.json().get("id", file_id)

        boundary = f"ss_worker_{int(time.time() * 1000)}"
        meta = json.dumps({"name": name, "parents": [parent_id], "mimeType": "application/json"}).encode("utf-8")
        body = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
            + meta
            + f"\r\n--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
            + payload
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )
        r = self.session.post(
            "https://www.googleapis.com/upload/drive/v3/files",
            params={"uploadType": "multipart", "fields": "id"},
            headers=self._headers({"Content-Type": f"multipart/related; boundary={boundary}"}),
            data=body,
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["id"]

    def download_file(self, file_id: str, dest_path: str) -> str:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        tmp_path = dest_path + ".part"
        with self.session.get(
            f"https://www.googleapis.com/drive/v3/files/{file_id}",
            params={"alt": "media"},
            headers=self._headers(),
            stream=True,
            timeout=180,
        ) as r:
            r.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        os.replace(tmp_path, dest_path)
        return dest_path

    def upload_file_resumable(
        self,
        local_path: str,
        file_name: str,
        parent_id: str,
        mime_type: str = "video/mp4",
        existing_file_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Uploads or updates-in-place via Google Drive Resumable Upload API."""
        total_size = os.path.getsize(local_path)
        if existing_file_id:
            init_url = (
                f"https://www.googleapis.com/upload/drive/v3/files/{existing_file_id}"
                "?uploadType=resumable&fields=id,name,webViewLink,size"
            )
            init_res = self.session.patch(
                init_url,
                headers=self._headers({
                    "Content-Type": "application/json; charset=UTF-8",
                    "X-Upload-Content-Type": mime_type,
                    "X-Upload-Content-Length": str(total_size),
                }),
                json={"name": file_name, "mimeType": mime_type},
                timeout=30,
            )
        else:
            init_url = (
                "https://www.googleapis.com/upload/drive/v3/files"
                "?uploadType=resumable&fields=id,name,webViewLink,size"
            )
            init_res = self.session.post(
                init_url,
                headers=self._headers({
                    "Content-Type": "application/json; charset=UTF-8",
                    "X-Upload-Content-Type": mime_type,
                    "X-Upload-Content-Length": str(total_size),
                }),
                json={"name": file_name, "parents": [parent_id], "mimeType": mime_type},
                timeout=30,
            )
        init_res.raise_for_status()
        session_url = init_res.headers.get("Location")
        if not session_url:
            raise RuntimeError("Drive resumable upload did not return Location header.")

        chunk_size = 8 * 1024 * 1024  # 8 MB (multiple of 256 KB)
        with open(local_path, "rb") as f:
            offset = 0
            while offset < total_size:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                end = offset + len(chunk) - 1
                r = self.session.put(
                    session_url,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Type": mime_type,
                        "Content-Range": f"bytes {offset}-{end}/{total_size}",
                    },
                    data=chunk,
                    timeout=180,
                )
                offset += len(chunk)
                if r.status_code in (200, 201):
                    return r.json()
                if r.status_code != 308:
                    r.raise_for_status()
        raise RuntimeError("Drive resumable upload finished without confirmation.")


class CloudDriveQueueWorker:
    def __init__(
        self,
        drive: DriveRestClient,
        worker_type: str = "colab",
        colab_url: str = "",
        local_cache_dir: Optional[str] = None,
    ):
        self.drive = drive
        self.worker_type = worker_type
        self.colab_url = colab_url
        self.local_cache_dir = local_cache_dir or os.path.join(tempfile.gettempdir(), "sinhala_studio_asset_cache")
        os.makedirs(self.local_cache_dir, exist_ok=True)

        self.encoder, self.gpu_label = detect_gpu_and_encoder()
        self.user_info = self.drive.get_about_user()
        self.email = str(self.user_info.get("emailAddress") or "")

        self.root_id = self.drive.find_or_create_folder(ROOT_FOLDER_NAME)
        self.exports_id = self.drive.find_or_create_folder(EXPORTS_FOLDER_NAME)
        self.jobs_id = self.drive.find_or_create_folder(JOBS_FOLDER_NAME, parent_id=self.root_id)
        self.cache_id = self.drive.find_or_create_folder(CACHE_FOLDER_NAME, parent_id=self.root_id)

        hb_item = self.drive.find_item(HEARTBEAT_FILE_NAME, parent_id=self.root_id)
        self.heartbeat_file_id = hb_item["id"] if hb_item else None
        self.active_job_id = ""
        self._stop_event = threading.Event()

    def build_pairing_code(self, access_token: str, expires_in: int = 3300) -> str:
        """Builds a compact `SSCLOUD:<base64url>` pairing payload for QR scan / copy-paste."""
        payload = {
            "app": "SinhalaStudioCloud",
            "v": 1,
            "token": access_token,
            "email": self.email,
            "expiresIn": expires_in,
            "rootFolderId": self.root_id,
            "exportsFolderId": self.exports_id,
            "jobsFolderId": self.jobs_id,
            "cacheFolderId": self.cache_id,
            "heartbeatFileId": self.heartbeat_file_id or "",
            "colabUrl": self.colab_url,
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return "SSCLOUD:" + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    def write_heartbeat(self, online: bool = True) -> None:
        data = {
            "online": online,
            "updatedAtMs": int(time.time() * 1000),
            "gpu": self.gpu_label,
            "encoder": self.encoder,
            "workerType": self.worker_type,
            "version": WORKER_VERSION,
            "hostname": socket.gethostname(),
            "activeJobId": self.active_job_id,
        }
        try:
            self.heartbeat_file_id = self.drive.write_json(
                HEARTBEAT_FILE_NAME,
                self.root_id,
                data,
                file_id=self.heartbeat_file_id,
            )
        except Exception as e:
            print(f"[Heartbeat] Warning: {e}")

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            self.write_heartbeat(online=True)
            self._stop_event.wait(25.0)

    def _find_next_queued_job(self) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], str]]:
        """Returns (manifest, status_data, status_file_id) for the oldest queued job."""
        folders = self.drive.list_children(
            self.jobs_id,
            mime_type="application/vnd.google-apps.folder",
            order_by="createdTime asc",
        )
        for folder in folders:
            fid = folder["id"]
            manifest_item = self.drive.find_item("manifest.json", parent_id=fid)
            if not manifest_item:
                continue
            status_item = self.drive.find_item("status.json", parent_id=fid)
            status_id = status_item["id"] if status_item else ""
            status_data = self.drive.read_json(status_id) if status_id else {}
            cur_status = str((status_data or {}).get("status") or "queued").lower()
            if cur_status in ("queued", "pending"):
                manifest = self.drive.read_json(manifest_item["id"])
                if manifest:
                    return manifest, (status_data or {}), status_id
        return None

    def _process_job(self, manifest: Dict[str, Any], status_data: Dict[str, Any], status_file_id: str) -> None:
        job_id = str(manifest.get("jobId") or "job")
        targets = manifest.get("driveTargets") or {}
        job_folder_id = str(targets.get("jobFolderId") or "")
        status_id = str(targets.get("statusFileId") or status_file_id or "")
        output_file_id = str(targets.get("outputDriveFileId") or "")
        output_file_name = str(targets.get("outputFileName") or f"{job_id}.mp4")
        output_web_link = str(targets.get("outputWebViewLink") or "")
        fmt = str(manifest.get("format") or "mp4").lower()
        mime_type = "image/gif" if fmt == "gif" else "video/mp4"

        self.active_job_id = job_id
        print(f"\n🎬 Picked up cloud burn job: {job_id} ({output_file_name})")

        last_status_push = [0.0]

        def update_status(
            state: str,
            progress: float,
            message: str,
            error: str = "",
            size_bytes: int = 0,
            web_link: str = "",
            force: bool = False,
        ) -> None:
            now = time.time()
            if not force and (now - last_status_push[0]) < 2.2:
                return
            last_status_push[0] = now
            body = {
                "jobId": job_id,
                "status": state,
                "progress": round(max(0.0, min(1.0, progress)), 4),
                "message": message,
                "outputFileName": output_file_name,
                "outputDriveFileId": output_file_id,
                "outputWebViewLink": web_link or output_web_link,
                "outputSizeBytes": size_bytes,
                "error": error,
                "gpu": self.gpu_label,
                "updatedAtMs": int(now * 1000),
            }
            try:
                if status_id:
                    self.drive.write_json("status.json", job_folder_id or self.jobs_id, body, file_id=status_id)
            except Exception as e:
                print(f"  [status update note] {e}")

        last_cancel_check = [0.0]
        cancelled_flag = [False]

        def check_cancelled() -> bool:
            if cancelled_flag[0]:
                return True
            now = time.time()
            if status_id and (now - last_cancel_check[0]) >= 5.0:
                last_cancel_check[0] = now
                cur = self.drive.read_json(status_id)
                if cur and str(cur.get("status") or "").lower() == "cancelled":
                    cancelled_flag[0] = True
            return cancelled_flag[0]

        work_out_dir = tempfile.mkdtemp(prefix=f"ss_out_{job_id}_")
        try:
            update_status("running", 0.04, f"Downloading project assets to {self.gpu_label}...", force=True)

            # 1. Fetch deduplicated assets into local NVMe/SSD cache
            assets_spec = manifest.get("assets") or {}
            local_assets: Dict[str, str] = {}
            missing_assets: List[str] = []
            total_assets = max(1, len(assets_spec))
            for idx, (akey, info) in enumerate(assets_spec.items()):
                if check_cancelled():
                    raise RuntimeError("Job cancelled by user.")
                cache_name = str(info.get("cacheFileName") or f"{akey}.bin")
                orig = str(info.get("originalName") or cache_name)
                expected_size = int(info.get("sizeBytes") or 0)
                drive_id = str(info.get("driveFileId") or "")
                local_path = os.path.join(self.local_cache_dir, cache_name)
                cache_ok = (
                    os.path.isfile(local_path)
                    and os.path.getsize(local_path) > 0
                    and (expected_size <= 0 or os.path.getsize(local_path) == expected_size)
                )
                if not cache_ok:
                    if not drive_id:
                        found = self.drive.find_item(cache_name, parent_id=self.cache_id)
                        drive_id = found["id"] if found else ""
                    if drive_id:
                        print(f"  ↓ Downloading asset {idx + 1}/{total_assets}: {orig}")
                        update_status(
                            "running",
                            0.05 + (idx / total_assets) * 0.12,
                            f"Fetching asset {idx + 1}/{total_assets} ({orig})...",
                            force=True,
                        )
                        last_dl_err: Optional[Exception] = None
                        for attempt in range(3):
                            try:
                                self.drive.download_file(drive_id, local_path)
                                last_dl_err = None
                                break
                            except Exception as dl_exc:
                                last_dl_err = dl_exc
                                time.sleep(1.5 * (attempt + 1))
                        if last_dl_err is not None:
                            print(f"  ❌ Failed downloading asset {akey} ({orig}): {last_dl_err}")
                if os.path.isfile(local_path) and os.path.getsize(local_path) > 0:
                    local_assets[akey] = local_path
                else:
                    missing_assets.append(f"{akey}: {orig} ({cache_name})")

            if missing_assets:
                raise RuntimeError(
                    f"Missing {len(missing_assets)}/{len(assets_spec)} project asset(s) from Google Drive cache: "
                    + ", ".join(missing_assets[:6])
                )

            # 2. Burn video/GIF with GPU FFmpeg + HarfBuzz Sinhala overlays
            local_out = os.path.join(work_out_dir, output_file_name)
            result = burn_manifest(
                manifest=manifest,
                asset_paths=local_assets,
                output_path=local_out,
                on_progress=lambda p, msg: update_status("running", 0.18 + p * 0.72, msg),
                is_cancelled=check_cancelled,
            )

            # 3. Upload rendered video directly into My Drive / SinhalaStudio_Exports/<output_file_name>
            #    Overwrites the pre-created outputDriveFileId in-place so mobile drive.file scope can read/download it!
            size_mb = result["sizeBytes"] / (1024 * 1024)
            print(f"  ↑ Saving {output_file_name} ({size_mb:.1f} MB) to Google Drive (SinhalaStudio_Exports)...")
            update_status(
                "running",
                0.92,
                f"Saving final {fmt.upper()} ({size_mb:.1f} MB) to Google Drive...",
                force=True,
            )
            uploaded = self.drive.upload_file_resumable(
                local_path=local_out,
                file_name=output_file_name,
                parent_id=self.exports_id,
                mime_type=mime_type,
                existing_file_id=output_file_id or None,
            )
            final_id = str(uploaded.get("id") or output_file_id)
            final_link = str(
                uploaded.get("webViewLink")
                or (f"https://drive.google.com/file/d/{final_id}/view" if final_id else output_web_link)
            )
            output_file_id = final_id
            output_web_link = final_link

            update_status(
                "completed",
                1.0,
                f"Saved in Google Drive! ({size_mb:.1f} MB • {result['elapsedSec']}s on {self.gpu_label})",
                size_bytes=result["sizeBytes"],
                web_link=final_link,
                force=True,
            )
            print(f"✅ Completed {job_id}! Drive link: {final_link}")
        except Exception as e:
            err_msg = str(e)
            if "cancelled" in err_msg.lower():
                print(f"⏹ Job {job_id} cancelled by user.")
                update_status("cancelled", 0.0, "Cancelled by user.", force=True)
            else:
                print(f"❌ Job {job_id} failed: {err_msg}")
                update_status("failed", 0.0, f"Cloud burn failed: {err_msg[:180]}", error=err_msg, force=True)
        finally:
            self.active_job_id = ""
            shutil.rmtree(work_out_dir, ignore_errors=True)

    def run_forever(self, poll_interval_sec: float = 3.5) -> None:
        self.write_heartbeat(online=True)
        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb_thread.start()
        print(f"\n🚀 Sinhala Studio Cloud Burner READY!")
        print(f"   Account : {self.email or 'Google Drive'}")
        print(f"   Engine  : {self.gpu_label}")
        print(f"   Exports : My Drive / {EXPORTS_FOLDER_NAME}/")
        print(f"   Queue   : Watching My Drive / {ROOT_FOLDER_NAME}/{JOBS_FOLDER_NAME}/ every {poll_interval_sec}s...\n")
        try:
            while not self._stop_event.is_set():
                try:
                    found = self._find_next_queued_job()
                    if found:
                        manifest, status_data, status_id = found
                        self._process_job(manifest, status_data, status_id)
                        continue
                except Exception as e:
                    print(f"[Queue Poll] Retrying after error: {e}")
                time.sleep(poll_interval_sec)
        except KeyboardInterrupt:
            print("\nStopping Sinhala Studio Cloud Burner...")
        finally:
            self._stop_event.set()
            self.write_heartbeat(online=False)


def _write_bytes_inplace(dest_path: str, data: bytes) -> None:
    """Overwrites an existing file IN-PLACE (`wb` truncates the existing inode so
    Google Drive preserves the exact `fileId`, AND `O_TRUNC` + `fsync` + `utime`
    forces Colab's `drivefs` FUSE driver to flush the updated file to Drive Cloud
    immediately instead of holding stale `r+b` buffers!)."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(data)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    try:
        os.utime(dest_path, None)
    except OSError:
        pass


def _copy_file_inplace(src_path: str, dest_path: str) -> None:
    """Copies a rendered MP4/GIF into an existing Drive placeholder file in-place
    so its Google Drive fileId and webViewLink never change."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    mode = "r+b" if os.path.exists(dest_path) else "wb"
    with open(src_path, "rb") as src, open(dest_path, mode) as dst:
        dst.seek(0)
        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
        dst.truncate()
        dst.flush()
        try:
            os.fsync(dst.fileno())
        except OSError:
            pass


class MountedDriveQueueWorker:
    """
    Bulletproof Google Drive Queue worker backed by Colab's native `drive.mount('/content/drive')`
    (or any locally synced Google Drive folder).

    Why this never hits `credential propagation was unsuccessful`:
      - Uses Colab's built-in Drive mount directly (no GCP ADC popup required!).
      - Scans all `MyDrive/SinhalaStudio_CloudRender*` folders (handles Drive duplicate names).
      - Overwrites `worker_heartbeat.json`, `status.json`, and the mobile app's reserved
        `SinhalaStudio_Exports/<outputFileName>` placeholder IN-PLACE (`r+b`), preserving
        every Google Drive `fileId` so the mobile app's `drive.file` OAuth scope sees live
        progress, Drive links, and Gallery downloads seamlessly!
    """

    def __init__(
        self,
        mydrive_dir: str = "/content/drive/MyDrive",
        worker_type: str = "colab",
        local_cache_dir: Optional[str] = None,
    ):
        self.mydrive_dir = mydrive_dir
        self.worker_type = worker_type
        self.local_cache_dir = local_cache_dir or os.path.join(
            tempfile.gettempdir(), "sinhala_studio_asset_cache"
        )
        os.makedirs(self.local_cache_dir, exist_ok=True)
        self.encoder, self.gpu_label = detect_gpu_and_encoder()
        self.active_job_id = ""
        self._stop_event = threading.Event()

        # Ensure at least one base folder exists if the mobile app hasn't connected yet
        if not self._root_dirs():
            os.makedirs(os.path.join(self.mydrive_dir, ROOT_FOLDER_NAME, JOBS_FOLDER_NAME), exist_ok=True)
            os.makedirs(os.path.join(self.mydrive_dir, ROOT_FOLDER_NAME, CACHE_FOLDER_NAME), exist_ok=True)
        if not self._exports_dirs():
            os.makedirs(os.path.join(self.mydrive_dir, EXPORTS_FOLDER_NAME), exist_ok=True)

    def _root_dirs(self) -> List[str]:
        try:
            # Nudges Colab's drivefs FUSE cache to see newly created root folders
            os.listdir(self.mydrive_dir)
        except OSError:
            pass
        pattern = os.path.join(self.mydrive_dir, f"{ROOT_FOLDER_NAME}*")
        return sorted(d for d in glob.glob(pattern) if os.path.isdir(d))

    def _exports_dirs(self) -> List[str]:
        try:
            os.listdir(self.mydrive_dir)
        except OSError:
            pass
        pattern = os.path.join(self.mydrive_dir, f"{EXPORTS_FOLDER_NAME}*")
        return sorted(d for d in glob.glob(pattern) if os.path.isdir(d))

    def write_heartbeat(self, online: bool = True) -> List[str]:
        data = {
            "online": online,
            "updatedAtMs": int(time.time() * 1000),
            "gpu": self.gpu_label,
            "encoder": self.encoder,
            "workerType": self.worker_type,
            "version": WORKER_VERSION,
            "hostname": socket.gethostname(),
            "activeJobId": self.active_job_id,
        }
        payload = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
        roots = self._root_dirs()
        if not roots:
            roots = [os.path.join(self.mydrive_dir, ROOT_FOLDER_NAME)]
        written_paths: List[str] = []
        for rdir in roots:
            try:
                existing = sorted(glob.glob(os.path.join(rdir, "worker_heartbeat*.json")))
                if existing:
                    for p in existing:
                        _write_bytes_inplace(p, payload)
                        written_paths.append(p)
                else:
                    p = os.path.join(rdir, HEARTBEAT_FILE_NAME)
                    _write_bytes_inplace(p, payload)
                    written_paths.append(p)
            except Exception as e:
                print(f"[Heartbeat] Warning ({rdir}): {e}")
        return written_paths

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            self.write_heartbeat(online=True)
            self._stop_event.wait(10.0)

    def _find_next_queued_job(self) -> Optional[Tuple[str, str, Dict[str, Any], str]]:
        """Returns (root_dir, job_dir, manifest, status_path) for the oldest queued job."""
        candidates: List[Tuple[float, str, str, Dict[str, Any], str]] = []
        for rdir in self._root_dirs():
            try:
                r_entries = os.listdir(rdir)
            except OSError:
                r_entries = []
            jobs_roots = [
                os.path.join(rdir, en)
                for en in sorted(r_entries)
                if en == JOBS_FOLDER_NAME or en.startswith(f"{JOBS_FOLDER_NAME} (")
            ]
            if not jobs_roots:
                default_jr = os.path.join(rdir, JOBS_FOLDER_NAME)
                if os.path.isdir(default_jr):
                    jobs_roots = [default_jr]
            for jobs_root in jobs_roots:
                if not os.path.isdir(jobs_root):
                    continue
                try:
                    entries = os.listdir(jobs_root)
                except OSError:
                    continue
                for name in entries:
                    jdir = os.path.join(jobs_root, name)
                    if not os.path.isdir(jdir):
                        continue
                    try:
                        # Force drivefs directory listing inside each job folder
                        os.listdir(jdir)
                    except OSError:
                        pass
                    mpath = os.path.join(jdir, "manifest.json")
                    if not os.path.isfile(mpath):
                        continue
                    spath = os.path.join(jdir, "status.json")
                    cur_status = "queued"
                    if os.path.isfile(spath):
                        try:
                            with open(spath, "r", encoding="utf-8") as sf:
                                sdata = json.load(sf)
                            cur_status = str(sdata.get("status") or "queued").lower()
                        except Exception:
                            cur_status = "queued"
                    if cur_status not in ("queued", "pending"):
                        continue
                    try:
                        with open(mpath, "r", encoding="utf-8") as mf:
                            manifest = json.load(mf)
                        created = float(manifest.get("createdAtMs") or os.path.getmtime(mpath))
                        candidates.append((created, rdir, jdir, manifest, spath))
                    except Exception:
                        continue
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        _, rdir, jdir, manifest, spath = candidates[0]
        return rdir, jdir, manifest, spath

    def _resolve_export_dest_path(self, output_file_name: str) -> str:
        """Finds the mobile app's pre-created placeholder file inside `SinhalaStudio_Exports*`
        so we overwrite that exact Drive fileId in-place."""
        exp_dirs = self._exports_dirs()
        for ed in exp_dirs:
            try:
                os.listdir(ed)
            except OSError:
                pass
            cand = os.path.join(ed, output_file_name)
            if os.path.exists(cand):
                return cand
        target_dir = exp_dirs[0] if exp_dirs else os.path.join(self.mydrive_dir, EXPORTS_FOLDER_NAME)
        os.makedirs(target_dir, exist_ok=True)
        return os.path.join(target_dir, output_file_name)

    @staticmethod
    def _matches_drive_filename(fname: str, cache_name: str) -> bool:
        """Matches exact `cache_name` OR Google Drive duplicate suffixes like `<stem> (1)<ext>`."""
        if fname == cache_name or fname.lower() == cache_name.lower():
            return True
        stem, ext = os.path.splitext(cache_name)
        if not stem:
            return False
        fl = fname.lower()
        sl = stem.lower()
        el = ext.lower()
        if fl.startswith(f"{sl} (") and fl.endswith(f"){el}"):
            mid = fl[len(sl) + 2 : len(fl) - len(el) - 1]
            if mid.isdigit():
                return True
        return False

    def _cache_dirs_for_roots(self, root_dir: str) -> List[str]:
        """Lists ALL `cache` / `cache (1)` / `cache (2)` folders across ALL
        `SinhalaStudio_CloudRender*` roots, calling `os.listdir` to invalidate
        Colab's `drivefs` FUSE negative dentry cache."""
        search_roots = [root_dir] + [r for r in self._root_dirs() if r != root_dir]
        found_dirs: List[str] = []
        seen = set()
        for rdir in search_roots:
            if not os.path.isdir(rdir):
                continue
            try:
                sub_entries = sorted(os.listdir(rdir))
            except OSError:
                sub_entries = []
            # Prioritize exact `cache` first, then `cache (1)`, `cache (2)`, etc.
            matched_subs = [
                en for en in sub_entries
                if en == CACHE_FOLDER_NAME or en.startswith(f"{CACHE_FOLDER_NAME} (")
            ]
            if CACHE_FOLDER_NAME not in matched_subs:
                matched_subs.insert(0, CACHE_FOLDER_NAME)
            for en in matched_subs:
                cdir = os.path.join(rdir, en)
                if cdir in seen or not os.path.isdir(cdir):
                    continue
                seen.add(cdir)
                found_dirs.append(cdir)
        return found_dirs

    def _find_cached_asset(
        self,
        root_dir: str,
        cache_name: str,
        expected_size: int = 0,
        deep_scan: bool = False,
    ) -> Optional[str]:
        """Searches ALL `SinhalaStudio_CloudRender*/cache*` folders (and Google Drive
        duplicate filenames `<stem> (1)<ext>`), refreshing `drivefs` via `os.listdir`."""
        candidates: List[Tuple[int, int, str]] = []  # (exact_size_match, size_bytes, path)
        cache_dirs = self._cache_dirs_for_roots(root_dir)
        for cdir in cache_dirs:
            try:
                entries = os.listdir(cdir)
            except OSError:
                continue
            for fname in entries:
                if not self._matches_drive_filename(fname, cache_name):
                    continue
                cand = os.path.join(cdir, fname)
                try:
                    if not os.path.isfile(cand):
                        continue
                    sz = os.path.getsize(cand)
                    if sz <= 0:
                        continue
                    size_exact = 1 if (expected_size > 0 and sz == expected_size) else 0
                    candidates.append((size_exact, sz, cand))
                except OSError:
                    continue

        if not candidates and deep_scan:
            search_roots = [root_dir] + [r for r in self._root_dirs() if r != root_dir]
            for rdir in search_roots:
                if not os.path.isdir(rdir):
                    continue
                base_depth = rdir.rstrip(os.sep).count(os.sep)
                for cur_dir, dirs, files in os.walk(rdir):
                    if cur_dir.rstrip(os.sep).count(os.sep) - base_depth >= 3:
                        dirs[:] = []
                    for fname in files:
                        if not self._matches_drive_filename(fname, cache_name):
                            continue
                        cand = os.path.join(cur_dir, fname)
                        try:
                            sz = os.path.getsize(cand)
                            if sz > 0:
                                size_exact = 1 if (expected_size > 0 and sz == expected_size) else 0
                                candidates.append((size_exact, sz, cand))
                        except OSError:
                            continue

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2]

    def _process_job(self, root_dir: str, job_dir: str, manifest: Dict[str, Any], status_path: str) -> None:
        job_id = str(manifest.get("jobId") or os.path.basename(job_dir))
        targets = manifest.get("driveTargets") or {}
        output_file_id = str(targets.get("outputDriveFileId") or "")
        output_file_name = str(targets.get("outputFileName") or f"{job_id}.mp4")
        output_web_link = str(targets.get("outputWebViewLink") or (
            f"https://drive.google.com/file/d/{output_file_id}/view" if output_file_id else ""
        ))
        fmt = str(manifest.get("format") or "mp4").lower()

        self.active_job_id = job_id
        print(f"\n🎬 Picked up cloud burn job: {job_id} ({output_file_name})")

        last_status_push = [0.0]

        def update_status(
            state: str,
            progress: float,
            message: str,
            error: str = "",
            size_bytes: int = 0,
            force: bool = False,
        ) -> None:
            now = time.time()
            if not force and (now - last_status_push[0]) < 2.2:
                return
            last_status_push[0] = now
            body = {
                "jobId": job_id,
                "status": state,
                "progress": round(max(0.0, min(1.0, progress)), 4),
                "message": message,
                "outputFileName": output_file_name,
                "outputDriveFileId": output_file_id,
                "outputWebViewLink": output_web_link,
                "outputSizeBytes": size_bytes,
                "error": error,
                "gpu": self.gpu_label,
                "updatedAtMs": int(now * 1000),
            }
            try:
                _write_bytes_inplace(
                    status_path,
                    json.dumps(body, indent=2, ensure_ascii=False).encode("utf-8"),
                )
            except Exception as e:
                print(f"  [status write note] {e}")

        last_cancel_check = [0.0]
        cancelled_flag = [False]

        def check_cancelled() -> bool:
            if cancelled_flag[0]:
                return True
            now = time.time()
            if (now - last_cancel_check[0]) >= 4.0:
                last_cancel_check[0] = now
                try:
                    if os.path.isfile(status_path):
                        with open(status_path, "r", encoding="utf-8") as f:
                            cur = json.load(f)
                        if str(cur.get("status") or "").lower() == "cancelled":
                            cancelled_flag[0] = True
                except Exception:
                    pass
            return cancelled_flag[0]

        work_out_dir = tempfile.mkdtemp(prefix=f"ss_out_{job_id}_")
        try:
            update_status("running", 0.04, f"Copying project assets to {self.gpu_label} SSD...", force=True)
            assets_spec = manifest.get("assets") or {}
            local_assets: Dict[str, str] = {}
            missing_assets: List[str] = []
            total_assets = max(1, len(assets_spec))
            max_sync_wait_sec = float(os.environ.get("SINHALA_DRIVEFS_ASSET_WAIT_SEC", "90") or 90)

            for idx, (akey, info) in enumerate(assets_spec.items()):
                if check_cancelled():
                    raise RuntimeError("Job cancelled by user.")
                cache_name = str(info.get("cacheFileName") or f"{akey}.bin")
                orig = str(info.get("originalName") or cache_name)
                expected_size = int(info.get("sizeBytes") or 0)
                local_path = os.path.join(self.local_cache_dir, cache_name)

                ssd_valid = (
                    os.path.isfile(local_path)
                    and os.path.getsize(local_path) > 0
                    and (expected_size <= 0 or os.path.getsize(local_path) == expected_size)
                )
                if ssd_valid:
                    sz_kb = os.path.getsize(local_path) / 1024.0
                    print(f"  ✓ SSD cache {idx + 1}/{total_assets}: {orig} ({sz_kb:.1f} KB)")
                    local_assets[akey] = local_path
                    continue

                drive_src = self._find_cached_asset(root_dir, cache_name, expected_size=expected_size)
                # Wait for Google Colab's drivefs FUSE driver to materialize newly uploaded files
                t_wait_start = time.time()
                last_wait_log = 0.0
                last_seen_size = -1
                stable_polls = 0
                while True:
                    if drive_src and os.path.isfile(drive_src):
                        cur_sz = os.path.getsize(drive_src)
                        if cur_sz > 0 and (expected_size <= 0 or cur_sz >= expected_size):
                            break
                        if cur_sz > 0:
                            if cur_sz == last_seen_size:
                                stable_polls += 1
                            else:
                                last_seen_size = cur_sz
                                stable_polls = 0
                            if stable_polls >= 4:
                                break
                    waited = time.time() - t_wait_start
                    if waited >= max_sync_wait_sec:
                        break
                    if check_cancelled():
                        raise RuntimeError("Job cancelled by user.")
                    if (waited - last_wait_log) >= 6.0:
                        last_wait_log = waited
                        print(
                            f"  ⏳ Waiting for Google Drive to sync asset {idx + 1}/{total_assets}: "
                            f"{orig} ({cache_name}) [{int(waited)}s]...",
                            flush=True,
                        )
                        update_status(
                            "running",
                            0.05 + (idx / total_assets) * 0.12,
                            f"Syncing asset {idx + 1}/{total_assets} from Drive ({orig})...",
                            force=True,
                        )
                    time.sleep(2.0)
                    drive_src = self._find_cached_asset(
                        root_dir,
                        cache_name,
                        expected_size=expected_size,
                        deep_scan=(waited >= 14.0),
                    )

                if drive_src and os.path.isfile(drive_src) and os.path.getsize(drive_src) > 0:
                    src_sz_kb = os.path.getsize(drive_src) / 1024.0
                    print(f"  ↓ Caching asset {idx + 1}/{total_assets}: {orig} ({src_sz_kb:.1f} KB)")
                    update_status(
                        "running",
                        0.05 + (idx / total_assets) * 0.12,
                        f"Loading asset {idx + 1}/{total_assets} ({orig})...",
                        force=True,
                    )
                    tmp_local = f"{local_path}.{os.getpid()}.tmp"
                    try:
                        shutil.copy2(drive_src, tmp_local)
                        if os.path.isfile(tmp_local) and os.path.getsize(tmp_local) > 0:
                            os.replace(tmp_local, local_path)
                            local_assets[akey] = local_path
                        else:
                            missing_assets.append(f"{akey}: {orig} ({cache_name} -> empty copy)")
                    except Exception as cp_err:
                        print(f"  ❌ Copy error for {orig}: {cp_err}")
                        try:
                            if os.path.exists(tmp_local):
                                os.remove(tmp_local)
                        except OSError:
                            pass
                        missing_assets.append(f"{akey}: {orig} ({cache_name} -> {cp_err})")
                else:
                    print(f"  ❌ MISSING asset {idx + 1}/{total_assets}: {orig} ({cache_name}, expected {expected_size} B)")
                    missing_assets.append(f"{akey}: {orig} ({cache_name})")

            if missing_assets:
                searched_info = []
                for cdir in self._cache_dirs_for_roots(root_dir):
                    try:
                        cnt = len(os.listdir(cdir))
                    except OSError:
                        cnt = -1
                    searched_info.append(f"{cdir} ({cnt} files)")
                diag = (
                    f"Missing {len(missing_assets)}/{len(assets_spec)} project asset(s) in Google Drive cache "
                    f"after {int(max_sync_wait_sec)}s: {', '.join(missing_assets[:6])}. "
                    f"Searched: {'; '.join(searched_info) or 'none'}. "
                    f"Check that your phone finished uploading all files to the same Google Account and retry."
                )
                raise RuntimeError(diag)

            local_out = os.path.join(work_out_dir, output_file_name)
            result = burn_manifest(
                manifest=manifest,
                asset_paths=local_assets,
                output_path=local_out,
                on_progress=lambda p, msg: update_status("running", 0.18 + p * 0.72, msg),
                is_cancelled=check_cancelled,
            )

            size_mb = result["sizeBytes"] / (1024 * 1024)
            dest_drive_path = self._resolve_export_dest_path(output_file_name)
            print(f"  ↑ Saving {output_file_name} ({size_mb:.1f} MB) in-place to {dest_drive_path}...")
            update_status(
                "running",
                0.92,
                f"Saving final {fmt.upper()} ({size_mb:.1f} MB) to Google Drive...",
                force=True,
            )
            _copy_file_inplace(local_out, dest_drive_path)

            update_status(
                "completed",
                1.0,
                f"Saved in Google Drive! ({size_mb:.1f} MB • {result['elapsedSec']}s on {self.gpu_label})",
                size_bytes=result["sizeBytes"],
                force=True,
            )
            print(f"✅ Completed {job_id}! Saved at: My Drive / {EXPORTS_FOLDER_NAME} / {output_file_name}")
        except Exception as e:
            err_msg = str(e)
            if "cancelled" in err_msg.lower():
                print(f"⏹ Job {job_id} cancelled by user.")
                update_status("cancelled", 0.0, "Cancelled by user.", force=True)
            else:
                print(f"❌ Job {job_id} failed: {err_msg}")
                update_status("failed", 0.0, f"Cloud burn failed: {err_msg[:180]}", error=err_msg, force=True)
        finally:
            self.active_job_id = ""
            shutil.rmtree(work_out_dir, ignore_errors=True)

    def run_forever(self, poll_interval_sec: float = 3.0) -> None:
        hb_paths = self.write_heartbeat(online=True) or []
        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        hb_thread.start()
        print("\n🚀 Sinhala Studio Cloud GPU Burner READY (Google Drive Mount Mode)!")
        print(f"   Engine   : {self.gpu_label}")
        print(f"   Exports  : My Drive / {EXPORTS_FOLDER_NAME}/")
        if hb_paths:
            print(f"   Heartbeat: {', '.join(hb_paths)} (syncing every 10s)")
        print(f"   Queue    : Watching My Drive / {ROOT_FOLDER_NAME}/{JOBS_FOLDER_NAME}/ every {poll_interval_sec}s...\n")
        try:
            while not self._stop_event.is_set():
                try:
                    found = self._find_next_queued_job()
                    if found:
                        rdir, jdir, manifest, spath = found
                        self._process_job(rdir, jdir, manifest, spath)
                        continue
                except Exception as e:
                    print(f"[Queue Poll] Retrying after error: {e}")
                time.sleep(poll_interval_sec)
        except KeyboardInterrupt:
            print("\nStopping Sinhala Studio Cloud Burner...")
        finally:
            self._stop_event.set()
            self.write_heartbeat(online=False)


def _display_colab_ready_banner(gpu_label: str, mode_note: str, pairing_code: str = "", email: str = "") -> None:
    try:
        from IPython.display import HTML, display

        qr_block = ""
        if pairing_code:
            try:
                import qrcode

                qr = qrcode.QRCode(box_size=6, border=2)
                qr.add_data(pairing_code)
                qr.make(fit=True)
                img = qr.make_image(fill_color="black", back_color="white")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
                qr_block = f"""
                <div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-top:12px;">
                  <img src="data:image/png;base64,{b64_png}" style="width:175px;height:175px;border-radius:10px;background:#fff;padding:6px;"/>
                  <div style="flex:1;min-width:200px;font-size:12px;color:#cbd5e1;">
                    <b>Optional QR Pair:</b> Scan this code or copy below if you prefer not to use 1-Tap Google Sign-In.<br/>
                    <textarea readonly onclick="this.select()" style="margin-top:6px;width:100%;height:54px;background:#020617;color:#38bdf8;
                      border:1px solid #334155;border-radius:8px;padding:6px;font-size:10.5px;font-family:monospace;">{pairing_code}</textarea>
                  </div>
                </div>
                """
            except Exception:
                pass

        acct_html = f" &nbsp;|&nbsp; <b>Account:</b> {email}" if email else ""
        wdir_here = os.path.dirname(os.path.abspath(__file__))
        gpu_skia_info = {"available": False, "hwGpu": False, "renderer": ""}
        cuda_ovl_on = False
        try:
            import flutter_native_renderer as _fnr
            skia_ok = _fnr.is_flutter_native_renderer_available(wdir_here)
            gpu_skia_info = _fnr.probe_gpu_embedder(wdir_here)
        except Exception:
            skia_ok = False
        try:
            import burner as _b_mod
            cuda_ovl_on = bool(_b_mod.detect_gpu_capabilities().get("hasOverlayCuda"))
        except Exception:
            cuda_ovl_on = False

        if gpu_skia_info.get("available") and gpu_skia_info.get("hwGpu"):
            gl_r = str(gpu_skia_info.get("renderer") or "NVIDIA GPU").split("/")[0].strip()
            renderer_label = (
                f"⚡ TRUE GPU Flutter Skia ({gl_r} EGL OpenGL ES)"
                f"{' + BtbN CUDA overlay_cuda' if cuda_ovl_on else ''}"
            )
        elif skia_ok:
            renderer_label = (
                f"Flutter Native C++ Skia (True 1080p • Smart Frame Dedup)"
                f"{' + BtbN CUDA overlay_cuda' if cuda_ovl_on else ''}"
            )
        else:
            renderer_label = "Pillow Fallback Engine"
        gpu_warning_html = ""
        if "NVENC" not in gpu_label.upper():
            gpu_warning_html = """
            <div style="background:#451a03;border:1px solid #f59e0b;border-radius:10px;padding:10px 12px;margin-bottom:10px;font-size:12.5px;line-height:1.5;color:#fef3c7;">
              ⚠️ <b>Colab is currently on CPU Runtime (Slow)!</b> For 4×–8× faster burning + NVENC hardware video encoding, go to top menu: <b>Runtime → Change runtime type → T4 GPU → Save</b>, then click ▶ Play again.
            </div>
            """
        html = f"""
        <div style="background:#0f172a;color:#f8fafc;padding:18px;border-radius:16px;
                    border:2px solid #10b981;max-width:580px;font-family:sans-serif;">
          <h3 style="margin:0 0 8px 0;color:#fbe35f;">🚀 Sinhala Studio Cloud GPU Burner Ready!</h3>
          {gpu_warning_html}
          <div style="font-size:13px;color:#cbd5e1;margin-bottom:10px;">
            <b>Engine:</b> {gpu_label}{acct_html}<br/>
            <b>Renderer:</b> {renderer_label}<br/>
            <b>Mode:</b> {mode_note}<br/>
            <b>Saved Videos Folder:</b> My Drive / {EXPORTS_FOLDER_NAME}/
          </div>
          <div style="background:#052e16;border:1px solid #10b981;border-radius:10px;padding:10px 12px;font-size:12.5px;line-height:1.5;color:#d1fae5;">
            ✅ <b>Already Connected!</b> Open <b>Sinhala Studio</b> on your phone → sign in with the <b>same Google Account</b> (1-Tap <b>Sign in with Google</b>) → tap <b>Export → ☁️ Cloud GPU (Free)</b> → choose <b>Google Drive</b> or <b>Gallery</b> and tap <b>Burn</b>!
          </div>
          {qr_block}
        </div>
        """
        display(HTML(html))
    except Exception:
        print(f"\n✅ Sinhala Studio Cloud GPU Burner Ready! Engine: {gpu_label} ({mode_note})")
        if pairing_code:
            print(f"Pairing code: {pairing_code}")


def _ensure_colab_native_skia_ready(
    repo_raw_base: str = "https://raw.githubusercontent.com/DMadushanka/Sinhala_studio/main/cloud_burn_worker",
) -> None:
    """Auto-downloads Native C++ Skia renderer files (`flutter_native_renderer.py`,
    `cloud_renderer.dill.xz`, and Google's official Linux `flutter_tester`) even if
    the user clicked Play on an older open Colab tab."""
    import importlib
    import subprocess
    import sys
    import urllib.request

    wdir = os.path.dirname(os.path.abspath(__file__))
    if wdir not in sys.path:
        sys.path.insert(0, wdir)
    bust = int(time.time())

    def _download_with_retry(url: str, dest: str, attempts: int = 4) -> None:
        last_err: Optional[Exception] = None
        for att in range(attempts):
            tmp = f"{dest}.tmp"
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "SinhalaStudio-CloudBurner/1.0"}
                )
                with urllib.request.urlopen(req, timeout=30) as resp, open(tmp, "wb") as out:
                    shutil.copyfileobj(resp, out)
                if os.path.isfile(tmp) and os.path.getsize(tmp) > 0:
                    os.replace(tmp, dest)
                    return
                raise RuntimeError("Empty response body")
            except Exception as err:
                last_err = err
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass
                if att + 1 < attempts:
                    time.sleep(1.5 * (att + 1))
        if last_err is not None:
            raise last_err

    try:
        # Refresh helper scripts ONLY if missing or older than 30s (notebook just fetched them!)
        # Isolated in its own try/except so a transient GitHub 503 NEVER skips T4 GPU EGL setup!
        for fname in ("flutter_native_renderer.py", "burner.py"):
            dest = os.path.join(wdir, fname)
            recently_fetched = (
                os.path.isfile(dest)
                and os.path.getsize(dest) > 1024
                and (time.time() - os.path.getmtime(dest)) < 30.0
            )
            if recently_fetched:
                continue
            try:
                _download_with_retry(
                    f"{repo_raw_base.rstrip('/')}/{fname}?t={bust}",
                    dest,
                    attempts=4,
                )
            except Exception as dl_err:
                if os.path.isfile(dest) and os.path.getsize(dest) > 1024:
                    print(f"ℹ️ Using already-downloaded {fname} (GitHub CDN busy: {dl_err})")
                else:
                    raise

        if sys.platform.startswith("linux"):
            # Ensure Sinhala fonts & EGL libs exist (run apt-get update only if Sinhala font missing)
            has_sinhala_font = any(
                os.path.isfile(p)
                for p in (
                    "/usr/share/fonts/truetype/noto/NotoSansSinhala-Regular.ttf",
                    "/usr/share/fonts/truetype/noto/NotoSansSinhala-Bold.ttf",
                    "/usr/share/fonts/truetype/sinhala/lklug.ttf",
                )
            )
            if not has_sinhala_font:
                subprocess.run(
                    ["apt-get", "-qq", "update"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
            subprocess.run(
                [
                    "apt-get", "-qq", "install", "-y",
                    "fonts-noto-core", "fonts-lklug-sinhala",
                    "libfontconfig1", "libfreetype6", "libegl1", "libgles2", "libgl1", "libglvnd0",
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )
            subprocess.run(
                ["fc-cache", "-f"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
            )

        import flutter_native_renderer
        import burner as _burner_mod
        importlib.reload(flutter_native_renderer)
        importlib.reload(_burner_mod)

        # 1. Install BtbN static GPL FFmpeg with full `overlay_cuda` + `scale_cuda` + `h264_nvenc`
        try:
            ff_bin, _ = _burner_mod.ensure_btbn_cuda_ffmpeg(wdir)
            caps = _burner_mod.detect_gpu_capabilities(ff_bin)
            fb_font = _burner_mod._find_fallback_sinhala_font() or "none"
            print(
                f"✅ FFmpeg GPU Pipeline: {caps.get('gpuLabel')} · "
                f"overlay_cuda={'ON (' + str(caps.get('overlayCudaBaseFmt')) + '+' + str(caps.get('overlayCudaOvlFmt')) + ')' if caps.get('hasOverlayCuda') else 'OFF (CPU overlay)'} · "
                f"direct_cuda={'ON' if (caps.get('hasScaleCudaRgba') or caps.get('hasDirectViaOverlayCuda')) else 'OFF'} · "
                f"Sinhala Font={os.path.basename(fb_font)}"
            )
        except Exception as ff_exc:
            print(f"⚠️ BtbN CUDA FFmpeg setup note ({ff_exc}); using system ffmpeg.")

        # 2. Download Skia kernel + flutter_tester fallback + TRUE GPU EGL Embedder!
        flutter_native_renderer.download_cloud_renderer_dill(repo_raw_base, wdir)
        tester_bin, _ = flutter_native_renderer.ensure_linux_flutter_tester(wdir)
        flutter_native_renderer.ensure_cloud_renderer_dill(wdir)

        try:
            flutter_native_renderer.ensure_nvidia_egl_ready()
            flutter_native_renderer.ensure_linux_gpu_embedder(wdir)
            gprobe = flutter_native_renderer.probe_gpu_embedder(wdir, force=True)
            if gprobe.get("available") and gprobe.get("hwGpu"):
                aot_tag = " [Release AOT Native x64]" if gprobe.get("aotMode") else ""
                print(
                    f"⚡ TRUE GPU Flutter Skia EGL Embedder ACTIVE{aot_tag}: "
                    f"{gprobe.get('vendor')} · {gprobe.get('renderer')} ({gprobe.get('version')})!"
                )
            else:
                print(
                    f"ℹ️ GPU EGL probe saw software/no-GPU ({gprobe.get('renderer') or gprobe.get('error')}); "
                    f"using native CPU Skia ({os.path.basename(tester_bin)})."
                )
        except Exception as gpu_exc:
            print(f"⚠️ GPU EGL embedder setup note ({gpu_exc}); using native Skia ({os.path.basename(tester_bin)}).")

        globals()["burn_manifest"] = _burner_mod.burn_manifest
        globals()["detect_gpu_and_encoder"] = _burner_mod.detect_gpu_and_encoder
    except Exception as exc:
        print(f"⚠️ Native Skia auto-setup note ({exc}); Pillow fallback available.")


def start_in_colab(colab_url: str = "", enable_qr_pairing: bool = False) -> None:
    """
    One-call entry point for Google Colab notebooks.
    Defaults to `drive.mount('/content/drive')` so it NEVER hits Colab's
    `MessageError: Error: credential propagation was unsuccessful` error!
    If `enable_qr_pairing=True`, attempts Drive REST API auth for QR code generation
    and gracefully falls back to `drive.mount('/content/drive')` if blocked by browser cookies.
    """
    _ensure_colab_native_skia_ready()
    if enable_qr_pairing:
        try:
            import google.auth
            from google.auth.transport.requests import Request
            from google.colab import auth as colab_auth

            print("🔐 Authenticating for QR Pairing mode...")
            colab_auth.authenticate_user()
            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])

            def get_fresh_token() -> str:
                if not creds.valid or creds.expired:
                    creds.refresh(Request())
                return creds.token

            token = get_fresh_token()
            drive_client = DriveRestClient(get_fresh_token)
            worker = CloudDriveQueueWorker(
                drive=drive_client,
                worker_type="colab",
                colab_url=colab_url,
            )
            worker.write_heartbeat(online=True)
            pairing_code = worker.build_pairing_code(token, expires_in=3300)
            _display_colab_ready_banner(
                gpu_label=worker.gpu_label,
                mode_note="Drive API + QR Pairing",
                pairing_code=pairing_code,
                email=worker.email,
            )
            worker.run_forever()
            return
        except Exception as e:
            print(f"⚠️ Colab popup auth unavailable ({e}). Switching automatically to reliable Google Drive Mount mode...")

    from google.colab import drive as colab_drive

    print("📂 Mounting your Google Drive (approve access in the prompt if shown)...")
    colab_drive.mount("/content/drive", force_remount=False)
    mydrive = "/content/drive/MyDrive"
    if not os.path.isdir(mydrive):
        raise RuntimeError("Google Drive mount folder /content/drive/MyDrive was not found.")

    worker = MountedDriveQueueWorker(mydrive_dir=mydrive, worker_type="colab")
    worker.write_heartbeat(online=True)
    _display_colab_ready_banner(
        gpu_label=worker.gpu_label,
        mode_note="Google Drive Mount (Direct — Works with 1-Tap Google Sign-In on Phone!)",
    )
    worker.run_forever()


if __name__ == "__main__":
    print("Run via Google Colab (`start_in_colab()`) or `run_pc_cloud_worker.py`.")

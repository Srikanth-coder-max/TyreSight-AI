import glob
import random
import time
from pathlib import Path
from typing import Dict, List

import cv2

from src.utils.config import RAW_DIR


class MultiCameraStream:
    def __init__(self, camera_ids: List[int] | None = None):
        self.camera_ids = camera_ids or [0, 1, 2, 3]
        self.captures: Dict[int, cv2.VideoCapture] = {}
        self.mirror_source_cap: cv2.VideoCapture | None = None
        
        # Sim mode fallback
        self.sample_images = []
        if RAW_DIR.exists():
            self.sample_images.extend(list(RAW_DIR.glob("**/*.jpg")))
        self.last_sim_time = 0.0

    def start(self) -> None:
        for cam_id in self.camera_ids:
            cap = cv2.VideoCapture(cam_id)
            if cap.isOpened():
                self.captures[cam_id] = cap
            else:
                cap.release()

        # If any cameras failed to open, find a working camera to act as a mirror
        missing_cams = [cid for cid in self.camera_ids if cid not in self.captures]
        if missing_cams:
            for probe_id in self.captures:
                self.mirror_source_cap = self.captures[probe_id]
                break
                
            if self.mirror_source_cap is None:
                # DirectShow is sometimes required on Windows to grab the main cam
                for probe_id in range(4):
                    fallback_cap = cv2.VideoCapture(probe_id, cv2.CAP_DSHOW)
                    if not fallback_cap.isOpened():
                        fallback_cap = cv2.VideoCapture(probe_id)
                    
                    if fallback_cap.isOpened():
                        self.mirror_source_cap = fallback_cap
                        break
                    else:
                        fallback_cap.release()
                        
            if self.mirror_source_cap is None:
                print("[Warn] System has ZERO working cameras or they are blocked. Using database fallback images.")

    def read_frames(self):
        frames = {}
        
        for cam_id, cap in self.captures.items():
            ok, frame = cap.read()
            if ok:
                frames[cam_id] = frame
                
        # If we have missing cameras, broadcast from the mirror source
        missing_cams = [cid for cid in self.camera_ids if cid not in frames]
        if missing_cams and self.mirror_source_cap is not None:
            ok, mirror_frame = self.mirror_source_cap.read()
            if ok:
                for missing in missing_cams:
                    frames[missing] = mirror_frame
                    
        # FINAL FALLBACK: If we still don't have frames (no cam available anywhere), simulate it!
        missing_cams = [cid for cid in self.camera_ids if cid not in frames]
        if missing_cams and self.sample_images:
            current_time = time.time()
            if current_time - self.last_sim_time > 1.0:
                img_path = random.choice(self.sample_images)
                sim_frame = cv2.imread(str(img_path))
                if sim_frame is not None:
                    for missing in missing_cams:
                        frames[missing] = sim_frame
                self.last_sim_time = current_time

        if not frames:
            time.sleep(0.1)
            
        return frames

    def stop(self) -> None:
        for cap in self.captures.values():
            cap.release()
        self.captures.clear()
        
        if self.mirror_source_cap is not None:
            if self.mirror_source_cap not in self.captures.values():
                self.mirror_source_cap.release()
            self.mirror_source_cap = None

"""Shared failover simulated camera stream used by both Flask and Tkinter entrypoints."""

import os
import time
from datetime import datetime

import cv2
import numpy as np

from database.db_manager import get_face_database_dir

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SimulatedCamera:
    """Fallback simulated camera feed when physical webcam hardware is unavailable."""

    def __init__(self, width=1040, height=560, label="CAM-SIMULATED [FAILOVER]"):
        self.width = int(width)
        self.height = int(height)
        self.label = label
        self.is_open = True
        self.is_simulated = True
        self.started_at = time.time()
        self.person_y = -40
        self.dir_y = 3
        self.pw, self.ph = 180, 280
        self.sprite = np.full((self.ph, self.pw, 3), 35, dtype=np.uint8)
        fh_face = int(self.ph * 0.45)

        face_dir = get_face_database_dir()
        face_img = None
        if os.path.isdir(face_dir):
            for emp_folder in sorted(os.listdir(face_dir)):
                emp_path = os.path.join(face_dir, emp_folder)
                if not os.path.isdir(emp_path):
                    continue
                for fname in sorted(os.listdir(emp_path)):
                    if os.path.splitext(fname)[1].lower() in ALLOWED_IMAGE_EXTENSIONS:
                        face_img = cv2.imread(os.path.join(emp_path, fname))
                        if face_img is not None:
                            break
                if face_img is not None:
                    break

        if face_img is not None:
            self.sprite[0:fh_face, 0:self.pw] = cv2.resize(face_img, (self.pw, fh_face))
        else:
            cv2.circle(self.sprite, (self.pw // 2, fh_face // 2), 35, (190, 210, 230), -1)
        cv2.rectangle(self.sprite, (15, fh_face), (self.pw - 15, self.ph - 50), (160, 110, 50), -1)

    def isOpened(self):
        return self.is_open

    def read(self):
        if not self.is_open:
            return False, None
        frame = np.full((self.height, self.width, 3), 28, dtype=np.uint8)
        self.person_y += self.dir_y
        if self.person_y > 180:
            self.dir_y = -3
        elif self.person_y < -40:
            self.dir_y = 3

        px = self.width // 2 - self.pw // 2
        py = int(self.person_y)
        y1, y2 = max(0, py), min(self.height, py + self.ph)
        x1, x2 = max(0, px), min(self.width, px + self.pw)
        if y2 > y1 and x2 > x1:
            sy1 = max(0, -py)
            frame[y1:y2, x1:x2] = self.sprite[sy1 : sy1 + (y2 - y1), 0 : (x2 - x1)]

        cv2.putText(
            frame,
            f"{self.label} {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            (28, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (16, 185, 129),
            2,
        )
        return True, frame

    def release(self):
        self.is_open = False

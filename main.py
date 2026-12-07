import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, "-m" , "pip" , "install", "-q", "--disable-pip-version-check", "-r", os.path.join(HERE, "requirements.txt")])
import cv2
import numpy as np
import onxruntime

options = onxruntime.SessionOptions()
options.enable_cpu_mem_arena = False
encoder = onxruntime.InferenceSession(os.path.join(HERE, "vision_encoder_uint8.onnx"), options)
decoder = onxruntime.InferenceSession(os.path.join(HERE, "prompt_encoder_mask_decoder_uint8.onnx"), options)

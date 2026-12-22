"""Run Air DJ:  python main.py [audio.wav] [--camera N] [--device N] [--vision opencv]  (V switches MediaPipe <-> OpenCV while running)"""
from airdj.app import main

if __name__ == "__main__":   # required: pitch rendering uses spawned worker processes
    main()

"""Run Air DJ:  python main.py [audio.wav] [--camera N] [--device N] [--layout stacked] [--dock left] [--pitch offline]  (P switches realtime <-> offline pitch while running)"""
from airdj.app import main

if __name__ == "__main__":   # required: offline pitch rendering uses spawned worker processes
    main()

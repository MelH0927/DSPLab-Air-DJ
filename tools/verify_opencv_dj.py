"""Exercise the actual contour and control pipeline without a camera."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from airdj.params import Params
from airdj.vision.contour_control import DwellControl, ForegroundHand


def main():
    background = np.full((450,800,3), 45, np.uint8)
    tracker = ForegroundHand()
    tracker.calibrate([background])
    params = Params()
    control = DwellControl(params)
    assert tracker.detect(background)[0] is None
    for i,key in enumerate(control.keys):
        x,y = 100+200*(i%4),130+225*(i//4)
        now = 0.
        def feed(offset):
            nonlocal now
            frame = background.copy()
            cv2.circle(frame,(x,y+offset),35,(90,145,200),-1)
            center, _, _ = tracker.detect(frame)
            control.update(center, frame.shape, now)
            now += 1/30
        for _ in range(21):
            feed(0)
        assert control.key == key
        before = control.normalized(key)
        for _ in range(15):
            feed(40 if before > .5 else -40)
        after = control.normalized(key)
        assert abs(after-before) > .1
        control.update(tracker.detect(background)[0],background.shape,now)
        assert control.key is None and control.normalized(key)==after
        print(f'PASS {key}: {before:.3f} -> {after:.3f} normalized, release holds value')


if __name__ == '__main__':
    main()

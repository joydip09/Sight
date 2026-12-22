"""Small labelled COCO128 sanity check, not a validation benchmark."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .omni import Detector
from .detection_types import bbox_iou

NAMES = {41:'cup',63:'laptop',64:'mouse',67:'cell phone'}


def compare(root):
    fixtures = []
    for path in sorted((root/'labels/train2017').glob('*.txt')):
        labels = np.loadtxt(path,ndmin=2)
        if not labels.size or not any(row[0] in NAMES for row in labels):
            continue
        image=cv2.imread(str(root/'images/train2017'/f'{path.stem}.jpg'))
        h,w=image.shape[:2]
        truth=[(NAMES[c], ((x-bw/2)*w,(y-bh/2)*h,bw*w,bh*h)) for c,x,y,bw,bh in labels if c in NAMES]
        fixtures.append((image,truth))
    if not fixtures:
        raise ValueError('Expected COCO128 labels/train2017 and images/train2017')
    print('images',len(fixtures))
    for mode in ['text','fixed']:
        detector = Detector(mode, ', '.join(NAMES.values()))
        counts = {name:Counter() for name in NAMES.values()}
        times=[]
        for image, truth in fixtures:
            unmatched = truth.copy()
            start = perf_counter()
            results=detector.detect(image)
            times.append(1000*(perf_counter()-start))
            for item in results:
                name=item['label']
                if name not in counts:
                    continue
                score,index=max(((bbox_iou(box,item['bbox']),i) for i,(label,box) in enumerate(unmatched) if label==name),default=(0,-1))
                if score>=.5:
                    unmatched.pop(index)
                    counts[name]['hit']+=1
                else:
                    counts[name]['false']+=1
            for name,_ in unmatched:
                counts[name]['miss']+=1
        print(mode,detector.provider,counts,sum(counts.values(),Counter()),'median/p95 ms',np.percentile(times,[50,95]))
        del detector


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    compare(parser.parse_args().root)

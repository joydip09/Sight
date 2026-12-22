"""Local object search and short-term, class-aware motion association."""
from math import hypot
from pathlib import Path

import cv2
import numpy as np

try:
    from .foundation import Module
except ImportError:
    from foundation import Module

ROOT = Path(__file__).resolve().parents[1] / 'models'


class Detector:
    def __init__(self, mode, query='', example=None):
        import torch
        from ultralytics import YOLO, YOLOE
        self.mode = mode
        self.fallback_reason = ''
        self.device = 'cpu'
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1536 * 1024**2:
            self.device = 0
        else:
            self.fallback_reason = 'CUDA unavailable or insufficient free VRAM'
        fixed = mode == 'fixed'
        path = ROOT / ('yolo26n.pt' if fixed else 'yoloe-26s-seg.pt')
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path.name}; run python -m python.setup_omni')
        self.model = (YOLO if fixed else YOLOE)(str(path))
        warm = np.zeros((480,640,3), np.uint8)
        kwargs = {}
        if mode == 'text':
            import clip  # noqa: F401 - fail before Ultralytics can attempt an automatic install
            from ultralytics.nn.text_model import MobileCLIPTS
            weights = ROOT / 'mobileclip2_b.ts'
            if not weights.is_file():
                raise FileNotFoundError('Missing models/mobileclip2_b.ts')
            names = list(dict.fromkeys(s.strip() for s in query.split(',') if s.strip()))
            if not names or len(names)>12:
                raise ValueError('Enter 1–12 comma-separated object names')
            net = self.model.model
            net.clip_model = MobileCLIPTS('cpu', str(weights))
            embeddings = net.get_text_pe(names, cache_clip_model=True)
            del net.clip_model
            self.model.set_classes(names, embeddings)
        elif mode == 'example':
            warm, (x,y,w,h) = example
            kwargs = dict(refer_image=warm, visual_prompts={'bboxes':np.array([[x,y,x+w,y+h]],np.float32),
                                                           'cls':np.array([0])})
        self._predict(warm, **kwargs)
        self.provider = str(self.model.predictor.model.device)

    def _predict(self, image, **kwargs):
        return self.model.predict(image, device=self.device, imgsz=512, conf=.25, max_det=24,
                                  verbose=False, save=False, **kwargs)[0]

    def detect(self, image, masks=False):
        result = self._predict(image)
        polygons = result.masks.xy if masks and result.masks is not None else []
        hits = []
        for i,(x,y,right,bottom,score,cls) in enumerate(result.boxes.data.cpu().tolist()):
            name = 'example' if self.mode == 'example' else result.names[int(cls)]
            item = dict(label=name,confidence=round(score,4),bbox=[round(x),round(y),max(1,round(right-x)),max(1,round(bottom-y))])
            if i<len(polygons) and len(polygons[i])>=3:
                item['mask'] = cv2.approxPolyDP(polygons[i], 1.5, True).reshape(-1,2).astype(int).tolist()
            hits.append(item)
        return hits


class Tracks:
    def __init__(self):
        self.serial = 0
        self.active = {}

    def update(self, hits, now):
        self.active = {k:v for k,v in self.active.items() if now-v['time'] <= .9}
        costs = []
        for i, hit in enumerate(hits):
            x,y,w,h = hit['bbox']
            for key,t in self.active.items():
                if t['label'] != hit['label']:
                    continue
                dt = min(.35,now-t['time'])
                dx = x+w/2-t['x']-dt*t['vx']
                dy = y+h/2-t['y']-dt*t['vy']
                dist = hypot(dx,dy)/max(20,hypot(w,h))
                size = abs(w-t['w'])/w + abs(h-t['h'])/h
                if dist < 1.15 and size < 1.5:
                    costs.append((dist+.3*size,key,i))
        matches = {}
        for _,key,i in sorted(costs):
            if i not in matches and key not in matches.values():
                matches[i] = key
        boxes = []
        for i, hit in enumerate(hits):
            key = matches.get(i)
            if not key:
                self.serial += 1
                key = f'obj-{self.serial}'
            x,y,w,h = hit['bbox']
            x,y = x+w/2,y+h/2
            old = self.active.get(key)
            vx = vy = 0
            if old:
                dt = max(.01, now-old['time'])
                vx = .2*old['vx']+.8*(x-old['x'])/dt
                vy = .2*old['vy']+.8*(y-old['y'])/dt
            self.active[key] = dict(label=hit['label'],x=x,y=y,w=w,h=h,vx=vx,vy=vy,time=now,
                                    alias=old['alias'] if old else '')
            boxes.append(dict(hit,id=key,source='omni',alias=self.active[key]['alias']))
        return boxes


class Omni:
    def __init__(self):
        self.tracks = Tracks()
        self.lane = Module('omni',None,lambda obj,*args:obj.detect(*args),budget=.12,preserve_state=True)
        self.reset()

    def reset(self):
        self.lane.release()
        self.lane.factory = None
        self.tracks.active.clear()
        self.key = self.selected = None
        self.error = ''

    def step(self, packet, state, roi, interaction):
        mode = state.omni_mode
        key = (mode, state.omni_query if mode=='text' else '')
        if mode=='off':
            if self.key:
                self.reset()
            state.object_id = state.object_label = None
            state.new_example = False
            return []
        if key != self.key or state.new_example:
            self.reset()
            self.key = key
            state.new_example = False
            example = None
            if mode == 'example':
                if roi is None:
                    self.error = 'Draw an ROI, then press Use ROI.'
                else:
                    example = (packet.image.copy(), tuple(roi))
            self.lane.factory = lambda: Detector(mode,key[1],example)
        clicked, alias = state.object_id, state.object_label
        state.object_id = state.object_label = None
        if self.error:
            return []
        try:
            if not self.lane.load(block=False):
                return []
            self.lane.factory = None  # no retained example frame
            hits = self.lane.process(packet.image,state.spectre=='masks')
        except Exception as exc:
            self.lane.release()
            self.lane.factory = None
            self.error = str(exc)[:160]
            return []
        boxes = self.tracks.update(hits or [],packet.captured_at)
        if clicked == 'none':
            self.selected = None
        if clicked in self.tracks.active:
            self.selected = clicked
            if alias is not None:
                self.tracks.active[clicked]['alias'] = alias
        if self.selected not in self.tracks.active:
            self.selected = None
        if interaction and interaction.get('pick'):
            a,b = interaction['pick']
            h,w = packet.image.shape[:2]
            candidates = []
            for item in boxes:
                x,y,bw,bh = item['bbox']
                if x <= a*w <= x+bw and y <= b*h <= y+bh:
                    candidates.append((bw*bh,item['id']))
            if candidates:
                self.selected = min(candidates)[1]
        for item in boxes:
            item['alias'] = self.tracks.active[item['id']]['alias']
            item['selected'] = item['id']==self.selected
        return boxes

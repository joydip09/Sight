"""Display-only transforms. Never pass transformed pixels back to a detector."""
import cv2
import numpy as np


class Effects:
    def __init__(self):
        self.key = self.previous = self.heat = None
        self.trails = {}

    def render(self, image, mode, boxes, split=1.):
        h,w = image.shape[:2]
        if self.key != (mode,w,h):
            self.__init__()
            self.key = mode,w,h
        if mode == 'normal':
            return image
        if mode == 'edges':
            out = cv2.cvtColor(cv2.Canny(image,60,140),cv2.COLOR_GRAY2BGR)
        elif mode in ('flow','heat'):
            gray = cv2.cvtColor(cv2.resize(image,(240,160)),cv2.COLOR_BGR2GRAY)
            old = self.previous if self.previous is not None else gray
            self.previous = gray
            if mode == 'flow':
                flow = cv2.calcOpticalFlowFarneback(old,gray,None,.5,3,15,3,5,1.2,0)
                mag,angle = cv2.cartToPolar(flow[:,:,0],flow[:,:,1],angleInDegrees=True)
                hsv = np.stack((angle/2,np.full_like(mag,240),np.clip(mag*44,0,255)),axis=-1)
                out = cv2.resize(cv2.cvtColor(hsv.astype(np.uint8),cv2.COLOR_HSV2BGR),(w,h))
            else:
                delta = (cv2.absdiff(old,gray)>20).astype(np.float32)
                self.heat = delta if self.heat is None else self.heat*.93+delta
                intensity = np.clip(cv2.GaussianBlur(self.heat,(11,11),0)*90,0,255).astype(np.uint8)
                layer = cv2.resize(cv2.applyColorMap(intensity,cv2.COLORMAP_INFERNO),(w,h))
                out = cv2.addWeighted(image,.64,layer,.8,0)
        else:
            out = image.copy()
            if mode=='trails':
                next_trails = {}
                for box in boxes:
                    key = box['source'] if 'source' in box else box['label']
                    key = key,box['id']
                    x,y,bw,bh = box['bbox']
                    path = (self.trails.get(key,[])+[(x+bw//2,y+bh//2)])[-36:]
                    next_trails[key] = path
                    cv2.polylines(out,[np.array(path,np.int32)],False,(55,240,185),3,cv2.LINE_AA)
                self.trails = next_trails
            elif mode=='masks':
                for box in boxes:
                    if len(box.get('mask',[]))>=3:
                        cv2.fillPoly(out,[np.array(box['mask'],np.int32)],(64,245,180) if box.get('selected') else (255,166,50))
                out = cv2.addWeighted(image,.55,out,.45,0)
        cut = round(w*split)
        if cut < w:
            out[:,cut:] = image[:,cut:]
        return out

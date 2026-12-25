"""Which sides a face finder (MediaPipe, full range) finds a face from, seen from 40 degrees above.
python -I above_faces.py abovec.jpg above_faces.json   (abovec.jpg: what bakeabovec.html makes, in colour)"""
import sys
# several crops of each, so that it does not hang on one of them
import cv2, numpy as np, mediapipe as mp, json
im=cv2.cvtColor(cv2.imread(sys.argv[1]),cv2.COLOR_BGR2RGB); T=480
grey=np.array([0x8a,0x8f,0x94],np.uint8); out={}
for pose,name in enumerate(('level','down')):
    votes=np.zeros(37); where=[[] for _ in range(37)]; runs=[]
    for pad,dx,dy in ((0,0,0),(60,0,0),(120,0,0),(60,25,0),(60,-25,0),(60,0,25),(60,0,-25),(240,0,0),(0,0,-20)):
        S=T+2*pad; hit=[]
        for sel in (1,):
            with mp.solutions.face_detection.FaceDetection(model_selection=sel,min_detection_confidence=0.5) as d:
                for i in range(37):
                    x,y=(i%8)*T,(pose*5+i//8)*T; c=np.tile(grey,(S,S,1)); c[pad:pad+T,pad:pad+T]=im[y:y+T,x:x+T]; c=np.roll(c,(dy,dx),(0,1)).copy()
                    r=d.process(c).detections
                    if r:
                        q=max(r,key=lambda k:k.score[0]); b=q.location_data.relative_bounding_box; hit.append(i); votes[i]+=1
                        where[i].append([(b.xmin*S-pad-dx)/T,(b.ymin*S-pad-dy)/T,b.width*S/T,b.height*S/T])
        runs.append(len(hit))
    n=9; sure=[i for i in range(37) if votes[i]>n/2]; full=len(sure)*2-(0 in sure)-(36 in sure)
    print(name,'per crop',runs,'| found in most crops:',sure,'=',full,'of 72'); print('   votes',votes.astype(int).tolist())
    out[name]={str(i):np.round(np.median(where[i],0),3).tolist() for i in sure}
json.dump(out,open(sys.argv[2],'w')); print(json.dumps(out)[:900])

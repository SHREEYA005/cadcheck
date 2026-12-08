import cv2, numpy as np, json
PAPER=(243,246,250); INK=(24,26,28); MUT=(112,116,120)
F=cv2.FONT_HERSHEY_SIMPLEX; FD=cv2.FONT_HERSHEY_DUPLEX
W=2600
def t(img,s,o,sc,col,th=2,f=F): cv2.putText(img,s,o,f,sc,col,th,cv2.LINE_AA)
canvas=[]
head=np.full((300,W,3),PAPER,np.uint8)
t(head,"CADCheck  -  CAD-to-Real part presence verification",(60,100),2.3,INK,5,FD)
t(head,"Problem Statement 1  |  Shreeya Devan, B.Tech CSE (AI & ML), VIT Chennai  |  OpenCV + NumPy, no training data, CPU only",(62,160),1.0,MUT,2)
# KPI row
kp=[("4 / 4","missing parts flagged",(60,160,40)),("0","missing parts passed as present",(60,160,40)),
    ("0","good parts wrongly failed",(60,160,40)),("18 / 32","parts this view cannot judge",(20,130,200)),
    ("12 s","per 12 MP image",(100,100,100))]
x=60
for n,l,c in kp:
    t(head,n,(x,246),1.9,c,4,FD); t(head,l,(x,282),0.78,MUT,2)
    x+= max(cv2.getTextSize(l,F,0.78,2)[0][0], cv2.getTextSize(n,FD,1.9,4)[0][0])+66
cv2.line(head,(0,297),(W,297),(224,222,218),3)
canvas.append(head)
for tag,cap in [('TestImage1','TestImage 1  -  hex nut AND its washer removed   ->   both reported ABSENT'),
                ('TestImage2','TestImage 2  -  washer removed, bolt left in place   ->   washer escalated, nut correctly confirmed present'),
                ('TestImage3','TestImage 3  -  nut scribbled over with washer-coloured paint, washer intact   ->   nut escalated')]:
    im=cv2.imread(f'results/{tag}_CADonly_inspection.png')
    im=cv2.resize(im,(W-120,int((W-120)*im.shape[0]/im.shape[1])),interpolation=cv2.INTER_AREA)
    band=np.full((104,W,3),PAPER,np.uint8); t(band,cap,(60,70),1.05,INK,3)
    body=np.full((im.shape[0]+36,W,3),PAPER,np.uint8); body[18:18+im.shape[0],60:60+im.shape[1]]=im
    cv2.rectangle(body,(60,18),(60+im.shape[1],18+im.shape[0]),(224,222,218),3)
    canvas.extend([band,body])
foot=np.full((150,W,3),PAPER,np.uint8)
cv2.line(foot,(0,4),(W,4),(224,222,218),3)
t(foot,"Four-state output:  PRESENT / ABSENT / UNCERTAIN / NOT-OBSERVABLE.  A part the camera cannot see is never reported as missing -",(60,66),0.95,MUT,2)
t(foot,"of the 32 parts in the catalogue this view exposes only 14, so the other 18 are reported as not observable rather than absent.",(60,112),0.95,MUT,2)
canvas.append(foot)
out=np.vstack(canvas)
cv2.imwrite('results/SUBMISSION_PS1_overview.png',out,[cv2.IMWRITE_PNG_COMPRESSION,6])
print(out.shape)

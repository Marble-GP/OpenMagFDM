import sys, cv2, numpy as np   # needs opencv-python, numpy, Pillow
from PIL import Image
base=sys.argv[1]; tiff=sys.argv[2]
az=cv2.imread(tiff, cv2.IMREAD_UNCHANGED)[::-1]   # the 2D Az TIFF is stored bottom-up
im=np.array(Image.open(base+'.png').convert('RGB')).astype(int)
cols={'A+':(200,40,40),'A-':(100,20,20),'B+':(40,200,40),'B-':(20,100,20),'C+':(40,40,200),'C-':(20,20,100)}
print('2D mean Az per group [Wb/m]:', ' '.join('%s=%.7g'%(k,az[(im==np.array(c)).all(axis=2)].mean()) for k,c in cols.items()))

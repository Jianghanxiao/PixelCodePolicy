"""Source robot ink under brown/low-value camera colour, retaining dark nib ink."""
import numpy as np,cv2

def calibration_ink(image,roi):
 y0,y1,x0,x1=roi;rgb=np.asarray(image);g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);h=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,np.ones((7,7),np.uint8))
 # Source ink is sometimes low-value brown with S above90; it is thin/dark,
 # whereas the coloured gripper is a broad high-saturation, brighter surface.
 body=((h[:,:,1]>130)&(h[:,:,2]>100)).astype(np.uint8);body=cv2.dilate(body,np.ones((15,15),np.uint8));mask=(bh>5)&((h[:,:,1]<90)|(h[:,:,2]<100))&(body==0)
 return mask[y0:y1,x0:x1].astype(np.uint8)

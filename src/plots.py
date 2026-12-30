"""Minimal labelled raster plots using installed Pillow; no Matplotlib required."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS=['#167D9A','#D36D39','#7157A3','#548947','#CA4373','#777777']


def font(size):
    for path in ['C:/Windows/Fonts/arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(path).exists():
            return ImageFont.truetype(path,size)
    return ImageFont.load_default(size=size)


def canvas(title):
    image=Image.new('RGB',(1200,800),'white');d=ImageDraw.Draw(image)
    d.text((55,25),title,fill='#142D44',font=font(24))
    return image,d


def line_plot(path,series,title,xlabel,ylabel,unit=False):
    im,d=canvas(title); left,top,right,bottom=125,105,1100,660
    xs=np.concatenate([np.asarray(s[1]) for s in series]);ys=np.concatenate([np.asarray(s[2]) for s in series])
    xmin,xmax=(0.,1.) if unit else (float(xs.min()),float(xs.max()))
    ymin,ymax=(0.,1.) if unit else (min(0.,float(ys.min())),float(ys.max())*1.06)
    xmax=max(xmax,xmin+1e-9);ymax=max(ymax,ymin+1e-9)
    def point(x,y):return (left+(x-xmin)/(xmax-xmin)*(right-left),bottom-(y-ymin)/(ymax-ymin)*(bottom-top))
    for t in np.linspace(0,1,6):
        yy=bottom-t*(bottom-top);xx=left+t*(right-left)
        d.line((left,yy,right,yy),fill='#E2E8ED')
        d.text((15,yy-11),f'{ymin+t*(ymax-ymin):.3g}',fill='#34495E',font=font(20))
        d.text((xx-15,bottom+13),f'{xmin+t*(xmax-xmin):.3g}',fill='#34495E',font=font(20))
    d.line((left,top,left,bottom,right,bottom),fill='#34495E',width=2)
    for i,(label,x,y) in enumerate(series):
        pts=[point(float(a),float(b)) for a,b in zip(x,y)]
        if len(pts)>1:d.line(pts,fill=COLORS[i%6],width=4)
        if len(pts)==1:d.ellipse((pts[0][0]-4,pts[0][1]-4,pts[0][0]+4,pts[0][1]+4),fill=COLORS[i%6])
        d.text((150+i*300,72),str(label),fill=COLORS[i%6],font=font(22))
    d.text((420,735),xlabel,fill='#142D44',font=font(24))
    d.text((125,690),ylabel,fill='#142D44',font=font(21))
    im.save(path)


def bars(path,labels,values,title,ylabel):
    im,d=canvas(title);m=max(max(values),1)
    for i,(label,value) in enumerate(zip(labels,values)):
        x=200+i*450;y=650-480*value/m
        d.rectangle((x,y,x+220,650),fill=COLORS[i%6])
        d.text((x,y-38),str(value),fill='#142D44',font=font(25))
        d.text((x,675),str(label),fill='#142D44',font=font(24))
    d.text((70,80),ylabel,fill='#142D44',font=font(22));im.save(path)


def heatmap(path,array,labels,title,vmin=0,vmax=1,counts=False):
    im,d=canvas(title);n=len(array);left,top,size=160,120,570;step=size/n
    low,high=(0,max(float(np.max(array)),1)) if counts else (vmin,vmax)
    for i in range(n):
        for j in range(n):
            t=float(np.clip((array[i,j]-low)/(high-low),0,1))
            color=(int(240-215*t),int(247-125*t),int(250-95*t))
            d.rectangle((left+j*step,top+i*step,left+(j+1)*step,top+(i+1)*step),fill=color)
            if counts:d.text((left+j*step+step*.42,top+i*step+step*.43),str(int(array[i,j])),fill='white' if t>.5 else '#142D44',font=font(40))
        d.text((left+i*step,top+size+12),labels[i],fill='#142D44',font=font(18 if n>4 else 24))
        d.text((15,top+i*step+8),labels[i],fill='#142D44',font=font(18 if n>4 else 24))
    d.text((790,200),f'Low: {low:.2g}',fill='#142D44',font=font(24))
    d.text((790,245),f'High: {high:.2g}',fill='#142D44',font=font(24))
    if counts:
        d.text((270,745),'Predicted label (columns)',fill='#142D44',font=font(22))
        d.text((790,320),'True label: rows',fill='#142D44',font=font(22))
    im.save(path)


def scatter_plot(path,xy,labels,title,xlabel,ylabel):
    im,d=canvas(title);lo=xy.min(axis=0);hi=xy.max(axis=0)
    for (x,y),label in zip(xy,labels):
        xx=125+975*(x-lo[0])/max(1e-9,hi[0]-lo[0]);yy=650-500*(y-lo[1])/max(1e-9,hi[1]-lo[1])
        d.ellipse((xx-4,yy-4,xx+4,yy+4),fill=COLORS[int(label)%6])
    d.line((125,150,125,650,1100,650),fill='#142D44',width=2)
    d.text((420,740),xlabel,fill='#142D44',font=font(24))
    d.text((125,690),ylabel+' (origin/range from training PCA)',fill='#142D44',font=font(21))
    for i,k in enumerate(np.unique(labels)):d.text((150+i*145,80),f'Cluster {k}',fill=COLORS[int(k)%6],font=font(20))
    # Numeric endpoint labels preserve the PCA score scale.
    d.text((125,660),f'{lo[0]:.2f}',fill='#142D44',font=font(18))
    d.text((1030,660),f'{hi[0]:.2f}',fill='#142D44',font=font(18))
    d.text((20,150),f'{hi[1]:.2f}',fill='#142D44',font=font(18))
    d.text((20,630),f'{lo[1]:.2f}',fill='#142D44',font=font(18))
    im.save(path)


def histograms(path,x,labels,title):
    """Training-only overview with explicit raw feature range and count axes."""
    im=Image.new('RGB',(1800,2200),'white');d=ImageDraw.Draw(im)
    d.text((45,20),title,fill='#142D44',font=font(28))
    for j,label in enumerate(labels):
        col,row=j%3,j//3;left=75+col*595;top=105+row*205;width=470;height=120
        values,edges=np.histogram(x[:,j],bins=10);peak=max(1,int(values.max()))
        d.text((left,top-32),label,fill='#142D44',font=font(20))
        for k,value in enumerate(values):
            a=left+k*width/10;b=left+(k+1)*width/10-2
            d.rectangle((a,top+height-height*value/peak,b,top+height),fill=COLORS[0])
        d.line((left,top,left,top+height,left+width,top+height),fill='#34495E',width=2)
        d.text((left-48,top),str(peak),fill='#34495E',font=font(16))
        d.text((left,top+height+8),f'{edges[0]:.3g}',fill='#34495E',font=font(16))
        d.text((left+width-70,top+height+8),f'{edges[-1]:.3g}',fill='#34495E',font=font(16))
    d.text((75,2170),'Horizontal: raw feature value (source units); vertical: training records per bin',fill='#142D44',font=font(20))
    im.save(path)

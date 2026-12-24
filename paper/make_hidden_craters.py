"""Make the 144 hidden craters and their noisy 20-minute recordings.

Craters 0-95 have lava 0.7-3 rim radii deep, 96-143 have it 0.25-1 deep.
Writes hidden_recordings_full.npy next to this script (not kept in the repository: 7 MB).
"""
from pathlib import Path
from multiprocessing import Pool
from fast_fdtd import *
from cratersong.model import Crater
FS=10.
def one(n):
  deep=n<96; s=n if deep else n-96; lo,hi=(.7,3.) if deep else (.25,1.)
  r=np.random.default_rng((520000 if deep else 640000)+s); kind=('funnel','cone','nested')[s%3]
  a=r.uniform(50,150); D=a*np.exp(r.uniform(np.log(lo),np.log(hi)))
  b=a*(r.uniform(.2,.95) if kind!='cone' else r.uniform(.25,.7)); h=D*(1. if kind=='cone' else r.uniform(.1,.9)); pw=np.exp(r.uniform(-.7,.7)) if kind!='cone' else 1.
  hh=np.linspace(0,h,30); R=b+(a-b)*(1-hh/h)**pw
  z=np.r_[hh,max(D,h)*2.]; R=np.r_[R,b*r.uniform(.7,1.) if kind!='cone' else max(b*.6,8)]
  if kind=='cone': z=np.r_[hh,h*2.]; R[-1]=max(b-(a-b),b*.4)
  off=0.
  if kind=='nested':                                   # sits in a bigger, shallower crater
    A=a*r.uniform(1.8,3.5); off=a*r.uniform(.3,1.); z=np.r_[0,off,off+min(.5,z[1]/2),z[1:]+off]; R=np.r_[A*1.08,A,R[0],R[1:]]
  true=D+off; T=r.uniform(0,200); air=Air(10.); loss=r.choice([0,r.uniform(0,.2)])
  c=Crater(z,R,true,Air(T)); dx=max(2.5,min(5.,b/5)); size=1500 if kind!='nested' else 2200
  f0=c.gas.c/4/(D+.6*a); rec=max(600.,2.*R[0]); sg=.08
  fd=sim(c,air,sigma=sg,t_end=26,dx=dx,size=size,receiver=rec,decay=loss*np.pi*f0)
  # recording: 20 minutes of puffs or steady roar, plus wind
  n=int(1200*FS); f=np.fft.rfftfreq(n,1/FS); f[0]=1e-9
  H=(np.exp(-2j*np.pi*np.outer(f[f<4.5],fd['t']))@fd['p'])/(np.exp(-2j*np.pi*np.outer(f[f<4.5],fd['t']))@fd['source'])
  steady=bool(r.random()<.5); Ts=np.exp(r.uniform(np.log(.05),np.log(.5))); sl=r.uniform(1,2.5) if steady else 2.
  x=r.normal(size=n) if steady else (r.random(n)<.3/FS)*r.lognormal(0,.6,n)
  S=np.fft.rfft(x)/(1+(2*np.pi*f*Ts)**2)**(sl/2); Y=np.zeros(len(f),complex); Y[f<4.5]=S[f<4.5]*H; y=np.fft.irfft(Y,n)
  w=np.fft.rfft(r.normal(size=n))/np.maximum(f,.05)**r.uniform(.5,1.5); w[f>4.5]=0; w=np.fft.irfft(w,n)
  snr=np.exp(r.uniform(np.log(4),np.log(30))); 
  bp=lambda q:np.fft.irfft(np.fft.rfft(q)*((f>.7*f0)&(f<2*f0)),n).std()
  y=y/bp(y)+w/bp(w)/snr
  survey=R*(1+.04*r.normal()); 
  return dict(kind=kind,D=true,a=a,b=b,T=T,loss=loss,steady=steady,sl=sl,Ts=Ts,snr=snr,z=z,R=survey,Rtrue=R,y=y.astype('f4'))
if __name__=='__main__':
  with Pool(2) as p: out=p.map(one,range(144),chunksize=1)
  np.save(Path(__file__).with_name('hidden_recordings_full.npy'),out,allow_pickle=True); print(len(out))

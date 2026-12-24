"""C version of cratersong/fdtd.py, about ten times faster. Needs gcc (or cc)."""
import ctypes
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from cratersong.model import Air,GAMMA
LIB = HERE / 'fd.so'
if not LIB.exists():
    subprocess.run(['cc', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', str(HERE / 'fd.c'), '-o', str(LIB), '-lm'], check=True)
L=ctypes.CDLL(str(LIB)); F=np.ctypeslib.ndpointer(np.float32,flags='C'); I=np.ctypeslib.ndpointer(np.int32,flags='C')
L.run.argtypes=[ctypes.c_int]*5+[F]*4+[I,ctypes.c_float,ctypes.c_float,F]; L.run.restype=None
def sim(cr,air,sigma=.15,t_end=20.,dx=4.,size=1800.,receiver=600.,decay=0.):
    """decay: amplitude decay rate (1/s) inside the crater"""
    nr=int(size/dx);nd=int(round(cr.floor/dx));nz=nd+nr
    r=(np.arange(nr)+.5)*dx;z=(np.arange(nz)+.5)*dx-nd*dx
    o=np.ones((nz,nr),bool);o[:nd]=r[None]<cr.at(-z[:nd])[:,None]
    rho=np.full((nz,nr),air.rho);rho[:nd]=cr.gas.rho
    K=GAMMA*air.pressure;dt=.6*dx/max(cr.gas.c,air.c)/2**.5;nt=int(t_end/dt)
    bz=np.where(o[1:]&o[:-1],2*dt/dx/(rho[1:]+rho[:-1]),0);br=np.where(o[:,1:]&o[:,:-1],dt/dx/rho[:,1:],0)
    n=int(.5*size/dx);ramp=np.zeros((nz,nr));g=np.linspace(0,1,n)**3;ramp[:,-n:]=g;ramp[-n:]=np.maximum(ramp[-n:],g[:,None])
    D=np.exp(-dt*8*ramp);D[:nd]*=np.exp(-dt*2*decay)     # pressure damped only, so x2 for the energy
    b=o[0];area=np.sum(2*np.pi*r[b]*dx);t=np.arange(nt)*dt;s=np.exp(-.5*((t-5*sigma)/sigma)**2)
    out=np.zeros(nt,np.float32);f=lambda a:np.ascontiguousarray(a,np.float32)
    L.run(nz,nr,nd,nt,int(receiver/dx),f(bz),f(br),f(D),f(s),b.astype(np.int32),area,dt*K/dx,out)
    return dict(t=t,p=out.astype(float),source=s,dt=dt)

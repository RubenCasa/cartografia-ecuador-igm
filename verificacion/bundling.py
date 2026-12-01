"""Force-Directed Edge Bundling (Holten y van Wijk, 2009), version vectorizada en numpy.
Entrada: aristas dirigidas [(x0,y0,x1,y1)] en km. Salida: polilineas (E, P, 2) que conservan el sentido origen->destino."""
import numpy as np
def compat(ed):
    p0=ed[:,:2]; p1=ed[:,2:]; v=p1-p0; L=np.linalg.norm(v,axis=1); u=v/L[:,None]
    ca=np.abs(u@u.T)                                                        # angulo
    la=(L[:,None]+L[None,:])/2; cs=2/(la/np.minimum(L[:,None],L[None,:])+np.maximum(L[:,None],L[None,:])/la)   # escala
    m=(p0+p1)/2; dm=np.linalg.norm(m[:,None]-m[None,:],axis=2); cp=la/(la+dm)                                  # posicion
    # visibilidad
    def vis(i,j):
        a,b=p0[j],p1[j]; ab=b-a; t0=np.clip(((p0[i]-a)@ab)/(ab@ab),0,1); t1=np.clip(((p1[i]-a)@ab)/(ab@ab),0,1)
        i0=a+t0*ab; i1=a+t1*ab; im=(i0+i1)/2; mm=(p0[j]+p1[j])/2
        return max(0,1-2*np.linalg.norm(mm-im)/max(np.linalg.norm(i0-i1),1e-9))
    E=len(ed); cv=np.ones((E,E))
    for i in range(E):
        for j in range(i+1,E): cv[i,j]=cv[j,i]=min(vis(i,j),vis(j,i))
    C=ca*cs*cp*cv; np.fill_diagonal(C,0); return C,u
EPS=8.0; MAXD=2.0     # km: suavizado de la fuerza y desplazamiento maximo por iteracion
def fdeb(ed,K=0.1,S0=1.0,I0=50,cycles=6,thr=0.6):
    """Devuelve (E, 2**cycles+1, 2) puntos por arista. S0: paso inicial (km por unidad de fuerza)."""
    ed=np.asarray(ed,float); E=len(ed); C,u=compat(ed); C=np.where(C>thr,C,0.0)
    same=(u@u.T)>=0                                                          # j con el mismo sentido general que i
    pts=np.stack([ed[:,:2]+(ed[:,2:]-ed[:,:2])*t for t in np.linspace(0,1,3)],axis=1)   # 1 punto interior
    L=np.linalg.norm(ed[:,2:]-ed[:,:2],axis=1); S=S0; I=I0
    for c in range(cycles):
        for _ in range(int(round(I))):
            n=pts.shape[1]; kP=K/(L*(n-1)); F=np.zeros_like(pts)
            F[:,1:-1]=kP[:,None,None]*(pts[:,:-2]+pts[:,2:]-2*pts[:,1:-1])
            rev=pts[:,::-1]
            for k in range(1,n-1):
                q=np.where(same[:,:,None],pts[None,:,k,:],rev[None,:,k,:])       # punto homologo de j alineado con i
                d=q-pts[:,None,k,:]; dist=np.linalg.norm(d,axis=2)[:,:,None]+1e-6
                F[:,k]+=np.sum(C[:,:,None]*d/(dist**2+EPS**2),axis=1)                # fuerza electrostatica ~ 1/distancia (suavizada)
            step=S*F[:,1:-1]; nrm=np.linalg.norm(step,axis=2,keepdims=True); pts[:,1:-1]+=step*np.minimum(1,MAXD/(nrm+1e-9))
        n=pts.shape[1]; new=np.empty((E,2*n-1,2)); new[:,0::2]=pts; new[:,1::2]=(pts[:,:-1]+pts[:,1:])/2; pts=new
        S/=2; I*=2/3
    return pts

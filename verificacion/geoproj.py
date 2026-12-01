"""Proyecciones cartograficas implementadas en numpy (equivalentes a pyproj para este caso)."""
import numpy as np
A=6378137.0; F=1/298.257222101; E2=F*(2-F); N=F/(2-F)
# serie de Kruger para Transverse Mercator
_a=A/(1+N)*(1+N**2/4+N**4/64)
_al=[N/2-2*N**2/3+5*N**3/16, 13*N**2/48-3*N**3/5, 61*N**3/240]
_be=[N/2-2*N**2/3+37*N**3/96, N**2/48+N**3/15, 17*N**3/480]
def tm_forward(lon,lat,cm=-81.0,k0=0.9996,fe=500000.0,fn=10000000.0):
    lam=np.radians(lon-cm); phi=np.radians(lat)
    e=np.sqrt(E2)
    t=np.sinh(np.arctanh(np.sin(phi))-e*np.arctanh(e*np.sin(phi)))
    xi_=np.arctan2(t,np.cos(lam)); eta_=np.arctanh(np.sin(lam)/np.sqrt(1+t**2))
    xi=xi_+sum(al*np.sin(2*(j+1)*xi_)*np.cosh(2*(j+1)*eta_) for j,al in enumerate(_al))
    eta=eta_+sum(al*np.cos(2*(j+1)*xi_)*np.sinh(2*(j+1)*eta_) for j,al in enumerate(_al))
    return fe+k0*_a*eta, fn+k0*_a*xi
def tm_inverse(x,y,cm=-81.0,k0=0.9996,fe=500000.0,fn=10000000.0):
    xi=(y-fn)/(k0*_a); eta=(x-fe)/(k0*_a)
    xi_=xi-sum(b*np.sin(2*(j+1)*xi)*np.cosh(2*(j+1)*eta) for j,b in enumerate(_be))
    eta_=eta-sum(b*np.cos(2*(j+1)*xi)*np.sinh(2*(j+1)*eta) for j,b in enumerate(_be))
    chi=np.arcsin(np.sin(xi_)/np.cosh(eta_)); e=np.sqrt(E2)
    phi=chi.copy()
    for _ in range(8):
        phi=2*np.arctan(np.exp(np.arctanh(np.sin(chi))+e*np.arctanh(e*np.sin(phi))))-np.pi/2
    lam=np.arctan2(np.sinh(eta_),np.cos(xi_))
    return np.degrees(lam)+cm, np.degrees(phi)
# --- proyecciones destino: funciones (lon,lat)->(x,y) ---
def geographic(lon,lat): return np.asarray(lon,float),np.asarray(lat,float)          # EPSG:4326 (plate carree)
def web_mercator(lon,lat):                                                            # EPSG:3857
    R=A; return R*np.radians(lon), R*np.log(np.tan(np.pi/4+np.radians(lat)/2))
def utm17s(lon,lat): return tm_forward(lon,lat,-81.0,0.9996,500000.0,10000000.0)      # EPSG:32717
def laea_sph(lon,lat,lon0=-78.5,lat0=-1.5):                                           # LAEA esferico (solo para Tissot comparable)
    R=6371007.2; l=np.radians(lon-lon0); p=np.radians(lat); p0=np.radians(lat0)
    k=np.sqrt(2/(1+np.sin(p0)*np.sin(p)+np.cos(p0)*np.cos(p)*np.cos(l)))
    return R*k*np.cos(p)*np.sin(l), R*k*(np.cos(p0)*np.sin(p)-np.sin(p0)*np.cos(p)*np.cos(l))
def _qf(phi):
    e=np.sqrt(E2); s=np.sin(phi)
    return (1-E2)*(s/(1-E2*s*s)-(1/(2*e))*np.log((1-e*s)/(1+e*s)))
def laea(lon,lat,lon0=-78.5,lat0=-1.5):                                               # LAEA elipsoidal GRS80 (= +proj=laea +ellps=GRS80)
    lon=np.asarray(lon,float); lat=np.asarray(lat,float)
    p=np.radians(lat); p0=np.radians(lat0); l=np.radians(lon-lon0)
    qp=_qf(np.pi/2); q=_qf(p); q0=_qf(p0)
    b=np.arcsin(q/qp); b0=np.arcsin(q0/qp); Rq=A*np.sqrt(qp/2)
    D=A*np.cos(p0)/np.sqrt(1-E2*np.sin(p0)**2)/(Rq*np.cos(b0))
    B=Rq*np.sqrt(2/(1+np.sin(b0)*np.sin(b)+np.cos(b0)*np.cos(b)*np.cos(l)))
    return B*D*np.cos(b)*np.sin(l), (B/D)*(np.cos(b0)*np.sin(b)-np.sin(b0)*np.cos(b)*np.cos(l))
PROJ={'EPSG:4326 Geografica (WGS84)':geographic,'EPSG:3857 Web Mercator':web_mercator,
      'EPSG:32717 UTM 17S':utm17s,'LAEA area equivalente (-78.5,-1.5)':laea}
def tissot(f,lon,lat,h=1e-4):
    """Factores de escala areal y de deformacion angular (omega) por diferencias finitas, sobre esfera de radio R."""
    R=6371007.2; lon=np.asarray(lon,float); lat=np.asarray(lat,float)
    x1,y1=f(lon+h,lat); x0,y0=f(lon-h,lat); x2,y2=f(lon,lat+h); x3,y3=f(lon,lat-h)
    dxl=(x1-x0)/(2*np.radians(h)); dyl=(y1-y0)/(2*np.radians(h)); dxp=(x2-x3)/(2*np.radians(h)); dyp=(y2-y3)/(2*np.radians(h))
    cl=np.cos(np.radians(lat))
    J=np.stack([[dxl/(R*cl),dxp/R],[dyl/(R*cl),dyp/R]])
    a=np.empty(lon.shape);b=np.empty(lon.shape)
    for idx in np.ndindex(lon.shape):
        s=np.linalg.svd(J[(slice(None),slice(None))+idx],compute_uv=False); a[idx],b[idx]=s[0],s[1]
    return a*b, 2*np.degrees(np.arcsin((a-b)/(a+b)))   # k_area, omega

# --- variantes esfericas solo para medir distorsion (Tissot) de forma comparable ---
def _geo_m(lon,lat): R=6371007.2; return R*np.radians(lon),R*np.radians(lat)
def _utm_sph(lon,lat,cm=-81.0,k0=0.9996):
    R=6371007.2; dl=np.radians(lon-cm); p=np.radians(lat); B=np.cos(p)*np.sin(dl)
    return k0*R*np.arctanh(B), k0*R*np.arctan2(np.tan(p),np.cos(dl))
TISSOT_PROJ={'EPSG:4326 Geografica':_geo_m,'EPSG:3857 Web Mercator':web_mercator,'EPSG:32717 UTM 17S':_utm_sph,'LAEA area equivalente':laea_sph}

# --- distorsion sobre el elipsoide GRS80 (equivalente a Proj.get_factors de PROJ) ---
def tissot_ell(f,lon,lat,h=1e-4):
    lon=np.asarray(lon,float); lat=np.asarray(lat,float); p=np.radians(lat); s2=np.sin(p)**2
    M=A*(1-E2)/(1-E2*s2)**1.5; Nn=A/np.sqrt(1-E2*s2); r=np.radians(h)
    x1,y1=f(lon+h,lat); x0,y0=f(lon-h,lat); x2,y2=f(lon,lat+h); x3,y3=f(lon,lat-h)
    ka=np.empty(lon.shape); om=np.empty(lon.shape)
    for idx in np.ndindex(lon.shape):
        J=np.array([[(x1[idx]-x0[idx])/(2*r)/(Nn[idx]*np.cos(p[idx])),(x2[idx]-x3[idx])/(2*r)/M[idx]],
                    [(y1[idx]-y0[idx])/(2*r)/(Nn[idx]*np.cos(p[idx])),(y2[idx]-y3[idx])/(2*r)/M[idx]]])
        sv=np.linalg.svd(J,compute_uv=False); ka[idx]=sv[0]*sv[1]; om[idx]=2*np.degrees(np.arcsin((sv[0]-sv[1])/(sv[0]+sv[1])))
    return ka,om
def distorsion_tabla(lon,lat):
    """k_area y omega por proyeccion con el mismo criterio que el notebook (PROJ, elipsoide GRS80)."""
    lon=np.asarray(lon,float); lat=np.asarray(lat,float); c=np.cos(np.radians(lat))
    a=1/c; om_geo=2*np.degrees(np.arcsin((a-1)/(a+1)))
    return {'EPSG:4326 Geografica':(a,om_geo),
            'EPSG:3857 Web Mercator':(1/c**2,np.zeros_like(lat)),
            'EPSG:32717 UTM 17S':tissot_ell(utm17s,lon,lat),
            'LAEA area equivalente':tissot_ell(laea,lon,lat)}

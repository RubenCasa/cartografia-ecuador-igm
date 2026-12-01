"""Replica en numpy/matplotlib del analisis del notebook (verificacion de las figuras del informe).
Uso: python verificacion/generar_figuras.py  (desde la raiz del repositorio)."""
import sys, json, os, zipfile, tempfile
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.collections import LineCollection, PolyCollection
from scipy.spatial import cKDTree
from geoproj import *; from shp import *
Z=os.environ.get('DATOS','datos'); O=os.environ.get('SALIDA','figuras'); os.makedirs(O,exist_ok=True)
D=tempfile.mkdtemp()
for _z in ['poblado_p','via_ruta_l','isla_a','limite_administrativo_l','aeropuerto_p']:
    zipfile.ZipFile(f'{Z}/{_z}_2024.zip').extractall(f'{D}/{_z}')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.titleweight':'bold'})
PROV={'01':'Azuay','02':'Bolívar','03':'Cañar','04':'Carchi','05':'Cotopaxi','06':'Chimborazo','07':'El Oro','08':'Esmeraldas','09':'Guayas','10':'Imbabura','11':'Loja','12':'Los Ríos','13':'Manabí','14':'Morona Santiago','15':'Napo','16':'Pastaza','17':'Pichincha','18':'Tungurahua','19':'Zamora Chinchipe','20':'Galápagos','21':'Sucumbíos','22':'Orellana','23':'Santo Domingo','24':'Santa Elena'}
def load(z):
    b=f'{D}/{z}/{z}_2024'; return read_dbf(b+'.dbf')[1], read_shp(b+'.shp')[1]
def ll(arr): return np.column_stack(tm_inverse(arr[:,0],arr[:,1]))   # SIRGAS-Ecuador TM -> lon/lat
# ---------- carga ----------
rp,gp=load('poblado_p'); pts=ll(np.vstack([g[1] for g in gp]))
prov=np.array([r['nute'][3:5] for r in rp]); cat=np.array([r['adu_desc'][0] for r in rp])
names=np.array([r['nam'] for r in rp])
_,gv=load('via_ruta_l'); roads=[ll(p) for g in gv for p in g[1]]
_,gi=load('isla_a'); isl=[ll(p) for g in gi for p in g[1]]
_,gb=load('limite_administrativo_l'); border=[ll(p) for g in gb for p in g[1]]
ra,ga=load('aeropuerto_p'); air=ll(np.vstack([g[1] for g in ga]))
# capitales provinciales (23 en el IGM) + Quito (anadida manualmente: no figura en poblado_p)
cap={}
for i,r in enumerate(rp):
    if cat[i]=='2': cap[prov[i]]=(r['nam'].title(),pts[i,0],pts[i,1])
cap['17']=('Quito',-78.5249,-0.2201)
codes=sorted(cap); cl=np.array([[cap[c][1],cap[c][2]] for c in codes]); cn=[cap[c][0] for c in codes]
res={'n_poblados':len(rp),'n_vias':len(roads),'n_islas':len(isl),'n_aeropuertos':len(air)}
# ---------- util de dibujo ----------
def proj_lines(f,lines): return [np.column_stack(f(l[:,0],l[:,1])) for l in lines]
def graticule(ax,f,lons=np.arange(-92,-74,2),lats=np.arange(-6,3,2),unit=1.0):
    for lo in lons:
        la=np.linspace(lats.min(),lats.max(),40); x,y=f(np.full_like(la,lo),la); ax.plot(x*unit,y*unit,color='#c9c9c9',lw=.4,zorder=0)
    for la in lats:
        lo=np.linspace(lons.min(),lons.max(),60); x,y=f(lo,np.full_like(lo,la)); ax.plot(x*unit,y*unit,color='#c9c9c9',lw=.4,zorder=0)
def base(ax,f,unit=1.0,rcol='#9aa5b1',rlw=.25,lab=True):
    for p in isl:
        if p[:,0].mean()>-82:
            x,y=f(p[:,0],p[:,1]); ax.fill(x*unit,y*unit,fc='#d8d2c4',ec='#8c8575',lw=.2,zorder=1)
    ax.add_collection(LineCollection([l*unit for l in proj_lines(f,[r_ for r_ in roads if r_[:,0].mean()>-82])],colors=rcol,linewidths=rlw,zorder=2))
    for b in border:
        x,y=f(b[:,0],b[:,1]); ax.plot(x*unit,y*unit,color='#444',lw=.8,ls='--',zorder=3)
    ax.set_aspect('equal'); ax.tick_params(labelsize=6)
# ---------- FIG 1: comparacion de proyecciones ----------
fig,axs=plt.subplots(2,2,figsize=(10,8.4))
for ax,(n,f) in zip(axs.ravel(),PROJ.items()):
    km=1.0 if 'EPSG:4326' in n else 1e-3
    graticule(ax,f,lons=np.arange(-82,-74,2),lats=np.arange(-6,3,2),unit=km); base(ax,f,unit=km)
    m_=pts[:,0]>-82; x,y=f(pts[m_,0],pts[m_,1]); ax.scatter(x*km,y*km,s=1.2,c='#c0392b',zorder=4,lw=0)
    ax.set_title(n); ax.set_xlabel('grados' if km==1 else 'km (E)',fontsize=7); ax.set_ylabel('grados' if km==1 else 'km (N)',fontsize=7)
    xx=np.concatenate([np.ravel(f(p[:,0],p[:,1])[0]) for p in roads if p[:,0].mean()>-82])*km; yy=np.concatenate([np.ravel(f(p[:,0],p[:,1])[1]) for p in roads if p[:,0].mean()>-82])*km
    ax.set_xlim(xx.min()-(np.ptp(xx))*.03,xx.max()+np.ptp(xx)*.03); ax.set_ylim(yy.min()-np.ptp(yy)*.05,yy.max()+np.ptp(yy)*.05)
    # tamano relativo de la extension: razon ancho/alto
    res.setdefault('extension',{})[n]=[round(float(np.ptp(xx)),1),round(float(np.ptp(yy)),1)]
fig.suptitle('Ecuador continental en cuatro sistemas de coordenadas — Base IGM 1:1\'000.000',fontweight='bold',y=.995)
fig.tight_layout(rect=(0,0,1,.97)); fig.savefig(f'{O}/fig1_proyecciones.png',dpi=170); plt.close(fig)
# ---------- FIG 2: Tissot + tabla de distorsion ----------
ref={'Quito':(-78.5249,-0.2201),'Tulcán':(-77.72,0.81),'Loja':(-79.20,-3.99),'Guayaquil':(-79.89,-2.19),'Pto. Baquerizo M. (Galápagos)':(-89.61,-0.90)}
_d=distorsion_tabla([v[0] for v in ref.values()],[v[1] for v in ref.values()])
tab={n:{k:[round(float(ka[i]),4),round(float(om[i]),3)] for i,k in enumerate(ref)} for n,(ka,om) in _d.items()}
res['tissot']=tab
fig,axs=plt.subplots(2,2,figsize=(10,6.4))
glon=np.arange(-90.5,-75,3.0); glat=np.arange(-4.5,1.6,1.5); th=np.linspace(0,2*np.pi,60)
for ax,(n,f) in zip(axs.ravel(),TISSOT_PROJ.items()):
    km=1e-3
    graticule(ax,f,unit=km); 
    for b in border: x,y=f(b[:,0],b[:,1]); ax.plot(x*km,y*km,color='#444',lw=.7,ls='--')
    for lo in glon:
        for la in glat:
            if lo<-85 and abs(la)>1.1: continue
            r=0.45; x,y=f(lo+r*np.cos(th)/np.cos(np.radians(la)),la+r*np.sin(th)); ax.fill(x*km,y*km,fc='#2a6f97',alpha=.55,ec='#134b6b',lw=.4)
    ax.set_title(n); ax.set_aspect('equal'); ax.tick_params(labelsize=6)
fig.suptitle('Indicatrices de Tissot (círculos de 0,45° de radio angular): la deformación de forma y área',fontweight='bold')
fig.tight_layout(); fig.savefig(f'{O}/fig2_tissot.png',dpi=170); plt.close(fig)
# ---------- datos derivados en LAEA ----------
cx,cy=np.array(laea(cl[:,0],cl[:,1]))/1e3
px,py=np.array(laea(pts[:,0],pts[:,1]))/1e3
# densificar vias (cada ~1 km) y medir longitud
dens=[];wts=[];seglen=0.0
for l in roads:
    x,y=laea(l[:,0],l[:,1]); xy=np.column_stack([x,y])/1e3
    for a,b in zip(xy[:-1],xy[1:]):
        d=np.hypot(*(b-a)); n=max(1,int(np.ceil(d/0.25))); t=(np.arange(n)+.5)/n
        dens.append(np.column_stack([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])])); wts.append(np.full(n,d/n)); seglen+=d
dens=np.vstack(dens); wts=np.concatenate(wts); res['km_red_vial']=round(float(seglen),0)
# ---------- FIG 3: coropletico (malla 25 km, area equivalente) ----------
allx=np.concatenate([np.ravel(laea(l[:,0],l[:,1])[0]) for l in roads])/1e3; ally=np.concatenate([np.ravel(laea(l[:,0],l[:,1])[1]) for l in roads])/1e3
cs=25.0; x0=np.floor(allx.min()/cs)*cs; y0=np.floor(ally.min()/cs)*cs
nx=int(np.ceil((dens[:,0].max()-x0)/cs))+1; ny=int(np.ceil((dens[:,1].max()-y0)/cs))+1
H,_,_=np.histogram2d(dens[:,0],dens[:,1],bins=[nx,ny],range=[[x0,x0+nx*cs],[y0,y0+ny*cs]],weights=wts)   # km de via por celda
dens_cell=H/ (cs*cs)*1000   # m de via por km2
Hm=np.where(H>0,H,np.nan)
fig,ax=plt.subplots(figsize=(8,8.4))
q=np.nanquantile(Hm,[0,.2,.4,.6,.8,1.0]); q=np.unique(np.round(q,1))
from matplotlib.colors import BoundaryNorm
norm=BoundaryNorm(q,plt.cm.YlOrRd.N)
XE=x0+np.arange(nx+1)*cs; YE=y0+np.arange(ny+1)*cs
def gal_inset(ax_,pos=(.60,.02,.38,.20)):
    ia=ax_.inset_axes(pos); ia.set_xlim(-1480,-1170); ia.set_ylim(-10,180); ia.set_aspect('equal'); ia.set_xticks([]); ia.set_yticks([]); ia.set_title('Galápagos (mismo CRS)',fontsize=6,pad=2); return ia
for a_ in (ax,):
    m=a_.pcolormesh(XE,YE,Hm.T,cmap='YlOrRd',norm=norm,zorder=1,edgecolors='none')
ia=gal_inset(ax); ia.pcolormesh(XE,YE,Hm.T,cmap='YlOrRd',norm=norm,zorder=1,edgecolors='none')
for p in isl:
    if p[:,0].mean()<-82:
        x,y=np.array(laea(p[:,0],p[:,1]))/1e3; ia.fill(x,y,fc='none',ec='#333',lw=.4,zorder=2)
for b_ in border: x,y=np.array(laea(b_[:,0],b_[:,1]))/1e3; ax.plot(x,y,color='#444',lw=.8,ls='--')
ax.scatter(cx,cy,s=9,c='k',zorder=5)
for i,nm in enumerate(cn):
    if codes[i]!='20': ax.annotate(nm,(cx[i],cy[i]),fontsize=5.5,xytext=(3,2),textcoords='offset points',zorder=6)
ax.set_xlim(-300,380); ax.set_ylim(-420,350)
ax.set_aspect('equal'); ax.set_title('Longitud de red vial por celda de 25 × 25 km (625 km²)\nProyección: Lambert acimutal de área equivalente',fontsize=9.5)
cb=fig.colorbar(m,ax=ax,shrink=.6,pad=.02,ticks=q); cb.ax.set_yticklabels([f'{v:.0f}' for v in q]); cb.set_label('km de vía por celda (cortes por cuantiles)')
ax.set_xlabel('km (E)'); ax.set_ylabel('km (N)'); fig.tight_layout(); fig.savefig(f'{O}/fig3_coropletico.png',dpi=170); plt.close(fig)
res['coropletico']={'celdas_con_via':int(np.isfinite(Hm).sum()),'max_km_celda':round(float(np.nanmax(Hm)),1),'cortes':[float(v) for v in q],'mediana_km_celda':round(float(np.nanmedian(Hm)),1)}
# ---------- provincias: conteos ----------
npob=np.array([(prov==c).sum() for c in codes]); nsede=np.array([((prov==c)&(cat=='6')).sum() for c in codes]); npar=np.array([((prov==c)&(cat=='4')).sum() for c in codes])
# km de via por provincia: via al asentamiento mas cercano (aprox. por falta de poligonos)
tree=cKDTree(np.column_stack([px,py])); _,nn=tree.query(dens); pv=prov[nn]; kmprov=np.array([wts[pv==c].sum() for c in codes])
res['provincias']={c:{'nombre':PROV[c],'capital':cap[c][0],'poblados':int(a),'cab_parroquiales':int(p),'sedes_mun':int(s),'km_via_aprox':round(float(k),0)} for c,a,p,s,k in zip(codes,npob,npar,nsede,kmprov)}
# ---------- FIG 4: simbolos graduados ----------
fig,ax=plt.subplots(figsize=(8,8.4))
ax.add_collection(LineCollection([np.column_stack(laea(l[:,0],l[:,1]))/1e3 for l in roads],colors='#c7cdd4',linewidths=.3,zorder=1))
ia=gal_inset(ax,(.60,.02,.38,.20))
for p in isl: 
    x,y=np.array(laea(p[:,0],p[:,1]))/1e3; ax.fill(x,y,fc='#d8d2c4',ec='#8c8575',lw=.2,zorder=1); ia.fill(x,y,fc='#d8d2c4',ec='#8c8575',lw=.2)
for b_ in border: x,y=np.array(laea(b_[:,0],b_[:,1]))/1e3; ax.plot(x,y,color='#444',lw=.8,ls='--')
SM=650.0; s_=npob/155*SM
ax.scatter(cx,cy,s=s_,fc='#2a6f97',alpha=.6,ec='#0b2f45',lw=.6,zorder=5)
gi_=codes.index('20'); ia.scatter(cx[gi_],cy[gi_],s=s_[gi_],fc='#2a6f97',alpha=.7,ec='#0b2f45',lw=.6); ia.annotate('San Cristóbal\n(8 poblados)',(cx[gi_],cy[gi_]),fontsize=5,xytext=(-38,-18),textcoords='offset points')
for i,c in enumerate(codes):
    if c!='20': ax.annotate(PROV[c],(cx[i],cy[i]),fontsize=5.5,ha='left',va='bottom',zorder=6,xytext=(np.sqrt(s_[i])/2+1,np.sqrt(s_[i])/2),textcoords='offset points')
for v in (10,50,150): ax.scatter([],[],s=v/155*SM,fc='#2a6f97',alpha=.6,ec='#0b2f45',label=f'{v}')
ax.legend(title='Poblados IGM por provincia\n(área ∝ cantidad)',loc='lower left',fontsize=7,title_fontsize=7,labelspacing=1.4,borderpad=1.1,frameon=True)
ax.set_xlim(-300,380); ax.set_ylim(-420,350); ax.set_aspect('equal')
ax.set_title('Símbolos graduados: poblados por provincia (símbolo en la capital provincial)\nProyección: Lambert acimutal de área equivalente',fontsize=9.5)
ax.set_xlabel('km (E)'); ax.set_ylabel('km (N)'); fig.tight_layout(); fig.savefig(f'{O}/fig4_simbolos.png',dpi=170); plt.close(fig)
# ---------- flujos: modelo gravitacional restringido en origen ----------
idx=[i for i,c in enumerate(codes) if c!='20']
fx,fy,fn_,fcode,fnp=cx[idx],cy[idx],[cn[i] for i in idx],[codes[i] for i in idx],npob[idx]
tc=cKDTree(dens); acc=np.array([wts[tc.query_ball_point([x,y],50.0)].sum() for x,y in zip(fx,fy)])   # km de via a <=50 km de cada capital
Dm=np.hypot(fx[:,None]-fx[None,:],fy[:,None]-fy[None,:]); Dm=np.maximum(Dm,20.0)
W=acc[None,:]*Dm**-2.0; np.fill_diagonal(W,0); T=fnp[:,None]*W/W.sum(1,keepdims=True)
res['flujos_modelo']={'total':round(float(T.sum()),1),'pares':int((T>0).sum())}
iu=[(i,j,T[i,j]) for i in range(len(fcode)) for j in range(len(fcode)) if i!=j]
vals=np.array([t for _,_,t in iu]); thr=np.quantile(vals,.90)
keep=[(i,j,t) for i,j,t in iu if t>=thr]
# ademas: top-2 destinos de cada origen
for i in range(len(fcode)):
    for j in np.argsort(-T[i])[:2]:
        if (i,j,T[i,j]) not in keep and i!=j: keep.append((i,int(j),T[i,j]))
res['flujos_filtrados']={'pares_total':len(iu),'pares_mostrados':len(keep),'umbral_p90':round(float(thr),3),'pct_flujo_retenido':round(float(sum(t for *_,t in keep)/vals.sum()*100),1)}
def arrow(ax,a,b,w,col,rad=.18,alpha=.8,head=7):
    ax.add_patch(FancyArrowPatch(a,b,connectionstyle=f'arc3,rad={rad}',arrowstyle=f'-|>,head_length={head*.9},head_width={head*.35}',lw=w,color=col,alpha=alpha,zorder=4,shrinkA=4,shrinkB=6))
fig,axs=plt.subplots(1,2,figsize=(13,7))
for ax in axs:
    ax.add_collection(LineCollection([np.column_stack(laea(l[:,0],l[:,1]))/1e3 for l in roads],colors='#e1e5e9',linewidths=.3,zorder=1))
    for p in isl: x,y=np.array(laea(p[:,0],p[:,1]))/1e3; ax.fill(x,y,fc='#ece8dd',ec='#b8b2a2',lw=.2,zorder=1)
    ax.set_aspect('equal'); ax.set_xlim(-280,400); ax.set_ylim(-420,300); ax.set_xticks([]); ax.set_yticks([])
ax=axs[0]
for i,j,t in iu: arrow(ax,(fx[i],fy[i]),(fx[j],fy[j]),.3,'#555',alpha=.35,head=3)
ax.scatter(fx,fy,s=12,c='k',zorder=5); ax.set_title(f'A. Sin control de clutter: {len(iu)} pares O-D (flujos completos)')
ax=axs[1]; mx=max(t for *_,t in keep); cmap=plt.cm.viridis
for i,j,t in sorted(keep,key=lambda z:z[2]):
    arrow(ax,(fx[i],fy[i]),(fx[j],fy[j]),.6+4.5*np.sqrt(t/mx),cmap(.15+.8*t/mx),rad=.2,head=6+6*t/mx,alpha=.85)
ax.scatter(fx,fy,s=fnp/fnp.max()*220+8,fc='white',ec='k',lw=.8,zorder=6)
for i,c in enumerate(fcode): ax.annotate(fn_[i],(fx[i],fy[i]),fontsize=6,xytext=(4,4),textcoords='offset points',zorder=7)
ax.set_title(f'B. Filtrado (P90 + top-2 por origen): {len(keep)} flujos, grosor ∝ magnitud')
for v in (.1,.3,.6,1.0):
    ax.plot([],[],lw=.6+4.5*np.sqrt(v),color=cmap(.15+.8*v),label=f'{v*mx:.1f}')
ax.legend(title='Flujo potencial (índice)',loc='lower left',fontsize=7,title_fontsize=7,labelspacing=1.2)
fig.suptitle('Flujos potenciales entre capitales provinciales continentales (modelo gravitacional restringido en origen, datos IGM)',fontweight='bold')
fig.tight_layout(rect=(0,0,1,.96)); fig.savefig(f'{O}/fig5_flujos.png',dpi=170); plt.close(fig)

# ---------- INNOVACION 1: edge bundling dirigido (FDEB) ----------
from bundling import fdeb
ed=np.array([[fx[i],fy[i],fx[j],fy[j]] for i,j,t in flujos_ord]) if False else None
med_=np.quantile([t for *_,t in iu],.5); keepset={(i,j) for i,j,t in keep}
fl=sorted([z for z in iu if z[2]>=med_],key=lambda z:z[2])   # bundling sobre los flujos >= mediana (253 de 506)
strong=np.array([(i,j) in keepset for i,j,t in fl])
ed=np.array([[fx[i],fy[i],fx[j],fy[j]] for i,j,t in fl]); mag=np.array([t for *_,t in fl])
import bundling as _b; _b.EPS=float(os.environ.get('FDEB_EPS','6')); _b.MAXD=float(os.environ.get('FDEB_MAXD','6'))
BP=fdeb(ed,S0=float(os.environ.get('FDEB_S0','6.0')),K=float(os.environ.get('FDEB_K','0.1')),cycles=int(os.environ.get('FDEB_CYC','6')),thr=float(os.environ.get('FDEB_THR','0.3')))
def tinta(polys,cell=6.0):
    occ=set()
    for p in polys:
        for a_,b_ in zip(p[:-1],p[1:]):
            n=max(2,int(np.hypot(*(b_-a_))/(cell/2))+1)
            for t_ in np.linspace(0,1,n): occ.add((int((a_[0]+t_*(b_[0]-a_[0]))//cell),int((a_[1]+t_*(b_[1]-a_[1]))//cell)))
    return len(occ)
straight=[np.array([[e[0],e[1]],[e[2],e[3]]]) for e in ed]
t_s=tinta(straight); t_b=tinta(list(BP))
res['bundling']={'celdas_tinta_rectas':t_s,'celdas_tinta_fdeb':t_b,'reduccion_pct':round((1-t_b/t_s)*100,1),'aristas':len(ed),'aristas_con_flecha':int(strong.sum()),'longitud_media_rectas_km':round(float(np.mean(np.linalg.norm(ed[:,2:]-ed[:,:2],axis=1))),1),
 'longitud_media_fdeb_km':round(float(np.mean([np.sum(np.linalg.norm(np.diff(p,axis=0),axis=1)) for p in BP])),1)}
fig,axs=plt.subplots(1,2,figsize=(13,7))
for ax in axs:
    ax.add_collection(LineCollection([np.column_stack(laea(l[:,0],l[:,1]))/1e3 for l in roads],colors='#e1e5e9',linewidths=.3,zorder=1))
    for p in isl: x,y=np.array(laea(p[:,0],p[:,1]))/1e3; ax.fill(x,y,fc='#ece8dd',ec='#b8b2a2',lw=.2,zorder=1)
    ax.set_aspect('equal'); ax.set_xlim(-280,400); ax.set_ylim(-420,300); ax.set_xticks([]); ax.set_yticks([])
cm_=plt.cm.viridis
def punta(ax,p,w,col):
    k=max(3,len(p)//10)                                   # la flecha se coloca antes del circulo del nodo destino
    ax.add_patch(FancyArrowPatch(tuple(p[-k-3]),tuple(p[-k]),arrowstyle=f'-|>,head_length={6+7*w},head_width={2.6+3.4*w}',lw=0,color=col,alpha=.95,zorder=6,shrinkA=0,shrinkB=0))
for ax,polys,tt in ((axs[0],straight,f'A. Rectas: {len(ed)} flujos ≥ mediana ({t_s} celdas de 6 km ocupadas)'),(axs[1],list(BP),f'B. Bundling FDEB dirigido ({t_b} celdas ocupadas; {res["bundling"]["reduccion_pct"]:.0f} % menos tinta)')):
    for p,m_,st_ in zip(polys,mag,strong):
        w=np.sqrt(m_/mag.max()); col=cm_(.15+.8*w**2)
        ax.plot(p[:,0],p[:,1],color=col,lw=.4+4.5*w,alpha=.7 if st_ else .35,solid_capstyle='round',zorder=4 if st_ else 3)
        if st_:
            if len(p)>2: punta(ax,p,w,col)
            else: ax.add_patch(FancyArrowPatch(tuple(p[0]+(p[1]-p[0])*.72),tuple(p[0]+(p[1]-p[0])*.85),arrowstyle=f'-|>,head_length={6+7*w},head_width={2.6+3.4*w}',lw=0,color=col,zorder=6,shrinkA=0,shrinkB=0))
    ax.scatter(fx,fy,s=fnp/fnp.max()*220+8,fc='white',ec='k',lw=.8,zorder=7)
    ax.set_title(tt,fontsize=10,fontweight='bold')
for i_,c_ in enumerate(fcode): axs[1].annotate(fn_[i_],(fx[i_],fy[i_]),fontsize=6,xytext=(4,4),textcoords='offset points',zorder=8)
for v in (.1,.3,.6,1.0): axs[1].plot([],[],lw=.6+4.5*np.sqrt(v),color=cm_(.15+.8*v),label=f'{v*mag.max():.0f}')
axs[1].legend(title='Flujo potencial (índice)',loc='lower left',fontsize=7,title_fontsize=7,labelspacing=1.2)
fig.suptitle('Reducción de clutter con edge bundling (Holten y van Wijk, 2009): grosor ∝ √magnitud, flecha = sentido',fontweight='bold')
fig.tight_layout(rect=(0,0,1,.96)); fig.savefig(f'{O}/fig6_bundling.png',dpi=170); plt.close(fig)
# ---------- INNOVACION 2: sensibilidad al tamano de celda (MAUP) ----------
fig,axs=plt.subplots(1,3,figsize=(14,6.2)); maup=[]
for ax,csz in zip(axs,(10.0,25.0,50.0)):
    gx0=np.floor(allx.min()/csz)*csz; gy0=np.floor(ally.min()/csz)*csz
    gnx=int(np.ceil((dens[:,0].max()-gx0)/csz))+1; gny=int(np.ceil((dens[:,1].max()-gy0)/csz))+1
    Hh,_,_=np.histogram2d(dens[:,0],dens[:,1],bins=[gnx,gny],range=[[gx0,gx0+gnx*csz],[gy0,gy0+gny*csz]],weights=wts)
    dd=np.where(Hh>0,Hh/(csz*csz)*1000,np.nan)          # m de via por km2 (densidad, comparable entre tamanos)
    v=dd[np.isfinite(dd)]; qq=np.unique(np.round(np.quantile(v,[0,.2,.4,.6,.8,1]),0))
    maup.append({'celda_km':csz,'celdas_con_via':int(v.size),'dens_mediana_m_km2':round(float(np.median(v)),0),'dens_p90':round(float(np.quantile(v,.9)),0),'dens_max':round(float(v.max()),0),'cv':round(float(np.std(v)/np.mean(v)),2)})
    m_=ax.pcolormesh(gx0+np.arange(gnx+1)*csz,gy0+np.arange(gny+1)*csz,dd.T,cmap='YlOrRd',vmin=0,vmax=1000,zorder=1,edgecolors='none')
    for b_ in border: x,y=np.array(laea(b_[:,0],b_[:,1]))/1e3; ax.plot(x,y,color='#444',lw=.7,ls='--')
    ax.set_xlim(-300,380); ax.set_ylim(-420,350); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'Celdas de {csz:.0f} × {csz:.0f} km\n({v.size} celdas con vía)',fontsize=9.5)
cb=fig.colorbar(m_,ax=axs,shrink=.7,pad=.01,extend='max'); cb.set_label('Densidad vial (m de vía por km²)')
fig.canvas.draw(); _top=max(x.get_position().y1 for x in axs)
fig.suptitle('Sensibilidad al problema de la unidad de área modificable (MAUP)\nmisma variable, tres tamaños de malla',fontweight='bold',y=_top+.16)
fig.savefig(f'{O}/fig7_maup.png',dpi=170,bbox_inches='tight'); plt.close(fig); res['maup']=maup
# ---------- INNOVACION 3: sensibilidad del exponente de friccion ----------
from scipy.stats import spearmanr
def modelo(beta):
    Wb=acc[None,:]*Dm**-beta; np.fill_diagonal(Wb,0); return fnp[:,None]*Wb/Wb.sum(1,keepdims=True)
base_=modelo(2.0); sens=[]
for b_ in (1.0,1.5,2.0,2.5,3.0):
    Tb=modelo(b_); vals_=np.array([Tb[i,j] for i in range(len(fcode)) for j in range(len(fcode)) if i!=j]); th_=np.quantile(vals_,.9)
    kb={(i,j) for i in range(len(fcode)) for j in range(len(fcode)) if i!=j and Tb[i,j]>=th_}
    for i in range(len(fcode)): kb|={(i,int(j)) for j in np.argsort(-Tb[i])[:2] if j!=i}
    ret=sum(Tb[i,j] for i,j in kb)/vals_.sum()*100
    bi=np.unravel_index(np.argmax(np.where(np.eye(len(fcode))==1,-1,Tb)),Tb.shape)
    rho=spearmanr(vals_,np.array([base_[i,j] for i in range(len(fcode)) for j in range(len(fcode)) if i!=j]))[0]
    dm_=np.mean([Dm[i,j] for i,j in kb])
    sens.append({'beta':b_,'flujos':len(kb),'retenido_pct':round(float(ret),1),'dist_media_km':round(float(dm_),0),'spearman_vs_b2':round(float(rho),3),'flujo_mayor':f'{fn_[bi[0]]} → {fn_[bi[1]]}'})
res['sens_beta']=sens

top=sorted(iu,key=lambda z:-z[2])[:8]; res['top_flujos']=[[fn_[i],fn_[j],round(float(t),2)] for i,j,t in top]
json.dump(res,open(f'{O}/resultados.json','w'),ensure_ascii=False,indent=1)
np.savetxt(f'{O}/matriz_od.csv',T,delimiter=',',fmt='%.4f',header=','.join(fn_),comments='')
print(json.dumps(res,ensure_ascii=False,indent=1)[:3500])

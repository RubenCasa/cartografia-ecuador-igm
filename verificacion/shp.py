import struct, numpy as np
def read_dbf(path):
    with open(path,'rb') as f: d=f.read()
    n=struct.unpack('<I',d[4:8])[0]; hl=struct.unpack('<H',d[8:10])[0]; rl=struct.unpack('<H',d[10:12])[0]
    fields=[];p=32
    while d[p]!=0x0D:
        name=d[p:p+11].split(b'\0')[0].decode(); t=chr(d[p+11]); ln=d[p+16]; fields.append((name,t,ln)); p+=32
    rows=[]
    for i in range(n):
        r=d[hl+i*rl:hl+(i+1)*rl]
        if r[0:1]==b'*': rows.append(None); continue
        o=1; rec={}
        for name,t,ln in fields:
            v=r[o:o+ln].decode('utf-8','replace').strip(); o+=ln
            if t in 'NF': 
                try: v=float(v) if v else None
                except: v=None
            rec[name]=v
        rows.append(rec)
    return fields,rows
def read_shp(path):
    with open(path,'rb') as f: d=f.read()
    st=struct.unpack('<i',d[32:36])[0]; p=100; geoms=[]
    while p<len(d):
        cl=struct.unpack('>i',d[p+4:p+8])[0]*2; c=d[p+8:p+8+cl]; p+=8+cl
        t=struct.unpack('<i',c[:4])[0]
        if t==0: geoms.append(None); continue
        if t in (1,11,21):
            x,y=struct.unpack('<2d',c[4:20]); geoms.append(('P',np.array([[x,y]])))
        elif t in (3,5,13,15,23,25):
            np_,nn=struct.unpack('<2i',c[36:44]); parts=struct.unpack('<%di'%np_,c[44:44+4*np_]); o=44+4*np_
            pts=np.frombuffer(c[o:o+16*nn],dtype='<f8').reshape(nn,2)
            parts=list(parts)+[nn]; geoms.append(('L' if t in(3,13,23) else 'A',[pts[parts[i]:parts[i+1]] for i in range(np_)]))
        elif t in (8,18,28):
            nn=struct.unpack('<i',c[36:40])[0]; pts=np.frombuffer(c[40:40+16*nn],dtype='<f8').reshape(nn,2); geoms.append(('P',pts))
        else: geoms.append(None)
    return st,geoms

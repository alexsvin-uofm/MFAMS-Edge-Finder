from thrift.protocol.TCompactProtocol import TCompactProtocol
from thrift.transport.TTransport import TMemoryBuffer
from thrift.Thrift import TType
import pathlib,struct

def val(p,t):
 if t==TType.STRUCT:
  p.readStructBegin(); o={}
  while True:
   _,t,i=p.readFieldBegin()
   if t==TType.STOP:break
   o[i]=val(p,t);p.readFieldEnd()
  p.readStructEnd();return o
 if t==TType.LIST or t==TType.SET:
  ty,n=p.readListBegin();o=[val(p,ty) for _ in range(n)];p.readListEnd();return o
 if t==TType.MAP:
  a,b,n=p.readMapBegin();o={val(p,a):val(p,b) for _ in range(n)};p.readMapEnd();return o
 return {TType.BOOL:p.readBool,TType.BYTE:p.readByte,TType.I16:p.readI16,TType.I32:p.readI32,TType.I64:p.readI64,TType.DOUBLE:p.readDouble,TType.STRING:p.readBinary}[t]()
def read_struct(data):
 b=TMemoryBuffer(data);p=TCompactProtocol(b); x=val(p,TType.STRUCT);return x,b.cstringio_buf.tell()
# Narrow read-only fallback for this flat, Snappy-compressed data. Prefer PyArrow.
import numpy as np, pandas as pd, ctypes, ctypes.util
lib=ctypes.CDLL(ctypes.util.find_library('snappy'))
lib.snappy_uncompress.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t)]
lib.snappy_uncompress.restype=ctypes.c_int

def decompress(data,n,codec):
 if codec==0:
  if len(data)!=n: raise ValueError('plain size')
  return data
 if codec!=1: raise ValueError(f'unsupported codec {codec}')
 out=ctypes.create_string_buffer(n); length=ctypes.c_size_t(n)
 if lib.snappy_uncompress(data,len(data),out,ctypes.byref(length)) or length.value!=n: raise ValueError('snappy error')
 return out.raw

def hybrid(data,width,n):
 out=np.empty(n,dtype=np.int64);i=j=0
 while j<n:
  h=0;shift=0
  while True:
   b=data[i];i+=1;h|=(b&127)<<shift;shift+=7
   if b<128:break
   if shift>63:raise ValueError('bad varint')
  if not h:raise ValueError('zero run')
  if h&1:
   count=(h>>1)*8; size=count*width//8; k=min(n-j,count)
   if width:
    if i+size>len(data):raise ValueError('short bitpack')
    bits=np.unpackbits(np.frombuffer(data[i:i+size],dtype=np.uint8),bitorder='little').reshape(-1,width)
    out[j:j+k]=bits[:k] @ (1<<np.arange(width,dtype=np.int64))
   else:out[j:j+k]=0
   i+=size;j+=k
  else:
   count=h>>1;size=(width+7)//8;k=min(n-j,count)
   if i+size>len(data):raise ValueError('short rle')
   out[j:j+k]=int.from_bytes(data[i:i+size],'little');i+=size;j+=k
 return out

def plain(data,typ,n):
 if typ in (1,2,4,5):
  dtype={1:'<i4',2:'<i8',4:'<f4',5:'<f8'}[typ]
  if len(data)!=n*np.dtype(dtype).itemsize:raise ValueError('plain length')
  return np.frombuffer(data,dtype=dtype,count=n)
 if typ==6:
  vals=[];i=0
  for _ in range(n):
   k=struct.unpack_from('<I',data,i)[0];i+=4
   vals.append(data[i:i+k].decode('utf-8'));i+=k
  if i!=len(data):raise ValueError('string length')
  return np.array(vals,dtype=object)
 if typ==0:
  return np.unpackbits(np.frombuffer(data,dtype=np.uint8),bitorder='little')[:n].astype(bool)
 raise ValueError(f'unsupported type {typ}')

def read_parquet(path,columns=None,**kwargs):
 if kwargs:raise ValueError('unsupported kwargs')
 data=pathlib.Path(path).read_bytes()
 if data[:4]!=b'PAR1' or data[-4:]!=b'PAR1':raise ValueError('magic')
 n=struct.unpack('<I',data[-8:-4])[0];meta,_=read_struct(data[-8-n:-8]);schema={s[4].decode():s for s in meta[2][1:]}
 if any(s.get(5,0) or s.get(3,0)>1 for s in schema.values()):raise ValueError('nested schema')
 names=list(schema) if columns is None else list(columns)
 if not set(names)<=schema.keys():raise ValueError('missing columns')
 acc={name:[] for name in names}
 for rg in meta[4]:
  for ch in rg[1]:
   cm=ch[3];name=cm[3][0].decode()
   if name not in acc:continue
   typ,codec=cm[1],cm[4];pos=cm.get(11,cm[9]);end=pos+cm[7]; dictionary=None; pages=[];count=0; nulls=0
   while pos<end:
    ph,sz=read_struct(data[pos:pos+4096]);pos+=sz;payload=data[pos:pos+ph[3]];pos+=ph[3]
    if ph[1] not in (0,2):raise ValueError(f'unsupported page {ph[1]}')
    raw=decompress(payload,ph[2],codec)
    if ph[1]==2:
     if ph[7][2]!=0:raise ValueError('dictionary encoding')
     dictionary=plain(raw,typ,ph[7][1]);continue
    h=ph[5];nr,enc=h[1],h[2];count+=nr
    if schema[name].get(3,0)==1:
     if h[3]!=3:raise ValueError('definition encoding')
     dl=struct.unpack_from('<I',raw)[0];valid=hybrid(raw[4:4+dl],1,nr).astype(bool);raw=raw[4+dl:]
    else:valid=np.ones(nr,dtype=bool)
    nn=int(valid.sum());nulls+=nr-nn
    if enc==0:vs=plain(raw,typ,nn)
    elif enc in (2,8):
     if dictionary is None:raise ValueError('missing dict')
     vs=dictionary[hybrid(raw[1:],raw[0],nn)] if nn else dictionary[:0]
    else:raise ValueError(f'unsupported encoding {enc}')
    if nn==nr:arr=vs
    else:
     arr=np.full(nr,np.nan,dtype=object if typ==6 else float);arr[valid]=vs
    pages.append(arr)
   if pos!=end or count!=rg[3] or count!=cm[5]:raise ValueError('page/row counts')
   arr=np.concatenate(pages) if pages else np.array([])
   stat=cm.get(12,{})
   if 3 in stat and stat[3]!=nulls:raise ValueError('null count')
   # Check physical extrema against footer metadata where supplied (not exact for truncated strings).
   if typ in (1,2,4,5) and count>nulls and 5 in stat and 6 in stat:
    lo=plain(stat[6],typ,1)[0];hi=plain(stat[5],typ,1)[0]
    if not (np.nanmin(arr)==lo and np.nanmax(arr)==hi):raise ValueError('footer extrema')
   acc[name].append(arr)
 out=pd.DataFrame({k:np.concatenate(v) if v else [] for k,v in acc.items()})
 if len(out)!=meta[3]:raise ValueError('footer row count')
 return out

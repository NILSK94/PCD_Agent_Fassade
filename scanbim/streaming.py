"""Bounded-memory import. Original files are read-only; normalized points stay on disk."""
from __future__ import annotations
import hashlib
import itertools
import json
import os
import shutil
import struct
from pathlib import Path
import numpy as np
from .cloud import PLY_TYPES,_columns

BATCH=131072
PREVIEW_POINTS=200000
MAX_FILE_BYTES=int(float(os.getenv("SCANBIM_MAX_FILE_GB","64"))*1024**3)
SUPPORTED={".ply",".pcd",".xyz",".txt",".las"}
SUPPORTED_TEXT="PLY, PCD, XYZ and LAS are supported here."
# LAS point formats 0-10: byte offset of the RGB triplet (None: no colour). x, y, z are int32 at bytes 0, 4, 8.
LAS_RGB={0:None,1:None,2:20,3:28,4:None,5:28,6:None,7:30,8:30,9:None,10:30}
LAS_MIN_RECORD={0:20,1:28,2:26,3:34,4:57,5:63,6:30,7:36,8:38,9:59,10:67}

def _probe_las(path,spec):
    """Uncompressed LAS 1.0-1.4. Points are read as fixed-size records; extra bytes are skipped."""
    with path.open("rb") as f: h=f.read(375)
    if len(h)<227 or h[:4]!=b"LASF": raise ValueError("Invalid LAS header.")
    major,minor=h[24],h[25]
    if major!=1 or minor>4: raise ValueError(f"LAS {major}.{minor} is not supported.")
    offset=struct.unpack_from("<I",h,96)[0];raw_fmt=h[104];record=struct.unpack_from("<H",h,105)[0]
    if raw_fmt&0x80: raise ValueError("Compressed LAS (LAZ) points: please decompress the file first.")
    fmt=raw_fmt&0x3f
    if fmt not in LAS_RGB: raise ValueError(f"LAS point format {fmt} is not supported.")
    if record<LAS_MIN_RECORD[fmt]: raise ValueError("LAS point record is shorter than its point format.")
    count=struct.unpack_from("<I",h,107)[0]
    if minor>=4 and len(h)>=255 and (wide:=struct.unpack_from("<Q",h,247)[0]): count=wide
    if count and offset+count*record>spec["size"]:
        # Cleaned/cut exports keep the original header count: use the complete records that are present and say so.
        spec["las_declared_count"]=count;count=max(0,(spec["size"]-offset)//record)
    scale=np.array(struct.unpack_from("<3d",h,131));shift=np.array(struct.unpack_from("<3d",h,155))
    if not np.all(np.isfinite(scale)) or np.any(scale==0) or not np.all(np.isfinite(shift)): raise ValueError("Invalid LAS scale/offset.")
    names,formats,offsets=["X","Y","Z"],["<i4"]*3,[0,4,8]
    if (rgb:=LAS_RGB[fmt]) is not None: names+=["red","green","blue"];formats+=["<u2"]*3;offsets+=[rgb,rgb+2,rgb+4]
    spec.update(offset=offset,count=count,format=f"las{major}.{minor}-pf{fmt}",names=["x","y","z"]+names[3:],
                dtype=np.dtype({"names":names,"formats":formats,"offsets":offsets,"itemsize":record}),
                las={"scale":scale,"shift":shift,"rgb_divisor":1.})
    if rgb is not None and count:
        # 16-bit RGB is the LAS norm, but some writers store 0-255 values: decide once for the whole file from a
        # strided sample, never per block (a dark block would otherwise be scaled differently).
        data=np.memmap(path,dtype=spec["dtype"],mode="r",offset=offset,shape=(min(count,(spec["size"]-offset)//record),))
        sample=data[::max(1,len(data)//200000)]
        peak=max(int(sample[k].max()) for k in ("red","green","blue")) if len(sample) else 0
        spec["las"]["rgb_divisor"]=257. if peak>255 else 1.
        del data
    return spec

def probe(path):
    path=Path(path)
    if not path.is_file(): raise ValueError("Point file not found.")
    if path.suffix.lower() not in SUPPORTED: raise ValueError(SUPPORTED_TEXT)
    size=path.stat().st_size
    if size>MAX_FILE_BYTES: raise ValueError("File exceeds SCANBIM_MAX_FILE_GB (default: 64 GiB).")
    spec={"path":path,"size":size,"offset":0,"count":None,"format":"ascii","names":None,"dtype":None}
    if path.suffix.lower() in (".xyz",".txt"): return spec
    if path.suffix.lower()==".las": return _check_spec(_probe_las(path,spec),size)
    with path.open("rb") as f:
        if path.suffix.lower()==".ply":
            if f.readline().strip()!=b"ply": raise ValueError("Invalid PLY header.")
            props=[];vertex=False
            for _ in range(4096):
                raw=f.readline(65537)
                if len(raw)>65536 or not raw: raise ValueError("Incomplete PLY header.")
                line=raw.decode("ascii").split()
                if not line: continue
                if line[0]=="format": spec["format"]=line[1]
                elif line[0]=="element":
                    if spec["count"] is None and line[1]!="vertex": raise ValueError("PLY: vertex must be the first element.")
                    vertex=line[1]=="vertex"
                    if vertex: spec["count"]=int(line[2])
                elif line[0]=="property" and vertex:
                    if line[1]=="list": raise ValueError("PLY vertex lists are not supported.")
                    props.append((line[2],PLY_TYPES[line[1]]))
                elif line[0]=="end_header": break
            else: raise ValueError("PLY header too long.")
            spec["names"]=[n for n,_ in props]
            if spec["format"] in ("binary_little_endian","binary_big_endian"):
                endian="<" if spec["format"]=="binary_little_endian" else ">"
                spec["dtype"]=np.dtype([(n,endian+t) for n,t in props])
            elif spec["format"]!="ascii": raise ValueError("Unknown PLY format.")
        else:
            header={}
            for _ in range(128):
                raw=f.readline(65537)
                if len(raw)>65536 or not raw: raise ValueError("Incomplete PCD header.")
                parts=raw.decode("ascii").split()
                if not parts or parts[0].startswith("#"): continue
                header[parts[0].upper()]=parts[1:]
                if parts[0].upper()=="DATA": break
            fields=header.get("FIELDS",header.get("FIELD",[]))
            counts=list(map(int,header.get("COUNT",["1"]*len(fields))))
            spec["count"]=int(header.get("POINTS",[str(int(header.get("WIDTH",[0])[0])*int(header.get("HEIGHT",[1])[0]))])[0])
            spec["format"]=header["DATA"][0]
            spec["names"]=[k if j==0 else f"{k}_{j}" for k,n in zip(fields,counts) for j in range(n)]
            if spec["format"]=="binary":
                types={"F":"f","I":"i","U":"u"}
                spec["dtype"]=np.dtype([(k,"<"+types[t]+s,(n,)) if n>1 else (k,"<"+types[t]+s)
                    for k,t,s,n in zip(fields,header["TYPE"],header["SIZE"],counts)])
                spec["names"]=fields
            elif spec["format"]!="ascii": raise ValueError("PCD binary_compressed: please save as binary or ASCII.")
        spec["offset"]=f.tell()
    return _check_spec(spec,size)

def _check_spec(spec,size):
    if spec["count"] is None or not 3<=spec["count"]<=2**40: raise ValueError("Invalid declared point count.")
    if not all(n in spec["names"] for n in ("x","y","z")): raise ValueError("x, y and z are missing in the file header.")
    if spec["dtype"] is not None and spec["offset"]+spec["count"]*spec["dtype"].itemsize>size:
        raise ValueError("Binary file is shorter than the declared point count.")
    return spec

def _hash_source(spec,progress,cancel):
    digest=hashlib.sha256();consumed=0;count=0;pending=b""
    count_rows=spec["count"] is None
    with spec["path"].open("rb") as f:
        while block:=f.read(4*1024*1024):
            if cancel(): raise InterruptedError("Import cancelled.")
            digest.update(block);consumed+=len(block)
            if count_rows:
                rows=(pending+block).split(b"\n");pending=rows.pop()
                if len(pending)>65536: raise ValueError("XYZ line is unusually long.")
                count+=sum(bool(row.strip()) and not row.lstrip().startswith(b"#") for row in rows)
            progress(.15*consumed/max(spec["size"],1),"Checking source" if not count_rows else "Counting XYZ points",bytes_read=consumed)
    if count_rows:
        count+=int(bool(pending.strip()) and not pending.lstrip().startswith(b"#"))
        spec["count"]=count
    if spec["count"]<3: raise ValueError("At least three points required.")
    return digest.hexdigest()

def _blocks(spec,batch_size):
    with spec["path"].open("rb") as f:
        f.seek(spec["offset"])
        if spec["dtype"] is not None:
            # fromfile reads only one bounded block, never the whole source.
            remaining=spec["count"]
            while remaining:
                n=min(batch_size,remaining);a=np.fromfile(f,dtype=spec["dtype"],count=n)
                if len(a)!=n: raise ValueError("Binary data was truncated during the import.")
                if "las" in spec:
                    las=spec["las"]
                    p=np.column_stack([a["X"],a["Y"],a["Z"]]).astype(np.float64)*las["scale"]+las["shift"]
                    c=np.column_stack([a["red"],a["green"],a["blue"]])/las["rgb_divisor"] if "red" in a.dtype.names else None
                    yield p,c
                else: yield _columns(a,spec["names"])
                remaining-=n
        else:
            rows=[];consumed=0
            for line in f:
                if len(line)>65536: raise ValueError("Data line too long.")
                if not line.strip() or line.lstrip().startswith(b"#"): continue
                rows.append(line);consumed+=1
                if len(rows)==batch_size or consumed==spec["count"]:
                    a=np.loadtxt(rows,ndmin=2);rows=[]
                    if spec["names"]: yield _columns(a,spec["names"])
                    else:
                        if a.shape[1]<3: raise ValueError("XYZ needs at least three columns.")
                        yield a[:,:3],a[:,3:6] if a.shape[1]>=6 else None
                if consumed==spec["count"]: break
            if rows:
                a=np.loadtxt(rows,ndmin=2)
                yield _columns(a,spec["names"]) if spec["names"] else (a[:,:3],a[:,3:6] if a.shape[1]>=6 else None)
            if consumed!=spec["count"]: raise ValueError("Point count does not match the file.")

def convert_to_cache(path,folder,unit="m",progress=None,cancel=None,batch_size=BATCH):
    progress=progress or (lambda *args,**kwargs:None);cancel=cancel or (lambda:False)
    if unit not in ("m","cm","mm"): raise ValueError("Unit must be m, cm or mm.")
    spec=probe(path);before=spec["path"].stat();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    digest=_hash_source(spec,progress,cancel);count=spec["count"]
    needed=count*27+64*1024*1024
    if shutil.disk_usage(folder).free<needed:
        raise ValueError(f"Not enough free cache storage. About {needed/1024**3:.1f} GiB are needed in addition to the source file.")
    progress(.15,"Creating disk cache",point_count=count,cache_bytes=count*27,source_bytes=spec["size"])
    positions=colors=None
    try:
        # Sequential file writes keep even mapped dirty pages out of the
        # importer working set. Only completed arrays are opened with mmap.
        positions=(folder/"points.npy").open("wb");colors=(folder/"colors.npy").open("wb")
        np.lib.format.write_array_header_2_0(positions,{"descr":"<f8","fortran_order":False,"shape":(count,3)})
        np.lib.format.write_array_header_2_0(colors,{"descr":"|u1","fortran_order":False,"shape":(count,3)})
        preview_ids=np.linspace(0,count-1,min(count,PREVIEW_POINTS),dtype=np.int64)
        preview_p=np.empty((len(preview_ids),3),float);preview_c=np.empty((len(preview_ids),3),np.uint8)
        chunks=[];offset=0;lo=np.full(3,np.inf);hi=-lo;scale={"m":1.,"cm":.01,"mm":.001}[unit];has_rgb=True
        for p,c in _blocks(spec,batch_size):
            if cancel(): raise InterruptedError("Import cancelled.")
            p=np.asarray(p,dtype=np.float64)*scale;n=len(p)
            if not np.isfinite(p).all(): raise ValueError("NaN/Inf in point coordinates; import rejected.")
            if np.max(np.abs(p))>1e9: raise ValueError("Coordinates outside the supported range.")
            if offset+n>count: raise ValueError("File contains more points than declared.")
            if c is None:
                has_rgb=False;c=np.tile(np.array([101,164,181],np.uint8),(n,1))
            else:
                c=np.asarray(c,float)
                if c.size and np.max(c)<=1:c=c*255
                c=np.nan_to_num(np.clip(c,0,255)).astype(np.uint8)
            positions.write(np.ascontiguousarray(p,dtype="<f8").tobytes())
            colors.write(np.ascontiguousarray(c,dtype=np.uint8).tobytes())
            low,high=p.min(axis=0),p.max(axis=0);lo=np.minimum(lo,low);hi=np.maximum(hi,high)
            chunks.append({"start":offset,"count":n,"min":low.tolist(),"max":high.tolist()})
            a,b=np.searchsorted(preview_ids,[offset,offset+n]);local=preview_ids[a:b]-offset
            preview_p[a:b]=p[local];preview_c[a:b]=c[local]
            offset+=n
            # The normalized file is never accumulated as Python lists/arrays.
            progress(.15+.80*offset/count,"Importing points block by block",points_read=offset,point_count=count)
        if offset!=count:raise ValueError("Point count does not match.")
        positions.flush();colors.flush()
    finally:
        for handle in (positions,colors):
            if handle is not None:handle.close()
    after=spec["path"].stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("The source file changed during the import. Please import it again.")
    np.savez(folder/"preview.npz",points=preview_p,colors=preview_c,source_indices=preview_ids)
    metadata={"schema":"disk-cloud-1","point_count":count,"source_bytes":spec["size"],"source_hash":digest,
        "bounds":{"min":lo.tolist(),"max":hi.tolist()},"input_unit":unit,"unit":"m",
        "format":spec["format"],"preview_count":len(preview_ids),"batch_points":batch_size,
        "cache_bytes":count*27,"chunks":chunks,**({"declared_point_count":spec["las_declared_count"],
        "warning":f"LAS header declares {spec['las_declared_count']:,} points; the file holds {count:,} complete records"}
        if "las_declared_count" in spec else {}),"color_source":"source_rgb" if has_rgb else "display_fallback"}
    (folder/"cloud.json").write_text(json.dumps(metadata),encoding="utf-8")
    progress(.98,"Finishing preview")
    return metadata

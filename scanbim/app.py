from __future__ import annotations
import asyncio
import copy
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI,File,UploadFile,Form,Request,HTTPException
from fastapi.responses import FileResponse,StreamingResponse,JSONResponse,Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from .agents import AgentRunner
from .guidance import add_guidance
from . import timelapse
from .cloud import read_cloud,demo_room,MAX_BYTES
from .experiments import docker_status
from .model import SceneStore
from .tools import ToolRegistry,CATALOG
from .imports import ImportManager
from .streaming import MAX_FILE_BYTES
from .reset import preview as reset_preview,reset_scene
from .ifc_export import bim_state, inspect_ifc
from .review import model_signature
from .geometry import triangle_distance
from . import plugins, external_harness
from .runtime_version import runtime_status, VERSION, PROTOCOL_REVISION
from .tool_contracts import native_parameters

ROOT=Path(__file__).resolve().parent.parent

class Action(BaseModel):
    tool:str
    arguments:dict=Field(default_factory=dict)

class StartAgent(BaseModel):
    max_steps:int|None=Field(default=None,ge=1,le=180)  # None: no step budget, the agent ends the run with finish

class HarnessAction(Action):
    run_id:str
    rationale:str=Field(default="External lab tool",max_length=600)
    session_id:str|None=Field(default=None,max_length=200)
    call_id:str|None=Field(default=None,max_length=200)

class HarnessStart(StartAgent):
    harness:str="codex"
    provider:str|None=Field(default=None,max_length=200)
    model:str|None=Field(default=None,max_length=200)
    model_source:Literal["configuration"]|None=None
    session_id:str|None=Field(default=None,max_length=200)
    context_window:int|None=None
    batch_id:str|None=Field(default=None,min_length=32,max_length=32)

class HarnessBatch(BaseModel):
    batch_id:str=Field(min_length=32,max_length=32)
    phase:Literal["status","waiting","resuming","end","report"]="status"
    retry_at:float|None=None
    summary:str|None=None
    report:dict|None=None

class ResearchUsage(BaseModel):
    run_id:str
    usage:dict|None=None
    provider:str|None=None
    model:str|None=None
    model_source:Literal["configuration","CLI event"]|None=None
    scope:Literal["assistant_message","cli_turn"]|None=None
    session_id:str|None=None
    turn:int|None=None
    step:int|None=None
    latency_ms:float|None=None
    ttft_ms:float|None=None
    images:int|None=None
    input_modalities:list|None=None
    attempts:int|None=None
    interrupted:bool|None=None
    status:str|None=None
    context_window:int|None=None
    time:float|None=None

class ResearchArm(BaseModel):
    config:dict=Field(default_factory=dict)

class ResearchPrepare(BaseModel):
    source_scene:str
    configs:list[dict]

class HarnessEnd(BaseModel):
    run_id:str
    summary:str=Field(default="External session ended.",max_length=2000)

class GuideAgent(BaseModel):
    text:str=Field(min_length=1,max_length=4000)

class LocalImport(BaseModel):
    path:str
    unit:str="m"

class UploadImport(BaseModel):
    name:str
    size:int=0
    unit:str="m"

class ResetRun(BaseModel):
    confirmed:bool=False
    expected_revision:int

def create_app(data_dir=None):
    store=SceneStore(data_dir or os.getenv("SCANBIM_DATA_DIR",ROOT/"data"))
    tools=ToolRegistry();agents=AgentRunner(tools)
    imports=ImportManager(store)
    def shutdown_imports():
        for job in list(imports.jobs.values()):job["cancel"].set()
        imports.executor.shutdown(wait=False,cancel_futures=True)
    @asynccontextmanager
    async def lifespan(app):
        try:yield
        finally:shutdown_imports()
    app=FastAPI(title="ScanBIM Studio V2",version=VERSION,lifespan=lifespan)
    app.state.imports=imports
    app.state.store=store;app.state.agents=agents;app.state.tools=tools

    @app.middleware("http")
    async def local_only(request,call_next):
        host=request.url.hostname
        if host not in ("localhost","127.0.0.1","::1"):
            return JSONResponse({"detail":"Local service: invalid host."},status_code=403)
        if request.method not in ("GET","HEAD","OPTIONS"):
            origin=request.headers.get("origin")
            if (origin and urlsplit(origin).netloc != request.headers.get("host")) or request.headers.get("x-scanbim-client")!="studio":
                return JSONResponse({"detail":"Write access only through the local Studio client."},status_code=403)
        response=await call_next(request)
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Referrer-Policy"]="no-referrer"
        if request.url.path in ("/", "/index.html", "/app.js", "/style.css"):
            response.headers["Cache-Control"]="no-store"
        return response

    def scene(sid):
        try: return store.get(sid)
        except ValueError as e: raise HTTPException(404,str(e))

    @app.exception_handler(ValueError)
    async def value_error(request,exc): return JSONResponse({"detail":str(exc)},status_code=400)

    @app.get("/api/config")
    def config():
        # OpenAI Codex (CLI, via the ScanBIM MCP server) is the only agent runtime; model and sign-in live in Codex.
        return {**runtime_status(),"harness_mode":"mcp","harness":{"name":"codex","url":None},
                "monitor_url":"http://127.0.0.1:8770","max_file_bytes":MAX_FILE_BYTES,"preview_limit":200000,
                "sandbox":docker_status(),"tools":CATALOG}

    @app.get("/api/scenes")
    def scenes():
        return [{"id":s.state["id"],"name":s.state["name"],"created_at":s.state["created_at"],"point_count":len(s.points)}
                for s in sorted(store.scenes.values(),key=lambda s:s.state["created_at"],reverse=True)]

    @app.post("/api/demo")
    def demo():
        p,c=demo_room();digest=hashlib.sha256(p.tobytes()).hexdigest()
        s=store.create(p,c,"Room 01 · reference scan",digest)
        s.state["observations"].append({"text":"Synthetic reference scene: 6 × 4.5 × 3 m, one door gap and one window gap, 3 mm noise. These target values are not passed to the measurement method.","actor":"fixture"})
        s.save();return s.public()

    @app.post("/api/upload")
    async def upload(file:UploadFile=File(...),unit:str=Form("m")):
        # Compatibility endpoint. The UI uses local file access or raw streamed
        # upload jobs, avoiding multipart spooling for multi-gigabyte files.
        job=imports.new(file.filename or "scan.xyz",unit)
        path=job["folder"]/("incoming"+Path(job["name"]).suffix)
        try:
            size=0
            with path.open("wb") as target:
                while block:=await file.read(1024*1024):
                    size+=len(block)
                    if size>MAX_FILE_BYTES:raise ValueError("File exceeds the configured limit.")
                    await asyncio.to_thread(target.write,block)
            await asyncio.to_thread(imports.run,job,path,True)
            if job["status"]!="completed":raise ValueError(job.get("error","Import failed."))
            return scene(job["scene_id"]).public()
        except Exception:
            imports.cleanup(job);raise

    @app.post("/api/imports/local")
    def import_local(options:LocalImport):return imports.local(options.path,options.unit)

    @app.post("/api/imports/picker")
    def pick_local_file():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root=tk.Tk();root.withdraw();root.attributes("-topmost",True)
            try:
                path=filedialog.askopenfilename(parent=root,title="Open a point cloud on this computer",
                    filetypes=[("Point clouds","*.ply *.pcd *.xyz *.txt"),("All files","*.*")])
            finally:root.destroy()
            return {"path":path or None}
        except Exception as error:
            raise ValueError("File picker not available. Please enter the file path directly.") from error

    @app.post("/api/imports")
    def new_upload(options:UploadImport):
        job=imports.new(options.name,options.unit,options.size)
        return imports.public(job["id"])

    @app.put("/api/imports/{jid}/source")
    async def upload_source(jid,request:Request):
        if jid not in imports.jobs:raise ValueError("Import not found.")
        job=imports.jobs[jid]
        if job["status"]!="waiting":raise ValueError("Upload has already started or was cancelled.")
        job["status"]="receiving";path=job["folder"]/("incoming"+Path(job["name"]).suffix)
        size=0
        try:
            with path.open("wb") as target:
                async for block in request.stream():
                    if job["cancel"].is_set():raise InterruptedError("Import cancelled.")
                    size+=len(block)
                    if size>MAX_FILE_BYTES:raise ValueError("File exceeds the configured limit.")
                    await asyncio.to_thread(target.write,block)
                    imports.update(job,0.,"Transferring file",bytes_received=size)
            if job["source_bytes"] and size!=job["source_bytes"]:raise ValueError("File was transferred incompletely.")
            job.update(status="queued",phase="Import waiting",source_bytes=size)
            imports.executor.submit(imports.run,job,path,True)
            return imports.public(jid)
        except Exception as error:
            job.update(status="cancelled" if job["cancel"].is_set() else "error",error=str(error),phase=str(error))
            imports.cleanup(job)
            raise ValueError(str(error)) from error

    @app.get("/api/imports/{jid}")
    def import_status(jid):return imports.public(jid)

    @app.post("/api/imports/{jid}/cancel")
    def cancel_import(jid):return imports.cancel(jid)

    @app.get("/api/harness/catalog")
    def harness_catalog():
        return {"tools":CATALOG,"instructions":external_harness.INSTRUCTIONS,"parameters":native_parameters(),
                "batch_quota_resume":True,**runtime_status()}

    @app.post("/api/scenes/{sid}/harness/start")
    def external_start(sid, options:HarnessStart):
        return external_harness.begin(scene(sid), options.max_steps,
            session={k:getattr(options,k,None) for k in ("provider","model","model_source","session_id","context_window")},
            harness=getattr(options,"harness","codex"), batch_id=getattr(options,"batch_id",None))

    @app.post("/api/scenes/{sid}/harness/batch")
    def external_batch(sid, options:HarnessBatch):
        return external_harness.batch_state(scene(sid),options.batch_id,options.phase,tools,
                                            options.retry_at,options.summary,options.report)

    @app.post("/api/scenes/{sid}/harness/action")
    def external_action(sid, options:HarnessAction):
        return external_harness.execute(scene(sid),options.run_id,options.tool,options.arguments,options.rationale,agents,
                                        {"harness_session_id":options.session_id,"harness_call_id":options.call_id})

    @app.post("/api/scenes/{sid}/research/llm")
    def research_llm(sid, options:ResearchUsage):
        from .research import hooks as research
        from .research.usage import normalize_dsh
        s=scene(sid)
        with s.lock:
            info=research.run_info(s)
            if not info or info["run_id"]!=options.run_id:
                return {"recorded":False,"reason":"no active tracked run with this run_id"}
            record=normalize_dsh(options.model_dump())
            if options.time:record["time"]=options.time
            return {"recorded":research.llm(s,record) is not None}

    @app.get("/api/scenes/{sid}/research")
    def research_status(sid):
        from .research import hooks as research
        from .research.tracker import armed_config
        s=scene(sid)
        return {"active_run":research.run_info(s),"armed":armed_config(s)}

    @app.post("/api/scenes/{sid}/research/arm")
    def research_arm(sid, options:ResearchArm):
        from .research.tracker import arm
        s=scene(sid)
        if s.state["agent"]["status"] in ("running","paused"):raise ValueError("Scene is running; arm before the next run.")
        return {"armed":arm(s,options.config)}

    @app.post("/api/research/prepare")
    def research_prepare(options:ResearchPrepare):
        from .research.config import normalize_config
        from .research.scenes import prepare_runs,prompt_for
        prepared=prepare_runs(store,scene(options.source_scene),[normalize_config(c) for c in options.configs])
        for item in prepared:item["prompt"]=prompt_for(item["scene_id"])
        return {"prepared":prepared}

    @app.post("/api/scenes/{sid}/harness/end")
    def external_end(sid, options:HarnessEnd):
        return external_harness.end(scene(sid),options.run_id,tools,options.summary)

    @app.get("/api/scenes/{sid}/plugins")
    def scene_plugins(sid, query:str="", limit:int=30):
        return plugins.list_plugins(scene(sid),query,limit)

    @app.get("/api/scenes/{sid}/plugins/{plugin_id}/{version}/download")
    def download_plugin(sid,plugin_id,version):
        payload=plugins.export_zip(scene(sid),plugin_id,version)
        return Response(payload,media_type="application/zip",headers={"Content-Disposition":f'attachment; filename="{plugin_id}-{version}.zip"'})

    @app.get("/api/scenes/{sid}")
    def get_scene(sid): return scene(sid).public()

    @app.get("/api/scenes/{sid}/reset-preview")
    def preview_reset(sid):return reset_preview(scene(sid))

    @app.post("/api/scenes/{sid}/reset")
    def reset(sid,options:ResetRun):return reset_scene(scene(sid),options.expected_revision,options.confirmed)

    @app.get("/api/scenes/{sid}/points")
    def get_points(sid):
        s=scene(sid);p,c,ids,total=s.sample(limit=200000)
        return {"points":np.round(p,6).ravel().tolist(),"colors":c.ravel().tolist(),
                "source_indices":ids.tolist(),"total":len(s.points),"displayed":len(ids)}

    @app.post("/api/scenes/{sid}/action")
    def action(sid,action:Action): return tools.call(scene(sid),action.tool,action.arguments,actor="human")


    @app.post("/api/scenes/{sid}/agent/guide")
    def guide(sid,options:GuideAgent):
        return add_guidance(scene(sid),options.text)

    @app.post("/api/scenes/{sid}/agent/{command}")
    def control(sid,command):
        s=scene(sid)
        if s.state["agent"]["status"] not in ("running","paused"):
            raise ValueError("No active agent run.")
        if command=="pause": s.pause.set();s.state["agent"]["status"]="paused"
        elif command=="resume": s.pause.clear();s.state["agent"]["status"]="running"
        elif command=="stop":
            s.stop.set();s.pause.clear()
            if s.state["agent"].get("harness") in external_harness.HARNESSES:
                s.state["agent"].update(status="stopped",message="External run stopped; the working state is retained.")
        else: raise ValueError("Unknown control command.")
        s.event("agent_control",{"command":command},{"status":s.state["agent"]["status"]},actor="human")
        return {"command":command,"status":s.state["agent"]["status"]}

    @app.get("/api/scenes/{sid}/events")
    def events(sid,after:int=0): return scene(sid).events[max(0,after):]

    @app.get("/api/scenes/{sid}/stream")
    async def stream(sid,request:Request):
        s=scene(sid)
        async def changes():
            revision=-1;activity_seq=-1;generation=-1
            while not await request.is_disconnected():
                activity=s.activity_snapshot()
                if s.state["revision"]!=revision or activity["seq"]!=activity_seq or s.state["generation"]!=generation:
                    revision=s.state["revision"]
                    activity_seq=activity["seq"];generation=s.state["generation"]
                    yield f"data: {json.dumps({'revision':revision,'activity':activity,'generation':generation})}\n\n"
                else: yield ": keepalive\n\n"
                await asyncio.sleep(.8)
        return StreamingResponse(changes(),media_type="text/event-stream",headers={"Cache-Control":"no-cache"})

    @app.get("/api/scenes/{sid}/artifacts/{filename}")
    def artifact(sid,filename,revision:int|None=None):
        s=scene(sid)
        if Path(filename).name!=filename or not (filename.startswith("view-") and filename.endswith(".png") or filename in ("reconstruction.ifc","bim.ifc")):
            raise HTTPException(404)
        path=s.folder/filename
        if filename.endswith(".ifc") and revision is not None:
            with s.lock:
                field="exported_bim_revision" if filename=="bim.ifc" else "exported_ifc_revision"
                if revision!=s.state.get(field) or not path.is_file():
                    raise HTTPException(409,"A new IFC state was generated. Restart the download.")
                return Response(path.read_bytes(),media_type="application/x-step",
                                headers={"Content-Disposition":f'attachment; filename="{filename}"'})
        if not path.is_file(): raise HTTPException(404)
        return FileResponse(path,filename=filename if filename.endswith(".ifc") else None)

    @app.get("/api/scenes/{sid}/journal")
    def journal(sid): return FileResponse(scene(sid).folder/"events.jsonl",filename=f"scanbim-{sid}-journal.jsonl")

    @app.get("/api/scenes/{sid}/recordings")
    def list_recordings(sid):
        return timelapse.recordings(scene(sid))

    @app.post("/api/scenes/{sid}/recordings/{run}/gif")
    def create_recording_gif(sid, run):
        timelapse.export_gif(timelapse.recording_path(scene(sid), run))
        return {"url": f"/api/scenes/{sid}/recordings/{run}/gif"}

    @app.get("/api/scenes/{sid}/recordings/{run}/gif")
    def download_recording_gif(sid, run):
        path = timelapse.recording_path(scene(sid), run) / "zeitraffer.gif"
        if path.is_symlink() or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/gif", filename=f"scanbim-{run}.gif",
                            headers={"Cache-Control":"no-store"})

    @app.get("/api/scenes/{sid}/model")
    def model(sid):
        s=scene(sid)
        return JSONResponse({"schema":"ScanBIM-parametric-0.1","source_hash":s.state["source_hash"],"elements":s.state["elements"]},
                            headers={"Content-Disposition":'attachment; filename="scanbim-model.json"'})

    @app.get("/api/scenes/{sid}/ifc-model")
    def ifc_model(sid,seq:int|None=None,bim:bool=False):
        s=scene(sid)
        with s.lock:
            past=None if seq is None else s.event_at(seq)
            if seq is not None and past is None:
                raise HTTPException(404,"IFC history state not found.")
            snapshot=s.state if seq is None else past["snapshot"]
            state={**{key:s.state[key] for key in ("id","name","source_hash")},
                   "elements":snapshot["elements"],"ifc":snapshot.get("ifc",{})}
            excluded=0
            if bim:
                count=len(state["elements"])
                state=bim_state(state)
                excluded=count-len(state["elements"])
            signature=model_signature([state,bim])
            revision=snapshot.get("model_revision")
            cached=s._ifc_preview
            if cached is not None and cached[0]==signature:
                return {**cached[1],"model_revision":revision,"excluded_surfaces":excluded}
            state=copy.deepcopy(state)
        _,report=inspect_ifc(state,meshes=True)
        with s.lock:
            s._ifc_preview=(signature,report)
        return {**report,"model_revision":revision,"excluded_surfaces":excluded}

    @app.get("/api/scenes/{sid}/ifc-evidence/{element_id}")
    def ifc_evidence(sid,element_id,seq:int|None=None):
        shape=ifc_model(sid,seq)["elements"].get(element_id)
        if shape is None:
            raise HTTPException(404,"IFC solid not found.")
        s=scene(sid)
        vertices=np.asarray(shape["vertices"],float)
        with s.lock:
            tolerance=(s.state.get("quality") or {}).get("tolerance_m",.03) if seq is None else .03
            bounds={"min":(vertices.min(axis=0)-tolerance).tolist(),
                    "max":(vertices.max(axis=0)+tolerance).tolist()}
            points,_,indices,total=s.sample(bounds,12000)
        if len(points):
            distance=triangle_distance(points,vertices,shape["faces"])
            matches=np.flatnonzero(distance<=tolerance)
            selected=matches[np.linspace(0,len(matches)-1,min(len(matches),1600),dtype=int)]
        else:
            selected=np.array([],dtype=int)
        return {"points":points[selected].tolist(),"source_indices":indices[selected].tolist(),
                "tolerance_m":tolerance,"regional_points":total,"sampled":len(points)<total}

    app.mount("/",StaticFiles(directory=ROOT/"web",html=True),name="studio")
    return app

app=create_app()

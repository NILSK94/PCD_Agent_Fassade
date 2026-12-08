"""Agent action runner (used by the MCP agent bridge) and the deterministic, LLM-free reference demo.

The demo is a fixed test procedure for the tool chain; it is not offered as an agent in the Studio."""
from __future__ import annotations
import copy
import json
import os
import threading
import time
import numpy as np
from .tools import CATALOG,ToolRegistry
from . import token_context as tc
from .ifc_export import inspect_ifc
from .workflow_feedback import update_feedback
from . import plugins
from .research import hooks as research

class AgentRunner:
    def __init__(self,registry=None): self.registry=registry or ToolRegistry();self.threads={};self.instructions={};self.termination={}

    def start(self,scene,mode="demo",max_steps=35,*,bim=True):
        """Start the deterministic reference demo (tests and pipeline validation only).

        Autonomous agent runs are started from Codex via MCP (scanbim_connect)."""
        if mode!="demo": raise ValueError("Only the reference demo runs inside ScanBIM; start agent runs from Codex via the ScanBIM MCP server.")
        if not 1<=int(max_steps)<=180: raise ValueError("Step budget: 1 to 180.")
        with scene.lock:
            if scene.state["agent"]["status"] in ("running","paused"): raise ValueError("An agent is already running on this scene.")
            scene.stop.clear();scene.pause.clear()
            scene.state["completion"]=None
            scene.state["agent"]={"status":"running","mode":mode,"bim":bim,"step":0,"max_steps":max_steps,"message":"Starting the reference demo"}
            _,max_steps,run_id=research.begin_run(scene,harness="reference-demo",max_steps=int(max_steps),
                base_instructions="deterministic reference demo (no language model)")
            scene.state["agent"]["max_steps"]=max_steps
            scene.event("agent_start",{"mode":mode,"max_steps":max_steps,"bim":bim,"research_run_id":run_id},{"started":True},actor="system")
        thread=threading.Thread(target=self._run,args=(scene,mode,int(max_steps)),daemon=True)
        self.threads[scene.state["id"]]=thread;thread.start();return {"started":True,"mode":mode}

    def _gate(self,s):
        while s.pause.is_set() and not s.stop.is_set(): time.sleep(.1)
        if s.stop.is_set(): raise InterruptedError("Investigation stopped; findings so far remain saved.")

    def _action(self,s,name,args,rationale):
        self._gate(s)
        reason=research.budget_reason(s)
        if reason:
            self.termination[s.state["id"]]=reason
            raise InterruptedError(f"Experiment budget exhausted ({reason}); the current state is retained.")
        with research.action(s,"agent_action","agent"):
            return research.filter_result(s,name,self._tracked_action(s,name,args,rationale))

    def _tracked_action(self,s,name,args,rationale):
        with s.lock:
            limit=s.state["agent"].get("max_steps",60)  # None: no step budget (the agent ends the run with finish)
            if limit is not None and s.state["agent"]["step"] >= limit:
                raise InterruptedError("Step budget reached; the intermediate state remains saved.")
            s.state["agent"]["step"]+=1;s.state["agent"]["message"]=rationale
            s.set_activity(status="working",tool=name,message=rationale,region=args.get("region",s.state["region"]),actor="agent")
            s.event("agent_action",{"tool":name,"rationale":rationale},{"selected":True},actor="agent")
            previous_revision=s.state['model_revision']
            try:
                result=self.registry.call(s,name,args,actor="agent")
            except (ValueError,TypeError,KeyError,RuntimeError) as error:
                update_feedback(s,name,{'ok':False,'error':str(error)},previous_revision)
                raise
            update_feedback(s,name,result,previous_revision)
            return result

    def _run(self,s,mode,budget):
        status="completed"
        try:
            summary=self._demo(s)
        except InterruptedError as error: status="stopped";summary=str(error)
        except Exception as error: status="error";summary=str(error)
        with s.lock:
            s.state["agent"].update(status=status,message=summary)
            s.set_activity(status=status,tool=None,message=summary,actor="agent")
            s.event("agent_end",{}, {"status":status,"summary":summary},actor="system")
            research.end_run(s,agent_status=status,reason=self.termination.pop(s.state["id"],None),summary=summary)

    def _demo(self,s):
        act=lambda name,args,why:self._action(s,name,args,why)
        act("request_view",{},"Observe: capture an overview of the actual point data.")
        bounds=np.array([s.bounds["min"],s.bounds["max"]]);center=bounds.mean(axis=0)
        act("request_view",{"position":(center+[0,0,max(bounds[1]-bounds[0])*2]).tolist(),"target":center.tolist(),"up":[0,1,0],"label":"Plan view / orthographic"},"Observe: request a plan view for orientation.")
        result=act("detect_planes",{"seed":17},"Test hypothesis: measure dominant planar surfaces with RANSAC.")
        modeled=[]
        for plane in result["planes"]:
            self._gate(s)
            if plane["kind"] not in ("wall","slab"): continue
            args={"plane_id":plane["id"]}
            if plane["kind"]!="wall":
                top=plane["origin"][2]>center[2]
                args.update(name="Ceiling slab" if top else "Floor slab",
                            depth_direction=1 if top==(plane["normal"][2]>0) else -1)
            def same_surface(e):
                return e["kind"]!="mesh" and abs(np.dot(e["normal"],plane["normal"]))>.995 and abs(np.dot(np.array(e["origin"])-plane["origin"],plane["normal"]))<.04
            existing=next((e for e in s.state["elements"] if same_surface(e)),None)
            if existing:
                if plane["kind"]=="slab" and existing["kind"]=="slab" and "depth_direction" not in existing and not existing.get("locked"):
                    direction=1 if top==(existing["normal"][2]>0) else -1
                    act("update_element",{"element_id":existing["id"],"changes":{"depth_direction":direction}},
                        "Move the slab from the earlier demo run to the material side of the measured surface.")
                continue
            e=act("model_plane",args,"Model: adopt the measured surface and apply the thickness towards the material side.")
            modeled.append(e)
            if e["kind"]=="wall":
                mid=np.array(e["origin"])+np.array(e["u"])*e["width"]/2+np.array(e["v"])*e["height"]/2
                act("request_view",{"position":(mid+np.array(e["normal"])*6).tolist(),"target":mid.tolist(),
                    "span":max(e["width"],e["height"])*1.5,"label":e["name"]+" / Elevation"},"Observe: inspect the wall surface head-on.")
                act("find_openings",{"element_id":e["id"]},"Measure: investigate larger point gaps as uncertain opening hypotheses.")
        if not s.state["elements"]: return "No suitable planar components found. Use your own experiments or a visual agent."
        by_id={e["id"]:e for e in s.state["elements"]}
        order=sorted(by_id,key=lambda key:(by_id[key]["kind"]!="slab",-by_id[key].get("width",0)))
        priority={key:i for i,key in enumerate(order)}
        for _ in range(12):
            _, coordination=inspect_ifc(s.state,check=True)
            if not coordination["clashes"]:
                break
            target, host=sorted(coordination["clashes"][0]["elements"],key=priority.__getitem__)
            if by_id[host].get("locked") or target in by_id[host].get("cuts",[]):
                break
            act("join_elements",{"element_id":host,"target_id":target},
                f"Connection: cut {by_id[host]['name']} against {by_id[target]['name']}.")
        act("validate",{},"Validate: check finite model surfaces including openings against the point data.")
        act("check_ifc",{},"Check: inspect IFC solids, openings and shared volumes.")
        act("export_ifc",{},"Save the IFC working model with openings, connections and measurement evidence.")
        return f"Demo finished: {len(modeled)} surfaces adopted. Thicknesses assumed; openings remain hypotheses."

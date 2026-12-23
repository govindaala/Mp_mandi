import copy, json, time, uuid, shutil
from pathlib import Path
import requests

class ComfyUIClient:
    def __init__(self, base_url="http://127.0.0.1:8188"):
        self.base = base_url.rstrip("/"); self.client_id = str(uuid.uuid4())
    def upload_image(self, path):
        p = Path(path)
        with p.open("rb") as f:
            r = requests.post(self.base+"/upload/image", files={"image":(p.name,f)}, data={"type":"input","overwrite":"true"}, timeout=600)
        r.raise_for_status(); d = r.json()
        return (d.get("subfolder","")+"/"+d["name"]).lstrip("/")
    def run(self, workflow_path, video_path, reference_path, positive, negative, timeout=7200):
        graph = json.loads(Path(workflow_path).read_text(encoding="utf-8"))
        graph = copy.deepcopy(graph)
        input_dir = Path("/kaggle/working/ComfyUI/input"); input_dir.mkdir(parents=True, exist_ok=True)
        video_name = f"source_{uuid.uuid4().hex[:10]}{Path(video_path).suffix or '.mp4'}"
        shutil.copy2(video_path, input_dir/video_name)
        graph["13"]["inputs"]["video"] = video_name
        graph["64"]["inputs"]["image"] = self.upload_image(reference_path)
        graph["124"]["inputs"]["text"] = positive
        graph["122"]["inputs"]["text"] = negative
        r = requests.post(self.base+"/prompt", json={"prompt":graph,"client_id":self.client_id}, timeout=120)
        r.raise_for_status(); prompt_id = r.json()["prompt_id"]; deadline = time.time()+timeout
        while time.time() < deadline:
            h = requests.get(f"{self.base}/history/{prompt_id}", timeout=30); h.raise_for_status()
            item = h.json().get(prompt_id)
            if item and item.get("outputs"):
                found = []
                def visit(obj):
                    if isinstance(obj,dict):
                        if "filename" in obj: found.append(obj)
                        for v in obj.values(): visit(v)
                    elif isinstance(obj,list):
                        for v in obj: visit(v)
                visit(item["outputs"])
                vids = [v for v in found if str(v.get("filename","")).lower().endswith((".mp4",".webm",".mov"))]
                if vids:
                    v = vids[-1]
                    q = {"filename":v["filename"],"subfolder":v.get("subfolder",""),"type":v.get("type","output")}
                    out = requests.get(self.base+"/view",params=q,timeout=600); out.raise_for_status()
                    target = Path("/kaggle/working/wan_generated.mp4"); target.write_bytes(out.content)
                    return str(target)
            time.sleep(8)
        raise TimeoutError("ComfyUI job did not finish within 2 hours.")

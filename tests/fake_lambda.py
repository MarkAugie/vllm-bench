"""A pretend Lambda Cloud API. Logs every call to $FAKE/api.log."""
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
D = os.environ["FAKE"]; inst = {}; born = {}
def on(flag): return os.path.exists(D + "/" + flag)
def shown():    # what the account list shows. slow-list: a new machine appears after 4 s. hidden: never
    return [i for i in inst.values() if not on("hidden") and not (on("slow-list") and time.time() - born[i["id"]] < 4)]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def out(self, o, code=200):
        b = json.dumps(o).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def go(self, body):
        open(D + "/api.log", "a").write(f"{self.command} {self.path} {json.dumps(body)}\n")
        if self.headers["Authorization"] != "Bearer test-key": return self.out({"error": {"message": "bad key"}}, 401)
        if on("api-down"): return self.out({"error": {"message": "down"}}, 503)
        p = self.path
        t = {"name": "gpu_1x_a100_sxm4", "description": "1x A100 (40 GB SXM4)", "price_cents_per_hour": 199}
        if on("gpus"): t["specs"] = {"gpus": int(open(D + "/gpus").read())}
        if p == "/instance-types": return self.out({"data": {t["name"]: {"instance_type": t, "regions_with_capacity_available": [{"name": "us-east-1", "description": "Virginia, USA"}, {"name": "us-west-2", "description": "California, USA"}]}}})
        if p == "/ssh-keys": return self.out({"data": [{"name": "my-key"}]})
        if p == "/filesystems": return self.out({"data": [{"name": "models", "region": {"name": "us-east-1"}}]})
        if p.endswith("/launch"):
            if on("refuse-launch"): return self.out({"error": {"message": "no capacity"}}, 400)
            born["i1"] = time.time()
            inst["i1"] = {"id": "i1", "name": body["name"], "status": "active", "ip": "127.0.0.1", "instance_type": t}
            if os.path.exists(D + "/lose-launch"): return self.out({"error": {"message": "gateway"}}, 502)
            if on("odd-launch"): return self.out(json.load(open(D + "/odd-launch")))
            return self.out({"data": {"instance_ids": ["i1"]}})
        if p.endswith("/terminate"):
            if on("refuse-terminate"): return self.out({"error": {"message": "try later"}}, 400)
            if not os.path.exists(D + "/stuck"): inst.pop(body["instance_ids"][0], None)
            return self.out({"data": {"terminated_instances": []}})
        if p == "/instances": return self.out({"data": shown()})
        if p.startswith("/instances/"): 
            m = [i for i in shown() if i["id"] == p.split("/")[-1]]
            return self.out({"data": m[0]}) if m else self.out({"error": {"message": "not found"}}, 404)
        self.out({}, 404)
    def do_GET(self): self.go(None)
    def do_POST(self): self.go(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()

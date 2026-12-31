"""Generates models on the DGX Spark in one go: pictures with ComfyUI, then meshes with
TRELLIS.2, fetched to the Mac. The two share the GPU, so all the pictures come first, then
one switch, then all the meshes.

    python3 tools/spark_gen.py pictures OUT NAME="prompt" [NAME="prompt" ...] [--batch 2]
        Two pictures of each part (pick one), saved as OUT/ref/new/NAME-1.png, NAME-2.png.

    python3 tools/spark_gen.py meshes OUT NAME=PICTURE [NAME=PICTURE ...] [--model 1536_cascade]
        A mesh of each picture, saved as OUT/NAME.glb. The jobs run on the Spark under nohup
        (1536_cascade takes 4 to 10 minutes a model, and a connection held that long drops):
        this waits for them, then fetches each part's newest mesh.

OUT is the parts' source folder, such as ~/JScottGraves/meshy/barracks. A prompt should ask
for one object, whole and centred, on a plain background, in even light.
"""
import os
import re
import shlex
import subprocess
import sys
import time

HOST = "et@192.168.0.66"
KEY = os.path.expanduser("~/Library/Application Support/NVIDIA/Sync/config/nvsync.key")
COMFY_OUT = "~/comfy/ComfyUI/output"
TRELLIS_OUT = "~/img3d/trellis2/outputs"
JOBS = "~/img3d/spark_gen"             # the pictures sent, the job runner and its log
NAME = re.compile(r"^[A-Za-z0-9_-]+$")

# The job runner, run on the Spark: posts each picture to TRELLIS.2's API in turn.
RUNNER = r'''
import base64, json, sys, time, urllib.request
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    t = time.time()
    try:
        png = "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()
        req = urllib.request.Request("http://localhost:7861/api/generate",
                                     data=json.dumps({"name": name, "image": png, "seed": 0}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=3000).read()
        print(name, "done", round(time.time() - t), "s", flush=True)
    except Exception as e:
        print(name, "FAILED", e, flush=True)
print("ALL DONE", flush=True)
'''


def parse_jobs(args):
    """NAME=VALUE arguments → [(name, value)]; exits on one without a plain name."""
    jobs = []
    for a in args:
        name, eq, value = a.partition("=")
        if not eq or not NAME.match(name) or not value:
            sys.exit(f"expected NAME=VALUE (NAME letters, digits, - or _), got {a!r}")
        jobs.append((name, value))
    return jobs


def latest_mesh(listing, name):
    """The newest TRELLIS.2 output for `name` (they're DATE-TIME-NAME-s0.glb), or None."""
    pat = re.compile(rf"^\d{{8}}-\d{{6}}-{re.escape(name)}-s\d+\.glb$")
    found = sorted(f for f in listing if pat.match(f))
    return found[-1] if found else None


def picture_names(listing, prefix, batch):
    """The newest `batch` of ComfyUI's PREFIX_NNNNN_.png pictures, oldest first."""
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)_\.png$")
    found = sorted((int(m.group(1)), f) for f in listing if (m := pat.match(f)))
    return [f for _, f in found[-batch:]]


def ssh(command, check=True, capture=True):
    r = subprocess.run(["ssh", "-i", KEY, "-o", "IdentitiesOnly=yes", HOST, command], check=False,
                       capture_output=capture, text=True)
    if check and r.returncode:
        sys.exit(f"on the Spark: {command}\n{r.stderr}")
    return r.stdout if capture else ""


def fetch(remote_dir, names, local_dir):
    """Copies files from the Spark (tar over ssh: scp mangles some paths)."""
    os.makedirs(local_dir, exist_ok=True)
    tar = subprocess.Popen(["ssh", "-i", KEY, "-o", "IdentitiesOnly=yes", HOST,
                            f"cd {remote_dir} && tar cf - {' '.join(shlex.quote(n) for n in names)}"],
                           stdout=subprocess.PIPE)
    subprocess.run(["tar", "xf", "-", "-C", local_dir], stdin=tar.stdout, check=True)
    tar.wait()


def send(local_paths, remote_dir):
    ssh(f"mkdir -p {remote_dir}")
    for p in local_paths:
        subprocess.run(["scp", "-q", "-i", KEY, "-o", "IdentitiesOnly=yes", p, f"{HOST}:{remote_dir}/"], check=True)


def switch(service, env=""):
    print(f"switching the Spark to {service}")
    ssh(f"{env}~/toggle3d.sh {service}", capture=False)


def pictures(out, jobs, batch):
    switch("comfy")
    new = os.path.join(out, "ref", "new")
    for name, prompt in jobs:
        prefix = f"kit_{name}"
        print(f"{name}: {batch} pictures")
        ssh(f"python3 ~/genimage.py --quiet --steps 16 --batch {batch} --prefix {prefix} {shlex.quote(prompt)}")
        listing = ssh(f"ls {COMFY_OUT}").split()
        files = picture_names(listing, prefix, batch)
        fetch(COMFY_OUT, files, new)
        for k, f in enumerate(files, 1):
            os.replace(os.path.join(new, f), os.path.join(new, f"{name}-{k}.png"))
    print(f"pictures in {new}: pick one of each and pass it to `meshes`")


def start_runner(jobs):
    """The command that starts the job runner on the Spark, detached: with any stream left
    open ssh waits for the whole run."""
    args = " ".join(shlex.quote(f"{n}={os.path.basename(p)}") for n, p in jobs)       # (in JOBS)
    return f"cd {JOBS} && rm -f log && nohup python3 runner.py {args} > log 2>&1 < /dev/null &"


def meshes(out, jobs, model):
    for _, path in jobs:
        if not os.path.exists(os.path.expanduser(path)):
            sys.exit(f"no picture {path}")
    send([os.path.expanduser(p) for _, p in jobs], JOBS)
    subprocess.run(["ssh", "-i", KEY, "-o", "IdentitiesOnly=yes", HOST, f"cat > {JOBS}/runner.py"],
                   input=RUNNER, text=True, check=True)
    # (A long request timeout: the NIM's default 300 s is shorter than a 1536_cascade job,
    # which then fails and still holds the queue.)
    switch(f"trellis {model}", "NIM_TRITON_REQUEST_TIMEOUT=1500000000 ")
    ssh(start_runner(jobs))
    print(f"{len(jobs)} meshes running on the Spark (4 to 10 minutes each)")
    seen = 0
    while True:
        time.sleep(30)
        running = ssh("pgrep -f '[r]unner.py'", check=False).strip()   # (before the log: no race)
        lines = ssh(f"cat {JOBS}/log", check=False).splitlines()
        for line in lines[seen:]:
            print(" ", line)
        seen = len(lines)
        if lines and lines[-1] == "ALL DONE":
            break
        if not running:
            sys.exit("the job runner stopped: see its log above")
    listing = ssh(f"ls {TRELLIS_OUT}").split()
    for name, _ in jobs:
        f = latest_mesh(listing, name)
        if not f:
            print(f"{name}: no mesh")
            continue
        fetch(TRELLIS_OUT, [f], out)
        os.replace(os.path.join(out, f), os.path.join(out, f"{name}.glb"))
        print(f"{name}: {os.path.join(out, name + '.glb')}")


def main(argv):
    if len(argv) < 3 or argv[0] not in ("pictures", "meshes"):
        sys.exit(__doc__)
    opts = {"--batch": "2", "--model": "1536_cascade"}
    rest = []
    it = iter(argv[1:])
    for a in it:
        if a in opts:
            opts[a] = next(it)
        else:
            rest.append(a)
    out, jobs = os.path.expanduser(rest[0]), parse_jobs(rest[1:])
    if argv[0] == "pictures":
        pictures(out, jobs, int(opts["--batch"]))
    else:
        meshes(out, jobs, opts["--model"])


if __name__ == "__main__":
    main(sys.argv[1:])

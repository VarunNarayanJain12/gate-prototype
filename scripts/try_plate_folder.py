"""Send every photo in a folder to the running API (dry run) and print what it decides."""
import sys, glob, os, requests
folder = sys.argv[1]; add = sys.argv[2:] 
for f in sorted(glob.glob(os.path.join(folder, "*.jpg"))):
    r = requests.post("http://127.0.0.1:8000/api/v1/plates/scan", files={"image": open(f, "rb")}, data={"dry_run": "true"}).json()
    print(f"{os.path.basename(f):18} read={r['plate']!s:14} -> {r['normalised']!s:12} {r['country']:7} conf={r['read_confidence']} {r['outcome']} ({r['reason']})")

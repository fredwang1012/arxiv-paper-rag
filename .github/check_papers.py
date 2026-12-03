"""Used by the docker workflow: every paper on the reading list is served, and each has chunks."""
import json
import re
import sys
import tomllib

served = {p["id"]: p["chunks"] for p in json.load(open(sys.argv[1], encoding="utf-8"))}
with open(sys.argv[2], "rb") as f:
    listed = [re.sub(r"v\d+$", "", p["id"]) for p in tomllib.load(f)["paper"]]  # the app stores ids unversioned
missing = [i for i in listed if not served.get(i)]
print(f"{len(served)} papers served, {sum(served.values())} chunks; reading list has {len(listed)}")
if missing:
    sys.exit(f"missing or empty: {', '.join(missing)}")

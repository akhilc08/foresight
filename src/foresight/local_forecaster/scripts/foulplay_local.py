"""Run Foul Play (pmariglia/foul-play, GPL-3.0, used unmodified as an external opponent) against a local
Showdown server started with --no-security. The local server accepts any assertion, so the guest-login HTTP call
to the public login server is replaced by a stub; nothing is sent to play.pokemonshowdown.com.
usage: python foulplay_local.py <foul-play dir> <foul-play run.py args...>"""
import os, sys, types
fp_dir = sys.argv[1]
sys.path.insert(0, fp_dir)
os.chdir(fp_dir)
import requests


class _Resp:
    status_code, text = 200, "local-no-security"


_real_post = requests.post
requests.post = lambda url, *a, **k: _Resp() if "action.php" in url else _real_post(url, *a, **k)
sys.argv = ["run.py"] + sys.argv[2:]
import runpy
runpy.run_path(os.path.join(fp_dir, "run.py"), run_name="__main__")

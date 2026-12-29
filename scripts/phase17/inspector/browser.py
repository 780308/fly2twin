"""Exercise the delivered file URL with a fresh headless Firefox profile."""

import base64
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

PORT = 44139


def call(method, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=35) as response:
        return json.load(response)["value"]


def until(func):
    end = monotonic() + 15
    while monotonic() < end:
        try:
            value = func()
            if value:
                return value
        except (URLError, OSError):
            pass
        sleep(0.1)
    raise RuntimeError("Browser check did not reach requested state")


def run(page, out):
    profile = out / "firefox"
    profile.mkdir(exist_ok=True)
    with (out / "geckodriver.log").open("w") as log:
        process = subprocess.Popen(
            [
                "/snap/bin/geckodriver",
                "--host",
                "127.0.0.1",
                "--port",
                str(PORT),
                "--profile-root",
                str(profile),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        session = None
        try:
            until(lambda: call("GET", "/status")["ready"])
            caps = call(
                "POST",
                "/session",
                {
                    "capabilities": {
                        "alwaysMatch": {
                            "browserName": "firefox",
                            "moz:firefoxOptions": {
                                "binary": "/snap/firefox/current/usr/lib/firefox/firefox",
                                "args": ["-headless"],
                                "prefs": {
                                    "layers.acceleration.disabled": True,
                                    "webgl.disabled": True,
                                    "media.hardware-video-decoding.enabled": False,
                                    "gfx.webrender.software": True,
                                },
                            },
                        }
                    }
                },
            )
            session = "/session/" + caps["sessionId"]

            def execute(script, *args):
                return call(
                    "POST",
                    session + "/execute/sync",
                    {"script": script, "args": list(args)},
                )

            def screenshot(name):
                (out / name).write_bytes(
                    base64.b64decode(call("GET", session + "/screenshot"))
                )

            def set_size(width, height):
                call(
                    "POST", session + "/window/rect", {"width": width, "height": height}
                )

            def choose(name, value):
                execute(
                    """const s=document.getElementById(arguments[0]);
                s.value=arguments[1];s.dispatchEvent(new Event('change',{bubbles:true}));""",
                    name,
                    value,
                )

            def get_state():
                return execute("""return {
                    url:location.href,batch:document.querySelector('#batch').value,
                    tag:document.querySelector('#condition').value,q:document.querySelector('#query').value,
                    count:document.querySelector('#query').options.length,
                    five:document.querySelectorAll('#candidates tr').length,
                    chosen:Number(document.querySelector('#candidates tr.current').dataset.rank),
                    img:[...document.querySelectorAll('#figures img')].map(x=>[x.complete,x.naturalWidth]),
                    body:document.body.scrollWidth,width:window.innerWidth,
                    summary:document.querySelector('#summaryMsg').textContent};""")

            def settled():
                return until(
                    lambda: (
                        (
                            s
                            if s["five"] == 5
                            and s["img"]
                            and all(a and b == 640 for a, b in s["img"])
                            else None
                        )
                        if (s := get_state())
                        else None
                    )
                )

            set_size(1440, 980)
            call("POST", session + "/url", {"url": page.as_uri()})
            baseline = settled()
            assert baseline["url"].startswith("file:") and len(baseline["img"]) == 4
            screenshot("desktop.png")
            pair = execute("""const f=PHASE17.batches.confirm.tags.AlexNet_V11_X['new2_01_h018'];
                              document.querySelectorAll('#compare .result')[1].querySelector('button').click();
                              return f.plans['V-held'].rank;""")
            assert settled()["chosen"] == pair
            execute("document.querySelector('#original img').click()")
            assert execute("return document.querySelector('#zoom').open")
            execute("document.querySelector('#closeZoom').click()")
            assert not execute("return document.querySelector('#zoom').open")
            suite = {}
            for b in ("dev", "confirm", "icl", "room17", "route17"):
                choose("batch", b)
                choose("condition", "AlexNet_V11_X")
                s = settled()
                assert s["batch"] == b and s["count"] == 40 and s["five"] == 5
                suite[b] = s["count"]
            choose("preset", "4")
            empty = settled()
            assert (
                empty["q"] == "new2_00_h018"
                and len(empty["img"]) == 1
                and "未形成有效解" in empty["summary"]
            )
            screenshot("zero-solve.png")
            choose("preset", "5")
            severe = settled()
            assert (
                severe["tag"] == "AlexNet_V11_SIFT"
                and severe["q"] == "new3_05_h018"
                and severe["count"] == 3
            )
            assert "严重错解" in execute(
                "return document.querySelector('#compare').textContent"
            )
            execute("document.getElementById('next').click()")
            assert settled()["q"] == "new3_06_h018"
            choose("batch", "icl")
            choose("condition", "NetVLAD_V00_X")
            choose("query", "confirm3_08_h018")
            alternate = settled()
            assert alternate["tag"] == "NetVLAD_V00_X" and alternate["count"] == 40
            set_size(430, 950)
            mobile = settled()
            assert mobile["body"] <= mobile["width"] + 1
            screenshot("mobile.png")
            audio = execute(
                "return [...document.querySelectorAll('link,script,img')].map(e=>e.src||e.href).filter(x=>x&&/^https?:/.test(x))"
            )
            assert not audio
            (out / "browser.json").write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "file_url": baseline["url"],
                        "browser": caps["capabilities"]["browserVersion"],
                        "batches": suite,
                        "verified_candidates": 5,
                        "compare_button": True,
                        "zoom": True,
                        "render_images": [len(baseline["img"]), len(severe["img"])],
                        "zero_solve": empty["q"],
                        "alternate": alternate["tag"],
                        "alternate_severe": severe["tag"],
                        "viewport_mobile": mobile["width"],
                        "overflow_px": max(0, mobile["body"] - mobile["width"]),
                        "network_assets": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        finally:
            if session:
                try:
                    call("DELETE", session)
                except URLError:
                    pass
            process.terminate()
            process.wait(timeout=12)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve(strict=True))

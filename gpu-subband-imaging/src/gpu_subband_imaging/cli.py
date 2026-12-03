"""Command-line entry point for planning, running, and inspecting jobs."""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

from .config import Config
from .ledger import Ledger
from .orchestrator import Orchestrator

def _worker_sh(config_dir: str) -> str:
    """Find the worker launcher beside the config or from the environment."""
    env = os.environ.get("GSI_WORKER_SH")
    if env:
        return env
    return str(Path(config_dir).resolve().parent / "workers" / "run_worker.sh")


log = logging.getLogger("gsi.cli")


def _freeze_config_dir(config_dir: str, cfg: Config) -> str:
    """Copy the YAML files so every worker sees the same run configuration."""
    src = Path(config_dir).resolve()
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    dst = (Path(cfg.cluster.state_dir) / "run_configs" /
           f"{cfg.pipeline.date}-{stamp}-{os.getpid()}")
    dst.mkdir(parents=True, exist_ok=False)
    for name in ("cluster.yaml", "subbands.yaml", "pipeline.yaml"):
        shutil.copy2(src / name, dst / name)
    log.info("using frozen config snapshot %s", dst)
    return str(dst)


def _orch(config_dir: str, list_node: Optional[str],
          freeze_config: bool = False) -> Orchestrator:
    cfg = Config.load(config_dir)
    worker_sh = _worker_sh(config_dir)
    worker_config_dir = (_freeze_config_dir(config_dir, cfg)
                         if freeze_config else config_dir)
    return Orchestrator(cfg, worker_config_dir, worker_sh, list_node)


def _config_dir(arg: str) -> str:
    p = Path(arg).resolve()  # Workers need an absolute shared path.
    return str(p if p.is_dir() else p.parent)


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        force=True)
    ap = argparse.ArgumentParser(prog="gsi")
    ap.add_argument("cmd", choices=["run", "resume", "status", "dry-run", "stitch",
                                    "hour-image", "cleanup-nodes", "camera"])
    ap.add_argument("--config", required=True, help="config dir or a yaml in it")
    ap.add_argument("--list-node", default=None,
                    help="node used to list lustre (default: first slot's node)")
    ap.add_argument("--band", type=int, help="band for `stitch`")
    ap.add_argument("--bands", default=None,
                    help="comma list of bands for `hour-image` (default: config bands)")
    ap.add_argument("--hours", default=None,
                    help="comma list of hours for `hour-image` (default: config hours)")
    cam = ap.add_argument_group("camera (mode: camera; runs one band on this node, docs/v6_camera.md)")
    cam.add_argument("--gpu", type=int, default=0, help="camera: GPU of the stream (default 0)")
    cam.add_argument("--products-gpu", type=int, default=None,
                     help="camera: GPU of the products engine (default: camera.products_gpu)")
    cam.add_argument("--source", choices=["replay", "stream"], default=None,
                     help="camera: input source (default: camera.source)")
    cam.add_argument("--manifest", default=None, help="camera replay: file with one input per line")
    cam.add_argument("--cadence", default=None, help="camera replay: realtime | asap | speed factor")
    cam.add_argument("--summary", default=None, help="camera: write the run summary JSON here")
    a = ap.parse_args(argv)

    cdir = _config_dir(a.config)
    logging.getLogger("gsi.cli").info("command=%s config=%s", a.cmd, cdir)

    if a.cmd == "status":
        cfg = Config.load(cdir)
        led = Ledger(Path(cfg.cluster.state_dir) / f"ledger_{cfg.pipeline.run_key}.sqlite")
        print(cfg.pipeline.date, led.summary())
        led.close()
        return 0

    if a.cmd == "camera":
        return _camera(a, cdir)
    cfg_mode = Config.load(cdir).pipeline.mode
    if cfg_mode != "hour" and a.cmd in ("run", "resume", "dry-run", "hour-image"):
        ap.error(f"pipeline.yaml mode is {cfg_mode!r}: `gsi {a.cmd}` runs hour mode; camera mode runs per band with "
                 "`gsi camera --band B`")

    if a.cmd == "dry-run":
        orch = _orch(cdir, a.list_node)
        orch.dry_run()
    elif a.cmd in ("run", "resume"):
        orch = _orch(cdir, a.list_node, freeze_config=True)
        orch.plan()  # Existing ledger state makes run and resume equivalent.
        orch.run()
    elif a.cmd == "hour-image":
        from . import hour_image
        orch = _orch(cdir, a.list_node, freeze_config=True)
        res = hour_image.run_all(
            orch.cfg, orch.config_dir, orch.worker_sh, orch.worker_env,
            bands=[int(b) for b in a.bands.split(",")] if a.bands else None,
            hours=[h.strip().zfill(2) for h in a.hours.split(",")] if a.hours else None)
        orch.ledger.close()
        failed = sorted(k for k, ok in res.items() if not ok)
        log.info("hour-image: %d ok, %d failed %s", len(res) - len(failed), len(failed), failed)
        return 1 if failed else 0
    elif a.cmd == "cleanup-nodes":
        orch = _orch(cdir, a.list_node)
        orch.cleanup_nodes()
        orch.ledger.close()
    elif a.cmd == "stitch":
        if a.band is None:
            ap.error("--band required for stitch")
        orch = _orch(cdir, a.list_node, freeze_config=True)
        slot = orch.slots[0]
        from . import dispatch
        dispatch.run_worker(slot.node, slot.gpu, orch.worker_sh, orch.config_dir,
                           a.band, -1, "STITCH", env=orch.worker_env)
    return 0


def _camera(a, cdir: str) -> int:
    """`gsi camera`: one band's camera worker on this node through workers/run_camera.sh (the worker
    environment, log beside the products).  This process becomes the launcher, which becomes the worker (exec):
    a SIGTERM to `gsi camera` is the worker's graceful stop, Ctrl-C reaches it once."""
    if a.band is None:
        raise SystemExit("gsi camera needs --band")
    cfg = Config.load(cdir)
    if cfg.pipeline.mode != "camera":
        raise SystemExit(f"{cdir}/pipeline.yaml: mode is {cfg.pipeline.mode!r}; `gsi camera` needs mode: camera")
    sh = Path(_worker_sh(cdir)).with_name("run_camera.sh")
    cmd = [str(sh), str(a.gpu), cdir, str(a.band)]
    for flag, v in (("--products-gpu", a.products_gpu), ("--source", a.source), ("--manifest", a.manifest),
                    ("--cadence", a.cadence), ("--summary", a.summary)):
        if v is not None:
            cmd += [flag, str(v)]
    log.info("camera: %s", " ".join(cmd))
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(cmd[0], cmd)
    return 0                                      # not reached (os.execv replaces this process)


if __name__ == "__main__":
    sys.exit(main())

"""Entry point of a GPU imager process: ``python -m ovro_fastcal._imager_main <request.json> <summary.json>``.

Deliberately light.  The imager's restoring-beam fit workers are spawned (``_beamfit.make_pool``), and a spawned
child re-imports its parent's main module (as ``__mp_main__``) before it runs anything.  With
``ovro_fastcal._gpu_imager`` as the main module that import pulls in CuPy, cuFINUFFT and a CUDA context check in
every worker; with this module the workers import only what ``_beamfit`` needs (numpy, SciPy).
"""
import sys

if __name__ == "__main__":
    from ovro_fastcal._gpu_imager import main

    sys.exit(main())

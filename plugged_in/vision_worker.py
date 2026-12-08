"""The board fit and port search in their own process.

The policy runs inside the ROS node, whose Python callbacks (three camera streams among them) hold
the interpreter lock often enough to slow its computation several times over. This worker owns its
interpreter, so the board fit and port search run at full speed.

Protocol: the policy writes requests to stdin and reads replies from stdout, each a 4-byte length
and a pickle. A request is (name, args); the reply is the function's result or an Exception.

Run: python -m plugged_in.vision_worker
"""

import os
import pickle
import struct
import sys

import cv2
import numpy as np

from plugged_in import board_pose as bp
from plugged_in import port_refine as pr


class _State:
    logo = None
    templates = None


def _load(templates_path):
    _State.logo = bp.Template.from_cad()
    _State.templates = dict(np.load(templates_path))
    return True


def _board(images, cameras):
    """Board pose (planar, base_link) from the logo, or None."""
    fit = bp.fit(_State.logo, bp.observe(images, cameras, bp.LOGO_Z))
    if fit is None:
        return None
    T = fit[0]
    return pr.se3(T[0, 2], T[1, 2], 0.0, float(np.arctan2(T[1, 0], T[0, 0])))


def _search(images, cameras, board_h, kind, rail, port_index, key, coarse, stride, top_k):
    feats = {cam: pr.features(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)) for cam, im in images.items()}
    return pr.search(feats, cameras, board_h, kind, rail, port_index, _State.templates[key],
                     coarse=coarse, stride=stride, top_k=top_k)


FUNCTIONS = {"load": _load, "board": _board, "search": _search}


def _read(stream):
    head = stream.read(4)
    if len(head) < 4:
        return None
    (n,) = struct.unpack("<I", head)
    return pickle.loads(stream.read(n))


def _write(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<I", len(data)) + data)
    stream.flush()


def main():
    # Replies go to a private copy of stdout; anything else printed goes to stderr.
    stdout = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    stdin = sys.stdin.buffer
    while True:
        req = _read(stdin)
        if req is None:
            return
        name, args = req
        try:
            _write(stdout, FUNCTIONS[name](*args))
        except Exception as ex:  # noqa: BLE001 - returned to the caller
            _write(stdout, ex)


if __name__ == "__main__":
    main()

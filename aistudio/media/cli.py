"""`aistudio image` and `aistudio sound`: train and use picture and sound specialists.

train needs the train permission and a classified data folder; predict needs classify."""
from __future__ import annotations

import json
import sys

from aistudio import exitcodes


def _train(kind):
    def run(a) -> int:
        from pathlib import Path

        from aistudio.media.features import MediaError
        from aistudio.media.model import train
        from aistudio.security.audit import record_action
        from aistudio.security.classify import PolicyError, check_training, read_meta
        from aistudio.security.gate import gate
        gate("train", f"{kind}:{a.data}")
        try:
            check_training(read_meta(Path(a.data)), allow_sensitive_flag=a.allow_sensitive)

            def tick(i, n):
                if i % 50 == 0 or i == n:
                    print(f"read {i} of {n} files", file=sys.stderr)
            model = train(a.data, kind, a.run, epochs=a.epochs, seed=a.seed, progress=tick)
        except (MediaError, PolicyError) as exc:
            print(str(exc))
            return exitcodes.VALIDATION
        record_action(f"{kind}.train", a.run, {"labels": model.labels, "accuracy": model.metrics["accuracy"]})
        print(json.dumps({"run": a.run, "labels": model.labels, **model.metrics}, indent=2))
        if not model.metrics["useful"]:
            print("This model barely beats guessing the commonest label. More, clearer examples per label "
                  "usually help.", file=sys.stderr)
        return exitcodes.OK
    return run


def _predict(kind):
    def run(a) -> int:
        from aistudio.media.features import MediaError
        from aistudio.media.model import MediaModel
        from aistudio.security.gate import gate
        gate("classify", a.run)
        try:
            model = MediaModel.load(a.run)
            if model.kind != kind:
                raise MediaError(f"{a.run} is a {model.kind} specialist; use `aistudio {model.kind} predict`")
            out = model.predict_files(a.files)
        except MediaError as exc:
            print(str(exc))
            return exitcodes.VALIDATION
        print(json.dumps(out, indent=2))
        return exitcodes.OK
    return run


def add_media_commands(sub) -> None:
    for kind, what in (("image", "pictures"), ("sound", "sound clips (WAV)")):
        p = sub.add_parser(kind, help=f"specialists for {what}").add_subparsers(dest="action", required=True)
        t = p.add_parser("train", help=f"train on a folder with one subfolder of {what} per label")
        t.add_argument("--data", required=True); t.add_argument("--run", required=True)
        t.add_argument("--epochs", type=int, default=300); t.add_argument("--seed", type=int, default=0)
        t.add_argument("--allow-sensitive", action="store_true")
        t.set_defaults(fn=_train(kind))
        pr = p.add_parser("predict", help=f"label {what} with a trained specialist")
        pr.add_argument("--run", required=True); pr.add_argument("files", nargs="+")
        pr.set_defaults(fn=_predict(kind))

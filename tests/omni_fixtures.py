from pathlib import Path

import torch

from feature_schema import DEFAULT_SPEC, DIMENSIONS, MODEL_ID, PIPELINE_ID, digest_file
import omni_pipeline as pipeline


def config():
    return dict(pipeline_id=PIPELINE_ID, model=MODEL_ID, revision="fixture-revision",
                dimensions=DIMENSIONS, spec=dict(DEFAULT_SPEC))


def write_outputs(root, video, title, description="A person pours water; water splashes are audible.", vector=None):
    root, video = Path(root), Path(video)
    try:
        relative = video.relative_to(root).as_posix()
    except ValueError:
        relative = str(video)
    record = dict(stem=video.stem, relative_path=relative, title=title, source_sha256=digest_file(video))
    cfg = config()
    pipeline.atomic_json(root / "pipeline_config.json", cfg)
    for index, kind in enumerate(("video", "audio", "text")):
        part = torch.as_tensor(vector[index*2048:(index+1)*2048]) if vector is not None else torch.arange(1, 2049).float()
        extra = dict(title=title, description=description, text=f"Title: {title}\nDescription: {description}") if kind == "text" else {}
        pipeline.save_feature(root, record, kind, part, cfg, **extra)
    directory = root / "videodesc"
    directory.mkdir(exist_ok=True)
    (directory / f"{video.stem}.txt").write_text(description, encoding="utf-8")
    pipeline.atomic_json(directory / f"{video.stem}.json", dict(pipeline.provenance(record, cfg), description=description))
    pipeline.fuse_record(root, record)
    return record, cfg

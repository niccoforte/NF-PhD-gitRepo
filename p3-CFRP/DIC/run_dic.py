"""Run a masked 2D DIC pilot from a JSON configuration."""

import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from pyvale import dic, strain


def frame_number(path):
    return int(path.stem.rsplit("-", 1)[-1])


def correlate(camera, config, output):
    """Correlate selected TIFF frames in original image axes, with y down."""
    paths = sorted(camera.glob("*.tif"))
    files = {frame_number(path): path for path in paths}
    if len(files) != len(paths):
        raise ValueError("Use one camera sequence per directory. Duplicate frame numbers found.")
    reference = config["reference_frame"]
    frames = config["frames"]
    if not frames or frames != sorted(set(frames)) or frames[0] <= reference:
        raise ValueError("List each deformed frame once, in order, after the reference.")
    missing = sorted({reference, *frames} - files.keys())
    if missing:
        raise ValueError(f"Missing TIFF frames: {missing}")
    x0, y0, x1, y1 = config["crop_xyxy"]
    y, x = np.ogrid[y0:y1, x0:x1]
    mask = np.ones((y1-y0, x1-x0), dtype=bool)
    for cx, cy, radius in config["exclude_circles_xy_radius"]:
        mask &= (x - cx)**2 + (y - cy)**2 > radius**2
    sx, sy = config["seed_xy"]
    if not (x0 <= sx < x1 and y0 <= sy < y1 and mask[sy-y0, sx-x0]):
        raise ValueError("The seed must fall inside the unmasked crop.")

    def read_image(frame):
        with Image.open(files[frame]) as image:
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                raise ValueError(f"Crop outside image bounds for frame {frame}.")
            if len(image.getbands()) != 1:
                raise ValueError(f"Expected a grayscale TIFF for frame {frame}.")
            return np.array(image.crop((x0, y0, x1, y1)))

    ref = read_image(reference)
    for start in range(0, len(frames), 8):
        batch = frames[start:start + 8]
        fields = dic.calculate_2d(
            reference=ref,
            deformed=np.stack([read_image(frame) for frame in batch]),
            roi_mask=mask,
            seed=[sx-x0, sy-y0],
            **config["correlation"],
            output_results=False,
            layout="MATRIX",
            print_level=0,
        )
        strains = strain.calculate_2d(
            data=fields,
            **config["strain"],
            output_results=False,
            layout="MATRIX",
            print_level=0,
        )
        for i, frame in enumerate(batch):
            # Preserve unsupported points as NaN. Coordinates stay in the full TIFF.
            np.savez_compressed(
                output / f"frame-{frame:04d}.npz",
                x_px=fields.ss_x + x0, y_px=fields.ss_y + y0,
                u_px=fields.u_px[i], v_px=fields.v_px[i],
                zncc=fields.cost[i],
                strain_x_px=strains.window_x[i] + x0,
                strain_y_px=strains.window_y[i] + y0,
                exx=strains.eps_xx[i], eyy=strains.eps_yy[i],
                exy=strains.eps_xy[i],
            )
        print(f"Processed frames {batch[0]} to {batch[-1]}", flush=True)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=Path, help="Directory of numbered single-camera TIFFs")
    parser.add_argument("config", type=Path, help="JSON with crop, exclusions and Pyvale settings")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dic-", dir=output.parent) as staging:
        stage = Path(staging)
        files = correlate(args.camera, config, stage)
        with (stage / "frames.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frame", "source_tiff"])
            writer.writerows((i, files[i].name) for i in config["frames"])
        receipt = {
            "pyvale": version("pyvale"),
            "camera": str(args.camera.resolve()),
            "reference_tiff": files[config["reference_frame"]].name,
            "config": config,
        }
        (stage / "run.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    main()

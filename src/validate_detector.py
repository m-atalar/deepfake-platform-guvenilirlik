"""1. asama kontrolu: hazir dedektor makaledeki skora yaklasiyor mu?

Makale (DeepfakeBench, Xception, 32 kare/video): FF-DF c23 AUC 0.9799, Celeb-DF v2 AUC 0.7365.
Burada video basina 8 kare kullanilir.
"""
import csv
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
from sklearn.metrics import roc_auc_score

from faces import ROOT, crop_face, read_frames

NUM = 8


def crop_video(job):
    video, label, out = job
    out.mkdir(parents=True, exist_ok=True)
    done = out / "done"
    if not done.exists():
        for idx, frame in read_frames(video, NUM):
            face = crop_face(frame)
            if face is not None:
                cv2.imencode(".png", face)[1].tofile(out / f"{idx:05d}.png")
        done.touch()
    return str(out.relative_to(ROOT)), label, sorted(str(p) for p in out.glob("*.png"))


def jobs_ffpp():
    for label, name in ((0, "real"), (1, "fake")):
        for v in sorted((ROOT / "data_ffpp_test" / name).glob("*.mp4")):
            yield v, label, ROOT / "data_crops" / "ffpp_test" / name / v.stem


def jobs_celebdf():
    with zipfile.ZipFile(ROOT / "Celeb-DF-v2.zip") as z:
        lines = z.read("List_of_testing_videos.txt").decode().split("\n")
    for line in filter(str.strip, lines):
        mark, rel = line.split()
        v = ROOT / "Celeb-DF-v2" / rel
        # listede 1 = gercek, 0 = sahte; bizde 1 = sahte
        yield v, 1 - int(mark), ROOT / "data_crops" / "celebdf_test" / Path(rel).with_suffix("")


def main():
    from detector import load_model, predict

    arch = sys.argv[1] if len(sys.argv) > 1 else "xception"
    prefix = "" if arch == "xception" else f"{arch}_"
    model = load_model(arch)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    for name, jobs in (("ffpp_df_c23_test", jobs_ffpp), ("celebdf_v2_test", jobs_celebdf)):
        with Pool(6) as pool:
            videos = pool.map(crop_video, list(jobs()), chunksize=1)
        rows, v_y, v_p = [], [], []
        for vid, label, files in videos:
            if not files:
                continue
            probs = predict(model, files)
            rows += [(vid, Path(f).name, label, round(p, 5)) for f, p in zip(files, probs)]
            v_y.append(label)
            v_p.append(sum(probs) / len(probs))
        with open(results / f"{prefix}{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["video", "frame", "label", "p_fake"])
            w.writerows(rows)
        y, p = [r[2] for r in rows], [r[3] for r in rows]
        acc = sum((q > 0.5) == bool(t) for t, q in zip(v_y, v_p)) / len(v_y)
        print(f"{arch} {name}: video={len(v_y)}/{len(videos)} kare={len(rows)} "
              f"kare_AUC={roc_auc_score(y, p):.4f} video_AUC={roc_auc_score(v_y, v_p):.4f} "
              f"video_dogruluk@0.5={acc:.4f}", flush=True)


if __name__ == "__main__":
    main()

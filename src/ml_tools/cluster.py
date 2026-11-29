import json
import re
from collections import Counter
import logging
import numpy as np
import tensorflow as tf
from pathlib import Path
import pandas as pd

from ml_tools import thermaldataset
from ml_tools.tfdataset import get_dataset, apply_label_mapping

import argparse
from ml_tools.logs import init_logging
import hdbscan


# segments per shard, ~120MB of 1536 float32 features
SHARD_SIZE = 20000


def shard_dir(output_file):
    """Shards of every extraction run writing to output_file live here, the
    combined <output>-features.npy etc are made from all of them"""
    output_file = Path(output_file)
    return output_file.with_name(f"{output_file.stem}-shards")


def shard_name(*parts):
    return "-".join(re.sub(r"[^A-Za-z0-9_.]+", "_", str(p)) for p in parts if p)


class ShardWriter:
    """Writes embeddings to <shard dir>/<name>-00000.npz etc. Labels are saved as
    strings so shards from different runs (records, cptv) can be combined.
    done_files lists the files a shard covers, including ones with no tracks, so
    a cptv run can resume"""

    def __init__(self, directory, name, overwrite=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.name = name
        existing = self.shards()
        if overwrite:
            for f in existing:
                f.unlink()
            existing = []
        self.done = set()
        for f in existing:
            with np.load(f) as shard:
                self.done.update(shard["done_files"].tolist())
        self.next_shard = (
            max(int(f.stem.rsplit("-", 1)[1]) for f in existing) + 1 if existing else 0
        )
        self.segments_written = 0
        self._reset()

    def shards(self):
        return sorted(self.directory.glob(f"{self.name}-[0-9][0-9][0-9][0-9][0-9].npz"))

    def _reset(self):
        self.features = []
        self.labels = []
        self.track_ids = []
        self.clip_ids = []
        self.files = []
        self.size = 0

    def add(self, features, labels, track_ids, clip_ids):
        self.features.append(np.asarray(features, dtype=np.float32))
        self.labels.extend(labels)
        self.track_ids.extend(track_ids)
        self.clip_ids.extend(clip_ids)
        self.size += len(features)

    def file_done(self, file):
        """Call at the end of a file, shards are only written between files so a
        file's tracks are never split over shards"""
        self.files.append(str(file))
        self.done.add(str(file))
        if self.size >= SHARD_SIZE:
            self.flush()

    def flush(self):
        if self.size == 0 and not self.files:
            return
        path = self.directory / f"{self.name}-{self.next_shard:05d}.npz"
        tmp = path.with_name(f"{path.stem}.tmp.npz")
        np.savez(
            tmp,
            features=(
                np.concatenate(self.features)
                if self.features
                else np.zeros((0, 0), dtype=np.float32)
            ),
            labels=np.array(self.labels, dtype=str),
            track_ids=np.array(self.track_ids, dtype=np.int64),
            clip_ids=np.array(self.clip_ids, dtype=np.int64),
            done_files=np.array(self.files, dtype=str),
        )
        # a shard is either complete or not there, so ctrl-c can't leave half of one
        tmp.replace(path)
        logging.info("Saved %s segments to %s", self.size, path)
        self.segments_written += self.size
        self.next_shard += 1
        self._reset()


def combine_shards(output_file, prefer="records"):
    """Combine every shard next to output_file into <output>-features.npy,
    -labels.npy, -classes.npy, -tracks.npy (track id, clip id) and -sources.npy
    (shard run name of each segment). A track (clip id, track id) in more than one
    run is only kept from one, the first run name starting with prefer, otherwise
    the first alphabetically"""
    output_file = Path(output_file)
    files = sorted(shard_dir(output_file).glob("*-[0-9][0-9][0-9][0-9][0-9].npz"))
    features, labels, track_ids, clip_ids, sources = [], [], [], [], []
    for f in files:
        with np.load(f) as shard:
            if len(shard["labels"]) == 0:
                continue
            features.append(shard["features"])
            labels.append(shard["labels"])
            track_ids.append(shard["track_ids"])
            clip_ids.append(shard["clip_ids"])
            sources.append(np.full(len(shard["labels"]), f.stem.rsplit("-", 1)[0]))
    if not features:
        logging.error("No embeddings in %s", shard_dir(output_file))
        return None
    features = np.concatenate(features)
    labels = np.concatenate(labels)
    track_ids = np.concatenate(track_ids)
    clip_ids = np.concatenate(clip_ids)
    sources = np.concatenate(sources)

    run_names = sorted(set(sources.tolist()))
    ranked = sorted(run_names, key=lambda n: (not n.startswith(prefer or ""), n))
    priority = np.array([ranked.index(n) for n in sources])
    keys = np.stack((clip_ids, track_ids), axis=1)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    best = np.full(inverse.max() + 1, len(ranked))
    np.minimum.at(best, inverse, priority)
    keep = priority == best[inverse]
    if not keep.all():
        dropped = Counter(sources[~keep].tolist())
        logging.info(
            "Dropped segments of tracks also in a preferred run (%s): %s",
            ranked,
            dict(dropped),
        )

    classes = np.array(sorted(set(labels[keep].tolist())))
    class_index = {l: i for i, l in enumerate(classes)}
    stem = output_file.stem
    np.save(output_file.with_name(f"{stem}-features.npy"), features[keep])
    np.save(
        output_file.with_name(f"{stem}-labels.npy"),
        np.array([class_index[l] for l in labels[keep]]),
    )
    np.save(output_file.with_name(f"{stem}-classes.npy"), classes)
    np.save(
        output_file.with_name(f"{stem}-tracks.npy"),
        np.stack((track_ids[keep], clip_ids[keep]), axis=1),
    )
    np.save(output_file.with_name(f"{stem}-sources.npy"), sources[keep])
    per_run = Counter(sources[keep].tolist())
    logging.info(
        "Combined %s segments of %s tracks from %s shards, per run %s, labels %s",
        int(keep.sum()),
        len(np.unique(keys[keep], axis=0)),
        len(files),
        dict(per_run),
        dict(Counter(labels[keep].tolist()).most_common()),
    )
    return classes


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        type=Path,
        help="Path to model file to use, will override config model",
    )

    parser.add_argument(
        "dataset",
        type=Path,
        help="Directory of tf records, or of cptv files with --cptv",
    )

    parser.add_argument(
        "output",
        type=Path,
        help="Output prefix, files are saved as <output>-features.npy etc",
    )
    parser.add_argument(
        "--cptv",
        action="store_true",
        help="dataset is a directory of cptv files (with their .txt metadata), "
        "embed their human tagged tracks the way classify does",
    )
    parser.add_argument("-c", "--config-file", help="Config file, used with --cptv")
    parser.add_argument(
        "--split-file",
        type=Path,
        help="With --cptv only embed the recordings of this split file's "
        "--split-dataset, found under dataset by <folder>/<file> of their source",
    )
    parser.add_argument("--split-dataset", default="test")
    parser.add_argument(
        "--prefer",
        default="records",
        help="When combining, a track in more than one run (shard name) is kept "
        "from the run whose name starts with this, records or cptv",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remake this run's shards, by default a cptv run resumes skipping files "
        "it has already done. Records runs always remake theirs",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Only extract and combine embeddings, don't run umap / hdbscan",
    )
    parser.add_argument(
        "-w",
        "--weights",
        type=Path,
        help="Path to models file to use, will override config model",
    )

    parser.add_argument(
        "--only-umap",
        action="store_true",
        help="Only run umap part",
    )

    parser.add_argument(
        "--hdbs-only",
        action="store_true",
        help="Re run hdbs on umap",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="UMAP random state so runs give the same clusters, negative for a "
        "faster multi threaded but random UMAP",
    )
    parser.add_argument(
        "--filter-excluded-tracks",
        action="store_true",
        help="Skip the tracks in exclude.txt when extracting embeddings",
    )
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    init_logging()
    labels = [
        "bird",
        "cat",
        "deer",
        "dog",
        "false-positive",
        "hedgehog",
        "human",
        "kiwi",
        "leporidae",
        "mustelid",
        "penguin",
        "possum",
        "rodent",
        "sheep",
        "vehicle",
        "wallaby",
        "weka",
        "chicken",
    ]
    if args.cptv and not args.only_umap and not args.hdbs_only:
        from config.config import Config

        extract_cptv_embeddings(
            args.dataset,
            args.model,
            args.output,
            Config.load_from_file(args.config_file),
            weights=args.weights,
            included_labels=labels,
            split_file=args.split_file,
            split_dataset=args.split_dataset,
            overwrite=args.overwrite,
        )
    elif not args.only_umap and not args.hdbs_only:
        extract_embeddings(
            args.dataset,
            args.model,
            args.output,
            weights=args.weights,
            included_labels=labels,
            filter_excluded_tracks=args.filter_excluded_tracks,
        )
    if not args.only_umap and not args.hdbs_only:
        # every run writing to this output is combined, e.g. records and cptv
        if combine_shards(args.output, prefer=args.prefer) is None:
            return
    if args.extract_only:
        return
    label_f = args.output.with_name(f"{args.output.stem}-classes.npy")
    new_labels = np.load(label_f)
    logging.info("Loaded labels %s", new_labels)
    filter_labels = ["false-positive"]

    # print("USING HDB TESTING")
    if args.hdbs_only:
        hdbs_load(
            args.output.with_name(f"{args.output.stem}-features.npy"),
            new_labels,
            filter_labels,
        )
        return
    run_umap(
        args.model,
        args.output.with_name(f"{args.output.stem}-features.npy"),
        new_labels,
        filter_labels,
        seed=args.seed,
    )
    return


def hdbs_load(features_file, labels, filter_labels=None):

    features = np.load(features_file)
    labels_file = features_file.with_name(
        f"{features_file.stem.replace("-features","-labels")}.npy"
    )
    true_labels = np.load(labels_file)
    tracks_file = features_file.with_name(
        f"{features_file.stem.replace("-features","-tracks")}.npy"
    )
    tracks = np.load(tracks_file)
    filter_labels = []
    labels = np.array(labels)
    keep_indices = np.array([i for i, l in enumerate(labels) if l not in filter_labels])

    item_mask = np.isin(true_labels, keep_indices)
    features = features[item_mask]
    true_labels = true_labels[item_mask]
    true_labels = labels[true_labels]

    logging.info("Features are %s labels %s", features.shape, true_labels.shape)

    embedding_file = features_file.with_name(
        f"{features_file.stem.replace('-features', '-umap2d')}.npy"
    )
    embedding = np.load(embedding_file)
    import joblib

    hdb_file = features_file.with_name(features_file.stem + "-hdb.pkl")
    # clusterer = joblib.load(hdb_file)
    # 2. Cluster with HDBSCAN
    # The lower the min_cluster_size and min_samples, the more granular the detection
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=100,
        min_samples=3,
        gen_min_span_tree=True,
    )
    clusterer.fit(embedding)
    joblib.dump(clusterer, hdb_file)

    find_mislabeled_points(clusterer, true_labels, tracks, features_file)


def run_umap(model_file, features_file, labels, filter_labels=None, seed=42):
    # a fixed random_state makes umap deterministic but single threaded so slower,
    # a negative seed uses all cores with a different result each run
    if seed is not None and seed < 0:
        seed = None
    import numpy as np
    import umap
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.cluster import AgglomerativeClustering

    print("Filtering by ", filter_labels)

    meta_file = model_file.with_suffix(".json")
    with open(meta_file) as f:
        meta = json.load(f)
    # labels = meta.get("labels", [])
    features = np.load(features_file)
    labels_file = features_file.with_name(
        f"{features_file.stem.replace("-features","-labels")}.npy"
    )
    true_labels = np.load(labels_file)
    tracks_file = features_file.with_name(
        f"{features_file.stem.replace("-features","-tracks")}.npy"
    )
    tracks = np.load(tracks_file)
    filter_labels = []
    labels = np.array(labels)
    keep_indices = np.array([i for i, l in enumerate(labels) if l not in filter_labels])

    item_mask = np.isin(true_labels, keep_indices)
    features = features[item_mask]
    true_labels = true_labels[item_mask]
    true_labels = labels[true_labels]

    logging.info("Features are %s labels %s", features.shape, true_labels.shape)

    # detect anomalies
    reducer = umap.UMAP(
        n_neighbors=45,
        min_dist=0.0,
        n_components=6,
        metric="cosine",
        random_state=seed,
    )
    embedding = reducer.fit_transform(features)  # Notice: y is NOT passed here

    embedding_file = features_file.with_name(
        f"{features_file.stem.replace('-features', '-umap2d')}.npy"
    )
    np.save(embedding_file, embedding)
    logging.info("Saved 2D UMAP embedding to %s", embedding_file)

    import hdbscan

    # 2. Cluster with HDBSCAN
    # The lower the min_cluster_size and min_samples, the more granular the detection
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=30,
        min_samples=3,
        gen_min_span_tree=True,
    )
    clusterer.fit(embedding)
    import joblib

    hdb_file = features_file.with_name(features_file.stem + "-hdb.pkl")

    joblib.dump(clusterer, hdb_file)

    find_mislabeled_points(clusterer, true_labels, tracks, features_file)
    # 3. Detect Anomalies
    # HDBSCAN assigns -1 to points that do not fall into any cluster
    anomaly_labels = clusterer.labels_
    anomalies = true_labels[anomaly_labels == -1]
    track_anomolies = tracks[anomaly_labels == -1]

    print(f"Detected {len(anomalies)} anomalies out of {len(true_labels)} data points.")
    # print(anomalies)
    anomalies_by_label = {}
    for label, track in zip(anomalies, track_anomolies):

        anomalies_by_label.setdefault(str(label), []).append(int(track))
    anomalies_file = features_file.with_name(
        f"{features_file.stem.replace('-features', '-anomalies')}.json"
    )
    with open(anomalies_file, "w") as f:
        json.dump(anomalies_by_label, f, indent=2)
    logging.info("Saved anomalies to %s", anomalies_file)

    # draw umap with 2 components
    reducer = umap.UMAP(
        n_neighbors=45, min_dist=0.1, n_components=2, random_state=seed
    )
    embedding = reducer.fit_transform(features)  # Notice: y is NOT passed here

    # calculate distance of groups and get a colour palette based of this
    centroids = []
    unique_labels = np.unique(true_labels)
    for label in unique_labels:
        mask = true_labels == label
        centroid = embedding[mask].mean(axis=0)
        centroids.append(centroid)

    centroids = np.array(centroids)
    num_neighborhoods = min(4, len(unique_labels))
    label_clustering = AgglomerativeClustering(n_clusters=num_neighborhoods)
    neighborhood_assignments = label_clustering.fit_predict(centroids)
    labels_df = (
        pd.DataFrame({"label": unique_labels, "neighborhood": neighborhood_assignments})
        .sort_values(by="neighborhood")
        .reset_index(drop=True)
    )

    df = pd.DataFrame(
        {
            "UMAP 1": embedding[:, 0],
            "UMAP 2": embedding[:, 1],
            "Class": true_labels,
            "Color": np.where(anomaly_labels == -1, "anomaly", true_labels),
        }
    )

    palette = list(sns.color_palette("tab20", n_colors=len(unique_labels)))
    labels_df["color"] = palette
    colour_mapping = dict(zip(labels_df["label"], labels_df["color"]))
    colour_mapping["anomaly"] = "black"

    # Setting a seed ensures your colors don't change every time you run the script
    # np.random.seed(42)
    # np.random.shuffle(palette)
    n_labels = len(unique_labels)
    fig_height = max(8, n_labels * 0.4 + 2)
    fig, ax = plt.subplots(figsize=(14, fig_height), dpi=600)
    sns.scatterplot(
        data=df,
        x="UMAP 1",
        y="UMAP 2",
        hue="Color",
        palette=colour_mapping,
        style="Class",
        s=8,
        alpha=1,
        edgecolor="w",
        ax=ax,
    )
    ax.set_title("EfficientNet Feature Space (Unsupervised UMAP)", fontsize=14)
    legend = ax.get_legend()
    legend.set_bbox_to_anchor((0, 0.5))
    legend.set_loc("center right")
    ax.legend(
        handles=legend.legend_handles,
        labels=[t.get_text() for t in legend.get_texts()],
        loc="center right",
        bbox_to_anchor=(0, 0.5),
        title="Class",
        framealpha=0.8,
    )
    fig.savefig(features_file.with_suffix(".jpg"), dpi=600, bbox_inches="tight")


# These labels are treated as one group when working out whether a majority
# label dominates a cluster, since bird/chicken/penguin can be visually similar.
BIRD_FAMILY_LABELS = {"bird", "chicken", "penguin", "weka"}


def find_mislabeled_points(clusterer, y_true, tracks, features_file):
    probabilities = clusterer.probabilities_
    hdbscan_labels = clusterer.labels_
    n_clusters = len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0)
    print(f"HDBSCAN found {n_clusters} clusters")
    noise_pct = (hdbscan_labels == -1).mean() * 100
    print(f"Noise points: {noise_pct:.1f}%")
    # Create a summary dataframe for easier inspection
    track_ids = tracks[:, 0]
    # clip (recording) id of each segment
    source_ids = tracks[:, 1]

    results = pd.DataFrame(
        {
            "index": range(len(y_true)),
            "y_true": y_true,
            "tracks": track_ids,
            "source_ids": source_ids,
            "hdbscan_cluster": hdbscan_labels,
            "confidence": probabilities,
        }
    )
    # Flag 1: The point was rejected entirely by HDBSCAN and marked as noise (-1)
    noise_flags = results[results["hdbscan_cluster"] == -1]

    # Flag 2: The point sits firmly inside an HDBSCAN cluster,
    # but its group features disagree with its y_true label.
    # We filter for high confidence (> 0.8) to ensure it's deep inside that foreign cluster.
    mismatch_flags = []
    cluster_to_class_map = {-1: "Anomaly"}
    ambiguous_clusters = []
    # Total occurrences of each label across the whole dataset, used to work out
    # what share of a label's points ended up in any given cluster.
    total_label_counts = results["y_true"].value_counts()
    # Tally, per label, what percentage of its points landed in each cluster.
    label_cluster_tally = {label: {} for label in total_label_counts.index}
    # Tally, per cluster, what percentage of that cluster each label makes up.
    cluster_label_tally = {}
    for cluster_id in results["hdbscan_cluster"].unique():
        if cluster_id == -1:
            continue

        # Isolate the current cluster
        cluster_subset = results[results["hdbscan_cluster"] == cluster_id]

        # Calculate the percentage distribution of labels inside this cluster
        label_counts = cluster_subset["y_true"].value_counts(normalize=True)
        majority_label = label_counts.index[0]
        majority_percentage = label_counts.iloc[0]
        cluster_label_tally[cluster_id] = label_counts.to_dict()

        # bird/chicken/penguin can be visually similar, so let them combine to
        # form a majority even when no single one of them dominates alone.
        bird_family_percentage = label_counts[
            label_counts.index.isin(BIRD_FAMILY_LABELS)
        ].sum()
        is_bird_family_majority = bird_family_percentage > majority_percentage
        if is_bird_family_majority:
            majority_label = "bird/chicken/penguin"
            majority_percentage = bird_family_percentage

        # If the top label doesn't dominate (e.g., less than 70% of the cluster), flag it
        other_labels = label_counts.iloc[1:]

        ambiguous_clusters.append(cluster_id)

        # For each label present in this cluster, what fraction of that label's
        # total occurrences in the whole dataset landed here.
        label_cluster_counts = cluster_subset["y_true"].value_counts()
        label_coverage = (
            label_cluster_counts
            / total_label_counts.reindex(label_cluster_counts.index)
        ).sort_values(ascending=False)
        for label, pct in label_coverage.items():
            label_cluster_tally[label][cluster_id] = pct
        label_breakdown = ", ".join(
            f"{label}:{pct:.1%} of label, {label_counts[label]:.1%} of cluster"
            for label, pct in sorted(
                label_coverage.items(),
                key=lambda item: label_counts[item[0]],
                reverse=True,
            )
            if label_counts[label] > 0.20 or pct > 0.50
        )

        # A soft majority isn't actually ambiguous if this cluster is where most of
        # that label's data lives; only flag it when neither signal is strong.
        if is_bird_family_majority:
            majority_coverage = label_coverage[
                label_coverage.index.isin(BIRD_FAMILY_LABELS)
            ].sum()
        else:
            majority_coverage = label_coverage[majority_label]
        if majority_percentage < 0.70 and majority_coverage < 0.50:
            print(
                f"⚠️ Cluster {cluster_id} is ambiguous! Top label '{majority_label}' is only "
                f"{majority_percentage:.1%} of the cluster and {majority_coverage:.1%} of its own data"
            )
            for label, percentage in other_labels[other_labels > 0.20].items():
                print(f"    Other label '{label}' is {percentage:.1%}")
            cluster_to_class_map[cluster_id] = f"Ambiguous: {label_breakdown}"
        else:
            cluster_to_class_map[cluster_id] = label_breakdown

        # Find the dominant (majority) true label in this density cluster. When
        # bird/chicken/penguin combine to form the majority, any of the three counts.
        if is_bird_family_majority:
            is_majority_label = cluster_subset["y_true"].isin(BIRD_FAMILY_LABELS)
        else:
            majority_true_label = cluster_subset["y_true"].mode()[0]
            is_majority_label = cluster_subset["y_true"] == majority_true_label

        # A label whose data mostly lives in this cluster isn't really foreign here
        # either, even if it isn't the (combined) majority label.
        is_majority_label = is_majority_label | (
            cluster_subset["y_true"].map(label_coverage) > 0.50
        )

        # Flag points in this cluster that contradict the majority label with high certainty
        intruders = cluster_subset[
            (~is_majority_label) & (cluster_subset["confidence"] > 0.8)
        ]
        mismatch_flags.append(intruders)

    # Also tally noise (cluster -1) so the per-label breakdown accounts for all points.
    noise_subset = results[results["hdbscan_cluster"] == -1]
    noise_label_counts = noise_subset["y_true"].value_counts()
    noise_coverage = noise_label_counts / total_label_counts.reindex(
        noise_label_counts.index
    )
    for label, pct in noise_coverage.items():
        label_cluster_tally[label][-1] = pct
    cluster_label_tally[-1] = (
        noise_subset["y_true"].value_counts(normalize=True).to_dict()
    )

    print("\nPer-label cluster distribution:")
    for label in total_label_counts.index:
        breakdown = ", ".join(
            f"cluster {cluster_id}: {pct:.1%}"
            for cluster_id, pct in sorted(
                label_cluster_tally[label].items(),
                key=lambda item: item[1],
                reverse=True,
            )
        )
        print(f"  {label}: {breakdown}")

    print("\nPer-cluster label composition:")
    for cluster_id in sorted(cluster_label_tally):
        breakdown = ", ".join(
            f"{label}: {pct:.1%}"
            for label, pct in sorted(
                cluster_label_tally[cluster_id].items(),
                key=lambda item: item[1],
                reverse=True,
            )
        )
        print(f"  Cluster {cluster_id}: {breakdown}")

    mismatch_df = pd.concat(mismatch_flags)
    mismatch_df["mapped_to"] = [
        cluster_to_class_map[cluster_id]
        for cluster_id in mismatch_df["hdbscan_cluster"]
    ]

    # Group occurrences of the same track together, collecting their
    # confidences and mapped_to labels into arrays.
    grouped_df = (
        mismatch_df.groupby(["source_ids", "tracks"])
        .agg(
            y_true=("y_true", "first"),
            intruder_segments=("index", "count"),
            hdbscan_cluster=("hdbscan_cluster", list),
            confidence=("confidence", list),
            mapped_to=("mapped_to", list),
        )
        .reset_index()
    )
    # how many of each track's segments there are, to compare with how many
    # were intruders
    track_sizes = results.groupby(["source_ids", "tracks"]).size()
    grouped_df["track_segments"] = [
        track_sizes[key] for key in zip(grouped_df["source_ids"], grouped_df["tracks"])
    ]

    def best_confidence_per_label(mapped_to, confidence):
        # Keep only the highest-confidence occurrence of each distinct label,
        # sorted alphabetically by label so mapped_to and confidence stay aligned
        best = {}
        for label, conf in zip(mapped_to, confidence):
            if label not in best or conf > best[label]:
                best[label] = conf
        sorted_items = sorted(best.items(), key=lambda item: item[0])
        labels = [label for label, _ in sorted_items]
        confidences = [conf for _, conf in sorted_items]
        return pd.Series({"mapped_to": labels, "confidence": confidences})

    grouped_df[["mapped_to", "confidence"]] = grouped_df.apply(
        lambda row: best_confidence_per_label(row["mapped_to"], row["confidence"]),
        axis=1,
    )

    grouped_df = grouped_df.sort_values(by="mapped_to", key=lambda col: col.map(tuple))

    mismatch_file = features_file.with_name(features_file.stem + "-mismatch.csv")

    print("saving mismatches to ", mismatch_file)
    grouped_df.to_csv(mismatch_file, index=False)

    cluster_map_df = pd.DataFrame(
        sorted(cluster_to_class_map.items()),
        columns=["cluster_id", "mapped_class"],
    )
    with open(mismatch_file, "a") as f:
        f.write("\ncluster_to_class_map\n")
        cluster_map_df.to_csv(f, index=False)
        f.write("\nPer-label cluster distribution\n")
        for label in total_label_counts.index:
            breakdown = ", ".join(
                f"cluster {cluster_id}: {pct:.1%}"
                for cluster_id, pct in sorted(
                    label_cluster_tally[label].items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            )
            f.write(f"{label}: {breakdown}\n")
        f.write("\nPer-cluster label composition\n")
        for cluster_id in sorted(cluster_label_tally):
            breakdown = ", ".join(
                f"{label}: {pct:.1%}"
                for label, pct in sorted(
                    cluster_label_tally[cluster_id].items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            )
            f.write(f"Cluster {cluster_id}: {breakdown}\n")
    # Tracks whose mismatches were never explained away by an ambiguous
    # cluster are the ones most likely to be genuinely mislabeled.
    no_ambiguous_df = grouped_df[
        grouped_df["mapped_to"].apply(
            lambda labels: not any("Ambiguous" in label for label in labels)
        )
    ]
    mismatched_tracks_file = features_file.with_name("mismatched-tracks.txt")
    print("saving mismatched tracks to ", mismatched_tracks_file)
    with open(mismatched_tracks_file, "w") as f:
        for track, source in zip(
            no_ambiguous_df["tracks"], no_ambiguous_df["source_ids"]
        ):
            f.write(f"{track}-{source}\n")
        f.write("\ncluster_to_class_map\n")
        for cluster_id, mapped_class in sorted(cluster_to_class_map.items()):
            f.write(f"{cluster_id}: {mapped_class}\n")
        f.write("\nPer-label cluster distribution\n")
        for label in total_label_counts.index:
            breakdown = ", ".join(
                f"cluster {cluster_id}: {pct:.1%}"
                for cluster_id, pct in sorted(
                    label_cluster_tally[label].items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            )
            f.write(f"{label}: {breakdown}\n")
        f.write("\nPer-cluster label composition\n")
        for cluster_id in sorted(cluster_label_tally):
            breakdown = ", ".join(
                f"{label}: {pct:.1%}"
                for label, pct in sorted(
                    cluster_label_tally[cluster_id].items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            )
            f.write(f"Cluster {cluster_id}: {breakdown}\n")


def extract_embeddings(
    dataset_dir,
    model_file,
    output_file,
    weights=None,
    batch_size=32,
    included_labels=None,
    filter_excluded_tracks=False,
):
    """
    Run a thermal dataset through a keras model up to its global average pooling
    layer and save the resulting embeddings, true class indices, class names and
    (track id, source id) of each segment to numpy files.

    The dataset is loaded with the model's settings (channels, preprocessing, pads,
    thermal format etc) the same way modelevaluate does, but keeps the dataset's
    labels, with included_labels not excluded or remapped.

    Returns:
        list of label names corresponding to the saved label indices
    """
    from ml_tools.interpreter import get_interpreter_from_path

    dataset_dir = Path(dataset_dir)
    model_file = Path(model_file)

    model = get_interpreter_from_path(model_file)
    # model labels are replaced by the dataset's labels, as are the thermal
    # format and pads the records were written with
    # builds write training-meta.json in the parent of train / validation / test
    meta_dir = dataset_dir
    if not (meta_dir / "training-meta.json").exists():
        meta_dir = dataset_dir.parent
    model.load_training_meta(meta_dir)
    labels = model.labels
    excluded_labels = list(model.params.excluded_labels or [])
    remapped_labels = dict(model.params.remapped_labels or {})
    for l in included_labels or []:
        if l in excluded_labels:
            excluded_labels.remove(l)
        if l in remapped_labels:
            del remapped_labels[l]
    logging.info(
        "Running on labels %s excluded %s remapped %s",
        labels,
        excluded_labels,
        remapped_labels,
    )
    if weights is not None:
        logging.info("Loading weights %s", weights)
        model.model.load_weights(weights)

    truncated = tf.keras.models.Model(
        model.model.inputs,
        model.model.get_layer("global_average_pooling2d").output,
    )
    labels, tf_mappings = apply_label_mapping(labels, excluded_labels, remapped_labels)
    new_labels = labels
    # unbatched so get_dataset doesn't pad the last batch by repeating segments
    dataset, num_segments = get_dataset(
        thermaldataset.load_dataset,
        dataset_dir,
        labels,
        batch_size=None,
        image_size=model.params.output_dim[:2],
        preprocess_fn=model.preprocess_fn,
        augment=False,
        resample=False,
        include_features=model.params.mvm,
        one_hot=True,
        shuffle=False,
        deterministic=True,
        excluded_labels=excluded_labels,
        remapped_labels=remapped_labels,
        include_track=True,
        channels=model.params.channels,
        num_frames=model.params.square_width**2,
        pads=model.pads,
        thermal_norm=model.params.thermal_norm,
        thermal_format=model.thermal_format,
        multi_input=model.multi_input,
        enlarge=model.enlarge,
        tf_mappings=tf_mappings,
        filter_excluded_tracks=filter_excluded_tracks,
    )
    dataset = dataset.batch(batch_size)
    logging.info("Extracting embeddings of %s segments", num_segments)

    # records can't be resumed part way so a rerun remakes this dataset's shards
    writer = ShardWriter(
        shard_dir(output_file),
        shard_name("records", dataset_dir.parent.name, dataset_dir.name),
        overwrite=True,
    )
    # one pass so embeddings and labels can't come from different orders
    bird_index = labels.index("bird") if "bird" in labels else None
    for batch_x, batch_y in dataset:
        batch_labels = []
        for y in batch_y[0].numpy():
            non_zero = np.nonzero(y)[0]
            if len(non_zero) > 1 and bird_index is not None:
                # at the moment only bird or something else as multi
                y = non_zero[non_zero != bird_index][0]
            else:
                y = non_zero[0]
            batch_labels.append(new_labels[y])
        writer.add(
            truncated(batch_x, training=False).numpy(),
            batch_labels,
            [int(t) for t in batch_y[1].numpy()],
            # the recording, so folds and comparisons can group by it.
            # image/source_id (batch_y[2]) is a per segment sample id
            [int(c) for c in batch_y[5].numpy()],
        )
        if writer.size >= SHARD_SIZE:
            writer.flush()
    writer.file_done(dataset_dir)
    writer.flush()
    logging.info(
        "Saved %s embeddings of %s to shards %s", writer.segments_written, dataset_dir, writer.name
    )
    return new_labels


def cptv_files(source, split_file=None, split_dataset="test"):
    source = Path(source)
    if split_file is not None:
        with open(split_file) as f:
            split = json.load(f)
        # split sources are absolute paths on the machine the split was made on,
        # keep only <subfolder>/<file> and look for them under source
        return [
            source.joinpath(*Path(rec["source"]).parts[-2:])
            for rec in split[split_dataset]
        ]
    if source.is_file():
        return [source]
    return sorted(source.rglob("*.cptv"))


def extract_cptv_embeddings(
    source,
    model_file,
    output_file,
    config,
    weights=None,
    batch_size=32,
    included_labels=None,
    split_file=None,
    split_dataset="test",
    overwrite=False,
):
    """
    Embed the human tagged tracks of cptv files the way classify does: tracks from
    the metadata, segments from frames_for_prediction and preprocessing from the
    model's preprocess, then the model up to its global average pooling layer.

    Writes shards like extract_embeddings, named cptv-<source dir> (or
    cptv-<split file>-<split dataset>), which combine_shards joins with any other
    runs to the same output. A rerun resumes, skipping files already done, unless
    overwrite.

    A track's label is its best human tag (tag precedence and min tag confidence
    from the config), remapped and excluded like the model's training except for
    included_labels. Tracks with no human tag, or a build excluded tag such as
    poor tracking or unidentified, or a label the model doesn't have (that isn't
    in included_labels) are skipped.
    """
    from ml_tools.interpreter import get_interpreter_from_path
    from ml_tools.tools import load_clip_metadata
    from track.clip import Clip
    from track.cliptrackextractor import ClipTrackExtractor

    model_file = Path(model_file)
    classifier = get_interpreter_from_path(model_file)
    if weights is not None:
        logging.info("Loading weights %s", weights)
        classifier.model.load_weights(weights)
    truncated = tf.keras.models.Model(
        classifier.model.inputs,
        classifier.model.get_layer("global_average_pooling2d").output,
    )
    frames_per_classify = classifier.params.square_width**2

    excluded_labels = set(classifier.params.excluded_labels or [])
    remapped_labels = dict(classifier.params.remapped_labels or {})
    for l in included_labels or []:
        excluded_labels.discard(l)
        remapped_labels.pop(l, None)
    excluded_tags = set(config.build.excluded_tags or [])
    # like the records only labels the model knows, tags such as unknown are skipped
    known_labels = set(classifier.labels) | set(included_labels or [])
    logging.info(
        "Using labels %s, excluding labels %s and tags %s, remapping %s",
        sorted(known_labels - excluded_labels),
        sorted(excluded_labels),
        sorted(excluded_tags),
        remapped_labels,
    )

    track_extractor = ClipTrackExtractor(
        config.tracking,
        False,
        do_tracking=False,
        calculate_filtered=True,
        verbose=False,
    )
    files = cptv_files(source, split_file, split_dataset)
    name = (
        shard_name("cptv", Path(split_file).stem, split_dataset)
        if split_file is not None
        else shard_name("cptv", Path(source).name)
    )
    writer = ShardWriter(shard_dir(output_file), name, overwrite=overwrite)
    if writer.done:
        logging.info("Resuming %s, %s files already done", name, len(writer.done))
    logging.info("Embedding human tagged tracks of %s files", len(files))

    tracks_done = 0
    skipped = Counter()
    try:
        for i, cptv_file in enumerate(files):
            if str(cptv_file) in writer.done:
                continue
            embed_cptv_file(
                cptv_file,
                writer,
                classifier,
                truncated,
                track_extractor,
                config,
                frames_per_classify,
                batch_size,
                excluded_tags,
                excluded_labels,
                remapped_labels,
                known_labels,
                skipped,
            )
            if (i + 1) % 100 == 0:
                logging.info(
                    "Embedded %s segments from %s/%s files",
                    writer.segments_written + writer.size,
                    i + 1,
                    len(files),
                )
    finally:
        # also on ctrl-c or an error so the run can be resumed
        writer.flush()
    logging.info(
        "Saved %s segments to shards %s, skipped %s",
        writer.segments_written,
        name,
        dict(skipped),
    )
    return name


def embed_cptv_file(
    cptv_file,
    writer,
    classifier,
    truncated,
    track_extractor,
    config,
    frames_per_classify,
    batch_size,
    excluded_tags,
    excluded_labels,
    remapped_labels,
    known_labels,
    skipped,
):
    """Embed one file's human tagged tracks into writer, marking it done unless it
    errored so a resumed run tries it again"""
    from ml_tools.tools import load_clip_metadata
    from track.clip import Clip

    meta_file = cptv_file.with_suffix(".txt")
    if not cptv_file.exists() or not meta_file.exists():
        skipped["missing file"] += 1
        return
    embedded = []
    try:
        meta_data = load_clip_metadata(meta_file)
        clip = Clip(track_extractor.config, str(cptv_file))
        clip.load_metadata(meta_data, config.build.tag_precedence)
        # only the human tagged tracks, decided before reading any frames
        keep = {}
        for track in clip.tracks:
            if not track.tag:
                skipped["no human tag"] += 1
                continue
            if track.tag in excluded_tags:
                skipped[f"tag {track.tag}"] += 1
                continue
            label = remapped_labels.get(track.tag, track.tag)
            if label in excluded_labels or label not in known_labels:
                skipped[f"label {label}"] += 1
                continue
            keep[track] = label
        if not keep:
            writer.file_done(cptv_file)
            return
        clip.tracks = set(keep)
        track_extractor.parse_clip(clip)
        for track, label in keep.items():
            samples = classifier.frames_for_prediction(
                clip,
                track,
                frames_per_classify=frames_per_classify,
                min_segments=1,
            )
            _, preprocessed, _ = classifier.preprocess(
                clip, track, samples, frames_per_classify=frames_per_classify
            )
            if preprocessed is None or len(preprocessed) == 0:
                skipped["no segments"] += 1
                continue
            embedding = truncated.predict(
                preprocessed, batch_size=batch_size, verbose=0
            )
            embedded.append((embedding, label, int(track.id)))
    except Exception:
        logging.error("Error embedding %s", cptv_file, exc_info=True)
        skipped["error"] += 1
        return
    # added once the whole file worked so an error doesn't leave part of it
    for embedding, label, track_id in embedded:
        writer.add(
            embedding,
            [label] * len(embedding),
            [track_id] * len(embedding),
            [int(clip.id)] * len(embedding),
        )
    writer.file_done(cptv_file)


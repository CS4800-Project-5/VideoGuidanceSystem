"""Re-identification: recognize a person who comes back into view, by how they look.

The tracker (BoT-SORT) follows people from frame to frame by position, so someone who
leaves the view, or the whole camera leaving the room, ends their track; when they come back they
get a new tracker ID. The ReIdentifier remembers what every person looked like, with no time limit,
and gives a returning person their old ID if their appearance matches.

How appearance is measured is a Strategy (AppearanceExtractor), so it can be swapped without
touching the matching:
  - OSNetExtractor: a neural network trained for person re-identification (recognizing the same
    person across different cameras and viewpoints). Default when its weights are installed:
    osnet_ibn_x1_0 (full size, copes better with new viewpoints and lighting) on a GPU, the
    smaller, faster osnet_x0_5 on a CPU.
  - ColorHistogramExtractor: clothing colors. No download needed, but people in similar clothes
    look alike to it. Used when the OSNet weights are missing.

Based on Angel's reidentifier.py (angel-branch): the extractor Strategy and the color histogram come
from there. Changed: no time limit by default, several appearance samples per person, matching
against everyone not currently in view (so two people in view never share an ID), OSNet, and
(with a world frame) ruling out matches with people last seen too far away to have walked here.
"""

import os
from abc import ABC, abstractmethod

import cv2
import numpy as np


class AppearanceExtractor(ABC):
    """Turns image crops of people into feature vectors."""

    name = "appearance"
    # Similarity at or above which two crops count as the same person (see match()).
    default_threshold = 0.7
    # True if features are unit vectors compared by cosine similarity (can be given to BoT-SORT).
    cosine = False

    @abstractmethod
    def extract(self, crop):
        """Return a 1-D float32 feature vector, or None if the crop is unusable."""

    def extract_batch(self, crops):
        """Features for several crops at once (one inference call where the extractor can batch)."""
        return [self.extract(crop) for crop in crops]

    @abstractmethod
    def similarity(self, a, b):
        """Return how alike two features are: higher is more alike, 1 means identical."""


class ColorHistogramExtractor(AppearanceExtractor):
    name = "clothing colors"
    """Hue/saturation histogram of the crop (Angel's): cheap on a CPU, and good at telling
    apart people in different clothes. Brightness is ignored so shadows and lighting changes
    matter less."""

    default_threshold = 0.7

    def __init__(self, hue_bins=16, sat_bins=16, min_pixels=200):
        self.bins = [hue_bins, sat_bins]
        self.min_pixels = min_pixels

    def extract(self, crop):
        if crop is None or crop.size == 0:
            return None
        if crop.shape[0] * crop.shape[1] < self.min_pixels:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, self.bins, [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        return hist.flatten().astype(np.float32)

    def similarity(self, a, b):
        # Bhattacharyya distance is 0 for identical histograms, 1 for disjoint ones.
        return 1.0 - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)


class OSNetExtractor(AppearanceExtractor):
    name = "OSNet"
    """OSNet person re-identification network (osnet.py, from torchreid). Each crop becomes a
    512-number "appearance fingerprint" of the whole body (clothes, build, colors, carried items),
    trained so the same person seen from different angles and cameras gives similar numbers.
    Similarity is the cosine similarity of two fingerprints."""

    default_threshold = 0.65
    cosine = True

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # ImageNet normalization, as in training
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    VARIANTS = ("osnet_ibn_x1_0", "osnet_x1_0", "osnet_x0_75", "osnet_x0_5", "osnet_x0_25")

    def __init__(self, weights_path, variant=None, device="cpu", min_height=24, half=None):
        import torch
        import osnet

        if variant is None:
            # Take the architecture from the file name, e.g. osnet_ibn_x1_0_msmt17.pth.
            name = os.path.basename(weights_path)
            variant = next((v for v in self.VARIANTS if name.startswith(v)), "osnet_x0_5")
        self.variant = variant
        self.torch = torch
        self.device = device
        self.min_height = min_height
        # FP16 on a GPU (Jetson): about twice as fast, same matches.
        self.half = device.startswith("cuda") if half is None else bool(half)
        self.model = getattr(osnet, variant)(num_classes=1, pretrained=False, loss="softmax")
        try:
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception:
            # torchreid checkpoints can hold extra non-tensor entries (epoch, scores) that
            # weights_only refuses. The file comes from torchreid's official model zoo.
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", checkpoint)
        own = self.model.state_dict()
        loaded = {}
        for key, value in state.items():
            key = key[7:] if key.startswith("module.") else key
            if key in own and own[key].shape == value.shape:
                loaded[key] = value
        # Everything except the training classifier (whose size depends on the training set)
        # must load, or the features are meaningless.
        needed = [k for k in own if not k.startswith("classifier.")]
        missing = [k for k in needed if k not in loaded]
        if missing:
            raise ValueError(f"{weights_path} doesn't match {variant}: {len(missing)} layers missing, "
                             f"e.g. {missing[:3]}")
        own.update(loaded)
        self.model.load_state_dict(own)
        self.model.eval().to(device)
        if self.half:
            self.model.half()

    def extract(self, crop):
        return self.extract_batch([crop])[0]

    def extract_batch(self, crops):
        usable, batch = [], []
        for i, crop in enumerate(crops):
            if crop is None or crop.size == 0 or crop.shape[0] < self.min_height:
                continue
            rgb = cv2.cvtColor(cv2.resize(crop, (128, 256)), cv2.COLOR_BGR2RGB)   # width x height
            batch.append(((rgb.astype(np.float32) / 255.0 - self.MEAN) / self.STD).transpose(2, 0, 1))
            usable.append(i)
        features = [None] * len(crops)
        if not batch:
            return features
        with self.torch.no_grad():
            tensor = self.torch.from_numpy(np.stack(batch)).to(self.device)
            if self.half:
                tensor = tensor.half()
            out = self.model(tensor).float().cpu().numpy()
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        for i, feature in zip(usable, out):
            features[i] = feature.astype(np.float32)
        return features

    def similarity(self, a, b):
        return float(np.dot(a, b))


def default_reid_models(folder, device):
    """OSNet weights to try, best first: the full-size osnet_ibn_x1_0 on a GPU (about 10x the CPU
    time of osnet_x0_5, so only practical there), the small osnet_x0_5 on a CPU; the other one
    as the fallback."""
    small = os.path.join(folder, "osnet_x0_5_msmt17.pth")
    large = os.path.join(folder, "osnet_ibn_x1_0_msmt17.pth")
    return [large, small] if str(device).startswith("cuda") else [small, large]


def make_extractor(weights_paths, logger=None, device="cpu"):
    """The first OSNet whose weights load (weights_paths: one path or a list, best first),
    otherwise the color histogram (with a warning)."""
    if isinstance(weights_paths, str):
        weights_paths = [weights_paths]
    errors = []
    for path in weights_paths:
        if not path or not os.path.exists(path):
            errors.append(f"{path} not found")
            continue
        try:
            extractor = OSNetExtractor(path, device=device)
        except Exception as error:
            errors.append(f"{path}: {error}")
            continue
        if logger:
            logger.info(f"Re-ID: OSNet appearance model {extractor.variant} loaded from {path} "
                        f"({'GPU FP16' if extractor.half else device})")
        return extractor
    if logger:
        logger.warn(f"Re-ID: OSNet not available ({'; '.join(errors)}); using clothing colors instead. "
                    "Run setup_jetson.sh / setup_zed.sh (with internet) to download the OSNet weights.")
    return ColorHistogramExtractor()


class ReIdentifier:
    """Remembers what each person looks like and finds the best match for a new track.

    Every person ID keeps a small bank of appearance samples from different moments (angles,
    poses, lighting). A new track is compared with every remembered person who is not in view
    right now; the best match above the threshold, clearly better than the second best, gets
    that person's ID back. There is no time limit unless memory_seconds is set.

    With positions in a fixed world frame (the node's world_frame parameter), a remembered person
    is only a candidate if they could have walked from where they were last seen to where the new
    track is, at max_speed m/s (plus position_slack m for depth noise).
    """

    def __init__(self, extractor, threshold=None, memory_seconds=0.0, bank_size=12, margin=0.05,
                 max_speed=3.0, position_slack=1.0):
        self.extractor = extractor
        self.threshold = extractor.default_threshold if threshold is None or threshold < 0 else threshold
        self.memory_seconds = memory_seconds     # 0 = remember for as long as the program runs
        self.bank_size = bank_size
        self.margin = margin
        self.max_speed = max_speed
        self.position_slack = position_slack
        self.reset()

    def reset(self):
        self.banks = {}        # person ID -> list of appearance features
        self.last_seen = {}    # person ID -> image time last seen (only used for memory_seconds)
        self.positions = {}    # person ID -> (world position (x, y, z), image time) last known

    def __len__(self):
        return len(self.banks)

    def score(self, feature, person_id, top=1):
        """How well a feature matches a person: the mean of their `top` most similar samples.

        top=1 (recognizing someone): their single most similar sample. The bank holds views from
        different angles, so a person seen from above or behind matches their sample from that
        angle instead of being averaged with their front views.
        top=3 (checking that a tracked person still looks like themselves, identity.py's drift
        guard): stricter, so a swapped person can't pass on one lucky sample."""
        sims = sorted((self.extractor.similarity(feature, f) for f in self.banks[person_id]), reverse=True)
        return float(np.mean(sims[:max(1, int(top))]))

    def reachable(self, person_id, position, stamp):
        """False if the person was last seen too far away to be at `position` (world frame) now."""
        last = self.positions.get(person_id)
        if position is None or last is None or stamp is None:
            return True     # unknown: decide on appearance alone
        (lx, ly, _), seen_at = last
        distance = float(np.hypot(position[0] - lx, position[1] - ly))   # horizontal only
        return distance <= self.max_speed * max(0.0, stamp - seen_at) + self.position_slack

    def match(self, queries, exclude=(), candidates=None, threshold=None, positions=None, stamp=None):
        """queries: {key: feature or None}. Returns {key: (person_id or None, best_score, best_id)}.

        One-to-one: each remembered person is given to at most one query, best scores first, and
        people in `exclude` (in view right now) are never candidates. `candidates` limits the search
        to those person IDs; `threshold` overrides self.threshold for this call. positions:
        {key: world position or None} of each query at image time `stamp`, to rule out people last
        seen too far away.
        """
        threshold = self.threshold if threshold is None else threshold
        pool = self.banks if candidates is None else [p for p in candidates if p in self.banks]
        candidates = [p for p in pool if p not in exclude and self.banks.get(p)]
        positions = positions or {}
        scored = {}
        for key, feature in queries.items():
            here = [p for p in candidates if self.reachable(p, positions.get(key), stamp)]
            if feature is None or not here:
                scored[key] = []
                continue
            scored[key] = sorted(((self.score(feature, p), p) for p in here), reverse=True)

        result = {key: (None, s[0][0] if s else None, s[0][1] if s else None) for key, s in scored.items()}
        pairs = sorted(((s, key, p) for key, lst in scored.items() for s, p in lst
                        if s >= threshold), reverse=True)
        taken_keys, taken_people = set(), set()
        for s, key, p in pairs:
            if key in taken_keys or p in taken_people:
                continue
            # Ambiguous if another remembered person scores almost as well for this query.
            runner_up = next((other for other, q in scored[key] if q != p), None)
            if runner_up is not None and s - runner_up < self.margin:
                continue
            result[key] = (p, s, p)
            taken_keys.add(key)
            taken_people.add(p)
        return result

    def add(self, person_id, feature, stamp):
        """Add an appearance sample for a person. Near-duplicates of an existing sample are
        skipped so the bank keeps a variety of views."""
        self.last_seen[person_id] = stamp
        if feature is None:
            return
        bank = self.banks.setdefault(person_id, [])
        if any(self.extractor.similarity(feature, f) > 0.97 for f in bank):
            return
        bank.append(feature)
        if len(bank) > self.bank_size:
            # Full: drop the most redundant sample (the one most like another sample), so the bank
            # keeps the widest variety of views instead of only the most recent ones.
            redundancy = [max(self.extractor.similarity(f, g) for k, g in enumerate(bank) if k != i)
                          for i, f in enumerate(bank[:-1])]
            bank.pop(int(np.argmax(redundancy)))

    def seen(self, person_id, stamp, position=None):
        """A person is in view at image time `stamp`, at a world position if known."""
        self.last_seen[person_id] = stamp
        if position is not None:
            self.positions[person_id] = (tuple(position), stamp)

    def has(self, person_id):
        return bool(self.banks.get(person_id))

    def samples(self, person_id):
        return len(self.banks.get(person_id, ()))

    def bank_mean(self, person_id):
        return mean_feature(self.banks.get(person_id, []))

    def merge(self, source_id, target_id, stamp):
        """Move every sample of source_id into target_id (the same person, found out late)."""
        for feature in self.banks.pop(source_id, []):
            self.add(target_id, feature, stamp)
        self.last_seen.pop(source_id, None)
        self.last_seen[target_id] = stamp
        if source_id in self.positions:
            self.positions[target_id] = self.positions.pop(source_id)

    def remove(self, person_id):
        self.banks.pop(person_id, None)
        self.last_seen.pop(person_id, None)
        self.positions.pop(person_id, None)

    def expire(self, stamp):
        """Forget people not seen for memory_seconds (only if memory_seconds > 0)."""
        if self.memory_seconds <= 0:
            return
        for person_id, seen_at in list(self.last_seen.items()):
            if stamp - seen_at > self.memory_seconds:
                self.banks.pop(person_id, None)
                self.positions.pop(person_id, None)
                del self.last_seen[person_id]


def mean_feature(features):
    """Average several samples of one track into one query (normalized for cosine similarity)."""
    features = [f for f in features if f is not None]
    if not features:
        return None
    mean = np.mean(features, axis=0).astype(np.float32)
    norm = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean

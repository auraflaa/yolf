import os
import json

# 60-class xView class names (YOLO class index 0..59)
XVIEW_CLASS_NAMES = [
    "Fixed-wing Aircraft", "Small Aircraft", "Cargo Plane", "Helicopter",
    "Passenger Vehicle", "Small Car", "Bus", "Pickup Truck",
    "Utility Truck", "Truck", "Cargo Truck", "Truck w/Box",
    "Truck Tractor", "Trailer", "Truck w/Flatbed", "Truck w/Liquid",
    "Crane Truck", "Railway Vehicle", "Passenger Car", "Cargo Car",
    "Flat Car", "Tank car", "Locomotive", "Maritime Vessel",
    "Motorboat", "Sailboat", "Tugboat", "Barge",
    "Fishing Vessel", "Ferry", "Yacht", "Container Ship",
    "Oil Tanker", "Engineering Vehicle", "Tower crane", "Container Crane",
    "Reach Stacker", "Straddle Carrier", "Mobile Crane", "Dump Truck",
    "Haul Truck", "Scraper/Tractor", "Front loader/Bulldozer", "Excavator",
    "Cement Mixer", "Ground Grader", "Hut/Tent", "Shed",
    "Building", "Aircraft Hangar", "Damaged Building", "Facility",
    "Construction Site", "Vehicle Lot", "Helipad", "Storage Tank",
    "Shipping container lot", "Shipping Container", "Pylon", "Tower",
]

# type_id -> YOLO class index. -1 means "skip"
XVIEW_TYPE_ID_TO_INDEX = [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  1,  2, -1,  3,
    -1,  4,  5,  6,  7,  8, -1,  9, 10, 11, 12, 13, 14, 15, -1, -1,
    16, 17, 18, 19, 20, 21, 22, -1, 23, 24, 25, -1, 26, 27, -1, 28,
    -1, 29, 30, 31, 32, 33, 34, 35, 36, 37, -1, 38, 39, 40, 41, 42,
    43, 44, 45, -1, -1, -1, -1, 46, 47, 48, 49, -1, 50, 51, -1, 52,
    -1, -1, -1, 53, 54, -1, 55, -1, -1, 56, -1, 57, -1, 58, 59,
]

VISDRONE_CLASSES = [
    "ignored region", "pedestrian", "people", "bicycle", "car",
    "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"
]


class VisDroneDataset:
    def __init__(self, data_dir, split="val"):
        self.data_dir = data_dir
        self.split = split
        self.classes = VISDRONE_CLASSES[1:]  # index 0 is ignored

    def load(self):
        gt = {}
        # Try both the specific subdirectory structure and the top-level data_dir
        sub_dir = f"VisDrone2019-DET-{self.split}"
        ann_dir = os.path.join(self.data_dir, sub_dir, "annotations")
        img_dir = os.path.join(self.data_dir, sub_dir, "images")

        if not os.path.exists(ann_dir):
            ann_dir = os.path.join(self.data_dir, "annotations")
            img_dir = os.path.join(self.data_dir, "images")

        if not os.path.exists(ann_dir):
            ann_dir = self.data_dir
            img_dir = self.data_dir

        if not os.path.exists(ann_dir):
            return gt

        for filename in os.listdir(ann_dir):
            if filename.endswith(".txt"):
                txt_path = os.path.join(ann_dir, filename)
                img_name = filename.replace(".txt", ".jpg")
                img_path = os.path.join(img_dir, img_name)
                
                # We want to match the images that exist on disk
                if not os.path.exists(img_path):
                    continue

                objects = []
                with open(txt_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split(",")
                        if len(parts) < 6:
                            continue
                        try:
                            x = int(parts[0])
                            y = int(parts[1])
                            w = int(parts[2])
                            h = int(parts[3])
                            cat = int(parts[5])
                        except ValueError:
                            continue

                        # Category 0 is ignored region
                        if cat <= 0 or cat >= len(VISDRONE_CLASSES):
                            continue

                        objects.append({
                            "bbox": [x, y, w, h],
                            "label": VISDRONE_CLASSES[cat]
                        })
                gt[img_name] = objects
        return gt


class DOTADataset:
    def __init__(self, data_dir, split="val"):
        self.data_dir = data_dir
        self.split = split
        self.classes = [
            "plane", "ship", "small-vehicle", "large-vehicle", "helicopter",
            "harbor", "baseball-diamond", "soccer-ball-field", "swimming-pool",
            "roundabout", "tennis-court", "basketball-court", "storage-tank",
            "soccer-field", "bridge", "container-crane", "helipad", "airport"
        ]

    def load(self):
        gt = {}
        ann_dir = os.path.join(self.data_dir, self.split, "labelTxt")
        img_dir = os.path.join(self.data_dir, self.split, "images")

        if not os.path.exists(ann_dir):
            ann_dir = os.path.join(self.data_dir, "labelTxt")
            img_dir = os.path.join(self.data_dir, "images")

        if not os.path.exists(ann_dir):
            ann_dir = self.data_dir
            img_dir = self.data_dir

        if not os.path.exists(ann_dir):
            return gt

        for filename in os.listdir(ann_dir):
            if filename.endswith(".txt"):
                txt_path = os.path.join(ann_dir, filename)
                
                # Check for possible image extensions (png, jpg)
                img_name = filename.replace(".txt", ".png")
                img_path = os.path.join(img_dir, img_name)
                if not os.path.exists(img_path):
                    img_name = filename.replace(".txt", ".jpg")
                    img_path = os.path.join(img_dir, img_name)
                
                if not os.path.exists(img_path):
                    continue

                objects = []
                with open(txt_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("imagesource:") or line.startswith("gsd:"):
                            continue
                        parts = line.split()
                        if len(parts) < 10:
                            continue
                        try:
                            # Parse oriented bounding box coordinates
                            x1, y1, x2, y2, x3, y3, x4, y4 = map(float, parts[:8])
                            label = parts[8]
                            difficult = int(parts[9])
                        except ValueError:
                            continue

                        # Exclude difficult objects
                        if difficult == 1:
                            continue

                        x_min = min(x1, x2, x3, x4)
                        y_min = min(y1, y2, y3, y4)
                        w = max(x1, x2, x3, x4) - x_min
                        h = max(y1, y2, y3, y4) - y_min

                        objects.append({
                            "bbox": [x_min, y_min, w, h],
                            "label": label
                        })
                gt[img_name] = objects
        return gt


class XViewDataset:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.classes = XVIEW_CLASS_NAMES

    def load(self):
        gt = {}
        geojson_path = os.path.join(self.data_dir, "xView_train.geojson")
        img_dir = os.path.join(self.data_dir, "images")

        if not os.path.exists(geojson_path):
            return gt

        with open(geojson_path, "r") as f:
            data = json.load(f)

        for feature in data.get("features", []):
            properties = feature.get("properties", {})
            image_id = properties.get("image_id")
            type_id = properties.get("type_id")
            bounds_str = properties.get("bounds_imcoords")

            if not image_id or type_id is None or not bounds_str:
                continue

            # Verify image exists
            img_path = os.path.join(img_dir, image_id)
            if not os.path.exists(img_path):
                continue

            # Map type_id to YOLO class name
            if type_id < 0 or type_id >= len(XVIEW_TYPE_ID_TO_INDEX):
                continue
            yolo_idx = XVIEW_TYPE_ID_TO_INDEX[type_id]
            if yolo_idx < 0 or yolo_idx >= len(XVIEW_CLASS_NAMES):
                continue
            label = XVIEW_CLASS_NAMES[yolo_idx]

            try:
                coords = list(map(int, bounds_str.split(",")))
                if len(coords) < 4:
                    continue
                x_min, y_min, x_max, y_max = coords[:4]
                w = x_max - x_min
                h = y_max - y_min
            except ValueError:
                continue

            if image_id not in gt:
                gt[image_id] = []

            gt[image_id].append({
                "bbox": [x_min, y_min, w, h],
                "label": label
            })

        return gt


class TinyPersonDataset:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.classes = ["person", "cyclist", "sea_person", "earth_person"]

    def load(self):
        gt = {}
        ann_dir = os.path.join(self.data_dir, "annotations")
        img_dir = os.path.join(self.data_dir, "images")

        if not os.path.exists(ann_dir):
            return gt

        # Find any JSON file in the annotations folder
        json_file = None
        for filename in os.listdir(ann_dir):
            if filename.endswith(".json"):
                json_file = os.path.join(ann_dir, filename)
                break

        if not json_file:
            return gt

        with open(json_file, "r") as f:
            data = json.load(f)

        images = {img["id"]: img["file_name"] for img in data.get("images", [])}
        categories = {cat["id"]: cat["name"] for cat in data.get("categories", [])}

        # Update self.classes with categories present in JSON dynamically
        self.classes = list(categories.values())

        for ann in data.get("annotations", []):
            img_id = ann.get("image_id")
            cat_id = ann.get("category_id")
            bbox = ann.get("bbox")  # COCO format: [x, y, width, height]

            if img_id not in images or cat_id not in categories or not bbox:
                continue

            img_name = images[img_id]
            
            # Verify image exists
            img_path = os.path.join(img_dir, img_name)
            if not os.path.exists(img_path):
                continue

            if img_name not in gt:
                gt[img_name] = []

            gt[img_name].append({
                "bbox": bbox,
                "label": categories[cat_id]
            })

        return gt


def load_dataset(dataset_name, data_dir):
    name = dataset_name.lower()
    if name == "visdrone":
        # Guess split based on directory path or fallback to val
        split = "val"
        if "train" in data_dir.lower():
            split = "train"
        elif "test" in data_dir.lower():
            split = "test"
        return VisDroneDataset(data_dir, split=split)
    elif name == "dota":
        split = "val"
        if "train" in data_dir.lower():
            split = "train"
        elif "test" in data_dir.lower():
            split = "test"
        return DOTADataset(data_dir, split=split)
    elif name == "xview":
        return XViewDataset(data_dir)
    elif name == "tinyperson":
        return TinyPersonDataset(data_dir)
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")
